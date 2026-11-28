"""Stateless policy modules on the original LegWheel PPO interface."""
import functools
import json
from collections.abc import Mapping
from pathlib import Path

from . import parse_policy


def _actor_module(spec, skip_enabled):
    from flax import linen
    import jax

    incoming = (
        tuple(source for source, target in spec.skips if target == index and skip_enabled)
        for index in range(1, len(spec.layers) + 1)
    )
    incoming = tuple(incoming)

    class Actor(linen.Module):
        @linen.compact
        def __call__(self, observation):
            values = [observation]
            for index, (layer, sources) in enumerate(zip(spec.layers, incoming, strict=True), 1):
                value = linen.Dense(layer.size, name=f"dense_{index}",
                                    kernel_init=jax.nn.initializers.lecun_uniform())(values[-1])
                for source in sources:
                    value = value + values[source]
                values.append(jax.nn.silu(value) if layer.activation == "silu" else value)
            return values[-1]

    return Actor()


def make_registered_ppo_networks(
    observation_size, action_size, preprocess_observations_fn=None, *,
    policy_id=None, architecture_sha256=None, declaration_json=None, skip_enabled=True,
):
    """Brax actor factory with a registered architecture bound in the checkpoint config."""
    from brax.training import networks
    from brax.training.agents.ppo import networks as ppo
    import jax.numpy as jnp

    if not isinstance(declaration_json, str) or len(declaration_json) > 16384:
        raise ValueError("A custom actor needs its frozen validated declaration")
    spec = parse_policy(json.loads(declaration_json), expected_id=policy_id)
    if not policy_id or spec.fingerprint != architecture_sha256:
        raise ValueError("A custom actor needs the registered policy fingerprint")
    def vector(shape):
        # Brax persists its training Array specs as dictionaries. Network
        # builders consume plain tuples, regardless of the stored dtype label.
        if isinstance(shape, Mapping):
            shape = shape["shape"]
        elif hasattr(shape, "shape"):
            shape = shape.shape
        return (shape,) if type(shape) is int else tuple(shape)

    sizes = {key: vector(observation_size[key]) for key in ("state", "privileged_state")}
    if (sizes != {"state": (spec.input_size,), "privileged_state": (55,)}
            or action_size != 4 or spec.output_size != 2 * action_size):
        raise ValueError("The policy does not match the original LegWheel PPO interface")
    base = ppo.make_ppo_networks(
        sizes, action_size,
        **({"preprocess_observations_fn": preprocess_observations_fn} if preprocess_observations_fn else {}),
        policy_hidden_layer_sizes=(64, 64), value_hidden_layer_sizes=(512, 512, 512, 512),
        policy_obs_key="state", value_obs_key="privileged_state",
    )
    module = _actor_module(spec, skip_enabled)

    def init(key):
        return module.init(key, jnp.zeros((1, spec.input_size), dtype=jnp.float32))

    def apply(normalizer, params, observations):
        if preprocess_observations_fn is not None:
            observations = preprocess_observations_fn(observations, normalizer)
        return module.apply(params, observations["state"])

    return base.replace(policy_network=networks.FeedForwardNetwork(init=init, apply=apply))


def network_factory(spec):
    return functools.partial(make_registered_ppo_networks, policy_id=spec.id,
                             architecture_sha256=spec.fingerprint,
                             declaration_json=json.dumps(spec.to_dict(), ensure_ascii=False, separators=(",", ":")))


def _load_network(checkpoint, spec):
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import checkpoint as ppo_checkpoint

    frozen = json.loads((Path(checkpoint) / "policy-module.json").read_text(encoding="utf-8"))
    if frozen != spec.to_dict():
        raise ValueError("The saved checkpoint declaration differs from the selected policy")
    config = ppo_checkpoint.load_config(checkpoint)
    factory = config.to_dict()["network_factory_kwargs"]
    if (factory.get("policy_id") != spec.id or factory.get("architecture_sha256") != spec.fingerprint
            or json.loads(factory.get("declaration_json") or "null") != frozen
            or not factory.get("skip_enabled", True) or not config.normalize_observations):
        raise ValueError("Checkpoint policy, skip execution or normalization binding differs")
    observations = config.to_dict()["observation_size"]
    normalize = running_statistics.normalize
    enabled = make_registered_ppo_networks(observations, config.action_size, normalize, **factory)
    disabled = make_registered_ppo_networks(observations, config.action_size, normalize,
                                             **{**factory, "skip_enabled": False})
    return enabled, disabled


def _numpy_logits(spec, weights, observation):
    """Independent float64 forward calculation from the saved dense tensors."""
    import numpy as np

    def affine(index, value):
        params = weights["params"][f"dense_{index}"]
        return value @ np.asarray(params["kernel"], dtype=np.float64) + np.asarray(params["bias"], dtype=np.float64)

    def silu(value):
        return value / (1 + np.exp(-np.clip(value, -80, 80)))

    layer_values = [observation]
    for index, layer in enumerate(spec.layers, start=1):
        total = affine(index, layer_values[-1])
        for source, target in spec.skips:
            if target == index:
                total += layer_values[source]
        layer_values.append(silu(total) if layer.activation == "silu" else total)
    return layer_values[-1]


def validate_checkpoint(checkpoint, spec, fresh, restored, initial_actor, observations):
    """Bind the selected actor to restored inference and independent math probes."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    enabled, disabled = _load_network(checkpoint, spec)
    norm, actor = restored[:2]
    logged = enabled.policy_network.apply(norm, actor, observations)
    original = enabled.policy_network.apply(fresh[0], fresh[1], observations)
    no_skip = disabled.policy_network.apply(norm, actor, observations)
    normalize = running_statistics.normalize(observations, norm)["state"]
    manual = ((np.asarray(observations["state"], dtype=np.float64) - np.asarray(norm.mean["state"]))
              / np.asarray(norm.std["state"]))
    oracle = _numpy_logits(spec, actor, manual)
    infer = ppo_networks.make_inference_fn(enabled)(restored, deterministic=True)
    actions = infer(observations, jax.random.PRNGKey(0))[0]

    def gradient(network):
        return jax.grad(lambda params: jnp.sum(network.apply(norm, params, observations)))(actor)

    def delta(left, right):
        return max(float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
                   for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True))

    count = norm.count
    if hasattr(count, "hi") and hasattr(count, "lo"):
        count = (int(count.hi) << 32) + int(count.lo)
    result = {
        "probeCount": int(logged.shape[0]),
        "logitsRestoreMaxAbsError": delta(logged, original),
        "observationNormalizationMaxAbsError": delta(normalize, manual),
        "numpyLogitsMaxAbsError": delta(oracle, logged),
        "numpyActionMaxAbsError": delta(np.tanh(oracle[:, :4]), actions),
        "skipLogitsMaxAbsDelta": delta(logged, no_skip),
        "skipGradientMaxAbsDelta": delta(gradient(enabled.policy_network), gradient(disabled.policy_network)),
        "trainedActorMaxAbsDelta": delta(actor, initial_actor),
        "normalizerCount": int(count),
    }
    errors = [result[key] for key in ("logitsRestoreMaxAbsError", "observationNormalizationMaxAbsError",
                                    "numpyLogitsMaxAbsError", "numpyActionMaxAbsError")]
    if (not all(np.isfinite(value) for value in result.values()) or max(errors) > 5e-5
            or result["trainedActorMaxAbsDelta"] <= 0 or result["normalizerCount"] <= 0
            or (spec.skips and min(result["skipLogitsMaxAbsDelta"], result["skipGradientMaxAbsDelta"]) <= 1e-6)):
        raise ValueError(f"Checkpoint did not demonstrate the selected network's numeric contract: {result}")
    return infer, result


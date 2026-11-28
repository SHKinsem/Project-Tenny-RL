"""Numerical and checkpoint contracts for the registered actor (no PPO training)."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/torque200"))
from policy_modules import load_policy, parse_policy


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from brax.training.agents.ppo import checkpoint
            import flax  # noqa: F401
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(f"Original Brax/Flax runtime unavailable: {exc.name}") from exc

    def test_weights_shared_across_skip_route_forward_and_gradient(self):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from policy_modules.runtime import _actor_module, _numpy_logits

        # Two equal-width paths into the second hidden layer include the original input.
        spec = parse_policy({
            "schemaVersion": 1, "id": "probe", "label": "Probe", "inputSize": 26,
            "layers": [{"size": 26, "activation": "linear"}, {"size": 26, "activation": "linear"},
                       {"size": 8, "activation": "linear"}],
            "skips": [{"from": 0, "to": 2}, {"from": 1, "to": 2}],
        })
        active = _actor_module(spec, True)
        disabled = _actor_module(spec, False)
        x = jnp.linspace(-1., 1., 26)
        # Analytic graph: h1=x, h2=3x with both skips, h3=leading 8 slots.
        params = {"params": {"dense_1": {"kernel": jnp.eye(26), "bias": jnp.zeros(26)},
                             "dense_2": {"kernel": jnp.eye(26), "bias": jnp.zeros(26)},
                             "dense_3": {"kernel": jnp.eye(26)[:, :8], "bias": jnp.zeros(8)}}}
        with_skip = active.apply(params, x)
        no_skip = disabled.apply(params, x)
        np.testing.assert_allclose(with_skip, 3 * x[:8], rtol=1e-6)
        np.testing.assert_allclose(no_skip, x[:8], rtol=1e-6)
        np.testing.assert_allclose(with_skip, _numpy_logits(spec, params, np.asarray(x)), rtol=1e-6)
        grad = lambda module: jax.grad(lambda p: module.apply(p, x).sum())(params)
        np.testing.assert_array_equal(grad(active)["params"]["dense_1"]["bias"][:8], np.full(8, 2.))
        np.testing.assert_array_equal(grad(disabled)["params"]["dense_1"]["bias"][:8], np.ones(8))

    def test_actual_brax_checkpoint_config_and_running_statistics(self):
        import jax
        import jax.numpy as jnp
        from brax.training.acme import running_statistics, specs
        from brax.training.agents.ppo import checkpoint
        from policy_modules.runtime import network_factory, validate_checkpoint

        spec = load_policy("residual-mlp")
        shape = {"state": (26,), "privileged_state": (55,)}
        factory = network_factory(spec)
        network = factory(shape, 4, running_statistics.normalize)
        batch = {"state": jax.random.normal(jax.random.PRNGKey(1), (8, 26)) + .1,
                 "privileged_state": jax.random.normal(jax.random.PRNGKey(2), (8, 55))}
        normalizer = running_statistics.init_state({key: value[0] for key, value in batch.items()})
        normalizer = running_statistics.update(normalizer, batch)
        initial = network.policy_network.init(jax.random.PRNGKey(3))
        actor = jax.tree.map(lambda value: value + .0005, initial)
        params = (normalizer, actor, network.value_network.init(jax.random.PRNGKey(4)))
        checkpoint_shape = {key: specs.Array(value, jnp.dtype("float32")) for key, value in shape.items()}
        config = checkpoint.network_config(checkpoint_shape, 4, True, factory)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint.save(directory, 16, params, config)
            restored_path = Path(directory) / "000000000016"
            import json
            sidecar = restored_path / "policy-module.json"
            sidecar.write_text(json.dumps(spec.to_dict()), encoding="utf-8")
            restored = checkpoint.load(restored_path)
            self.assertEqual(checkpoint.load_config(restored_path).observation_size.state.shape, [26])
            infer, proof = validate_checkpoint(restored_path, spec, params, restored, initial, batch)
            self.assertEqual(infer(batch, jax.random.PRNGKey(5))[0].shape, (8, 4))
            self.assertEqual(proof["normalizerCount"], 8)
            self.assertEqual(proof["logitsRestoreMaxAbsError"], 0.)
            self.assertGreater(proof["skipLogitsMaxAbsDelta"], 1e-6)
            self.assertGreater(proof["skipGradientMaxAbsDelta"], 1e-6)
            sidecar.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "saved checkpoint declaration"):
                validate_checkpoint(restored_path, spec, params, restored, initial, batch)


if __name__ == "__main__":
    unittest.main()


#!/usr/bin/env python3
"""Bounded original PPO training, checkpoint restore and export smoke check.

Run from WSL ext4 with --repo, --deploy-root and a NEW --output directory.
This checks plumbing, not policy convergence. The robot, rewards, observation
definition, domain randomization, and actor/critic widths remain unchanged.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLBACKEND", "Agg")


def checkpoint_digest(checkpoint):
    digest = hashlib.sha256()
    for path in sorted(checkpoint.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(checkpoint).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def evaluate_reloaded_policy(env, policy, output, steps, checkpoint):
    """Evaluate one deterministic episode with the policy built from Orbax restore."""
    import jax
    import numpy as np

    key = jax.random.PRNGKey(0)
    state = jax.jit(lambda rng: env.reset(rng, False))(key)

    @jax.jit
    def advance(current):
        action, _ = policy(current.obs, key)
        return env.step(current, action), action

    pose = [np.asarray(state.data.qpos)]
    actions, rewards, controls = [], [], []
    terminated = False
    for _ in range(steps):
        state, action = advance(state)
        qpos, qvel, ctrl, action, reward, done = jax.device_get((
            state.data.qpos, state.data.qvel, state.data.ctrl, action, state.reward, state.done))
        if any(not np.isfinite(value).all() for value in (qpos, qvel, ctrl, action, reward, done)):
            raise RuntimeError("Restored policy produced a non-finite closed-loop trajectory")
        pose.append(qpos)
        actions.append(action)
        rewards.append(float(reward))
        controls.append(ctrl)
        if bool(done):
            terminated = True
            break

    dt = float(env.dt)
    times = np.arange(len(pose)) * dt
    pose, actions = np.asarray(pose), np.asarray(actions)
    path = output / "evaluation.npz"
    np.savez_compressed(path, t=times, qpos=pose, action=actions, ctrl=np.asarray(controls), reward=np.asarray(rewards))
    root_qpos_address = int(env.mj_model.jnt_qposadr[int(env.mj_model.body("root").jntadr[0])])
    root_pose = pose[:, root_qpos_address:root_qpos_address + 7]
    drift = 1000 * np.linalg.norm(root_pose[:, :2] - root_pose[0, :2], axis=1)
    w, x, y, z = root_pose[:, 3:7].T
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    sampled_indices = sorted(set(range(0, len(pose), 10)) | {len(pose) - 1})
    reasons = []
    if terminated:
        sine_pitch = float(env._getSinPitch_newest(state.data))
        sine_roll = float(env._getSinRoll_newest(state.data))
        if sine_pitch < -.6 or sine_pitch > .85:
            reasons.append("pitch_limit")
        if abs(sine_roll) > .6:
            reasons.append("roll_limit")
    reason = "+".join(reasons) or ("environment_done" if terminated else "time_limit")
    return {
        "policySource": "reloaded_checkpoint", "checkpoint": checkpoint.relative_to(output).as_posix(),
        "checkpointSha256": checkpoint_digest(checkpoint), "requestedControlSteps": steps,
        "controlSteps": len(actions), "controlDtSeconds": dt, "simulatedSeconds": float(times[-1]),
        "terminated": terminated, "terminationReason": reason, "finite": True, "seed": 0,
        "trajectoryPath": path.name, "trajectorySha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "actionSha256": hashlib.sha256(actions.tobytes()).hexdigest(), "totalReward": sum(rewards),
        "maxXyDriftMm": float(drift.max()), "pitchRmsDegrees": float(np.sqrt(np.mean(pitch ** 2))),
        "seriesColumns": ["timeSeconds", "xyDriftMm", "pitchDegrees", "reward"],
        "series": [[float(times[i]), float(drift[i]), float(pitch[i]), rewards[i-1] if i else 0.]
                   for i in sampled_indices],
    }


def registered_ppo_kwargs(params_cfg):
    from brax.training.agents.ppo import train as ppo

    supported = inspect.signature(ppo.train).parameters
    required = {"network_factory", "policy_params_fn", "save_checkpoint_path", "normalize_observations"}
    if required - supported.keys():
        raise RuntimeError("This Brax version cannot train and checkpoint registered actor modules")
    # Match the upstream original adapter's handling of optional version-specific settings.
    return {key: value for key, value in params_cfg.items() if key in supported and key != "network_factory"}


def train_registered(env, cfg, params_cfg, spec, progress):
    """Run Brax with the original robot, randomizer and wrappers and a registered actor."""
    import jax
    import numpy as np
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import wrapper
    from legwheel import LegWheelRobot
    from legwheel.randomization import domain_randomize
    from policy_modules.runtime import network_factory

    initial_actor = None

    def capture(steps, _make_policy, params):
        nonlocal initial_actor
        if int(steps) == 0:
            # Training donates device buffers. Retain the actual initial actor on the host.
            initial_actor = jax.tree.map(lambda value: np.array(value, copy=True), params[1])

    make_policy, params, metrics = ppo.train(
        environment=env, eval_env=LegWheelRobot(config=cfg), wrap_env_fn=wrapper.wrap_for_brax_training,
        network_factory=network_factory(spec), randomization_fn=domain_randomize,
        progress_fn=progress, policy_params_fn=capture, **registered_ppo_kwargs(params_cfg),
    )
    if initial_actor is None:
        raise RuntimeError("Brax did not report the initial actor before training")
    return make_policy, params, metrics, initial_actor


def main(argv=None, on_stage=None, policy_spec=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--deploy-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-envs", type=int, default=2)
    parser.add_argument("--expected-platform", choices=("cpu", "gpu"))
    parser.add_argument("--export-atol", type=float, default=1e-3)
    parser.add_argument("--xml", type=Path)
    parser.add_argument("--rollout-steps", type=int, choices=range(1, 601), metavar="1..600")
    args = parser.parse_args(argv)
    if policy_spec is not None and args.restore is not None:
        parser.error("Selective module training requires a new run")
    stage = on_stage or (lambda name, **details: None)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=on_stage is not None)
    report_path = output / ("training-smoke.json" if on_stage is not None else "report.json")
    sys.path.insert(0, str(args.repo.resolve()))
    sys.path.insert(0, str(args.deploy_root.resolve()))

    import jax
    import numpy as np
    if args.expected_platform and any(d.platform != args.expected_platform for d in jax.devices()):
        raise RuntimeError(f"Unexpected devices: {jax.devices()}")
    from legwheel import LegWheelRobot, default_config
    from legwheel.deployment.extract import export_params, load
    from legwheel.training.ppo import compute_discounting, get_ppo_config, train_ppo
    from legwheel.utils import save_cpu_checkpoint
    from host.policy.rl_policy import RL_Policy

    cfg = default_config()
    if args.xml:
        cfg._XML_PATH = args.xml.resolve(strict=True)
    params_cfg = get_ppo_config(
        cfg, num_evals=2, maxstep_candidate=args.steps,
        save_checkpoint_path=str(output / "checkpoints"),
        ppo_overrides={"batch_size": args.batch_size, "num_minibatches": 1,
                       "unroll_length": 4, "num_updates_per_batch": 1},
    )
    # Exactly the defaults applied by curriculum_learning, plus small eval batch.
    params_cfg.learning_rate = 1e-4
    params_cfg.reward_scaling = 0.1
    params_cfg.entropy_cost = 1e-2
    params_cfg.discounting = compute_discounting(cfg.ctrl_dt, 0.5)
    params_cfg.network_factory.policy_hidden_layer_sizes = [64, 64]
    params_cfg.network_factory.value_hidden_layer_sizes = [512, 512, 512, 512]
    params_cfg.num_eval_envs = args.eval_envs
    if args.restore:
        params_cfg.restore_checkpoint_path = str(args.restore.resolve())
    (output / "env_config.json").write_text(cfg.to_json_best_effort(indent=2))
    (output / "ppo_config.json").write_text(params_cfg.to_json_best_effort(indent=2))
    events = []

    def progress(steps, metrics):
        event = {"steps": int(steps), "metrics": {
            key: float(value) for key, value in metrics.items()
            if np.asarray(value).size == 1
        }}
        events.append(event)
        (output / "progress.json").write_text(json.dumps(events, indent=2))
        print(json.dumps(event), flush=True)
        stage("training", steps=int(steps))

    started = time.monotonic()
    stage("training", steps=0)
    env = LegWheelRobot(config=cfg)
    if policy_spec is None:
        make_inference, params, _ = train_ppo(env=env, env_cfg=cfg, ppo_params=params_cfg, progress_fn=progress)
    else:
        make_inference, params, _, initial_actor = train_registered(env, cfg, params_cfg, policy_spec, progress)
    parameter_platforms = sorted({d.platform for leaf in jax.tree.leaves(params)
                                 if isinstance(leaf, jax.Array) for d in leaf.devices()})
    if args.expected_platform and parameter_platforms != [args.expected_platform]:
        raise RuntimeError(f"Unexpected parameter devices: {parameter_platforms}")
    stage("saving")
    save_cpu_checkpoint(params, str(output))
    ckpts = [path for path in (output / "checkpoints").iterdir()
             if path.is_dir() and path.name.isdigit()]
    if not ckpts:
        raise RuntimeError("No numeric Orbax checkpoint directory was saved")
    checkpoint = max(ckpts, key=lambda path: int(path.name))
    stage("reloading")
    before = jax.jit(make_inference(params, deterministic=True))
    reset = jax.jit(env.reset)
    probe_keys = [jax.random.PRNGKey(seed) for seed in range(8)]
    probe_observations = [reset(key).obs for key in probe_keys]
    validation = None
    if policy_spec is None:
        restored = load(str(checkpoint))
        after = jax.jit(make_inference(restored, deterministic=True))
        export_path = output / "smoke_params.cpp.txt"
        export_params(str(checkpoint), export_path)
        deployed = RL_Policy(path=export_path)
    else:
        from brax.training.agents.ppo import checkpoint as ppo_checkpoint
        from policy_modules.runtime import validate_checkpoint

        spec_path = checkpoint / "policy-module.json"
        spec_path.write_text(json.dumps(policy_spec.to_dict(), ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        restored = ppo_checkpoint.load(checkpoint)
        probes = jax.tree.map(lambda *rows: np.stack(rows), *probe_observations)
        after, validation = validate_checkpoint(checkpoint, policy_spec, params, restored, initial_actor, probes)
        after = jax.jit(after)
    restore_errors, export_errors = [], []
    action_rows = []
    for seed, (key, obs) in enumerate(zip(probe_keys, probe_observations, strict=True)):
        original = np.asarray(before(obs, key)[0])
        recovered = np.asarray(after(obs, key)[0])
        if not np.isfinite(original).all() or not np.isfinite(recovered).all():
            raise RuntimeError("Non-finite policy action")
        restore_errors.append(float(np.max(np.abs(original - recovered))))
        row = {"seed": seed, "jax": original.tolist(), "restored": recovered.tolist()}
        if policy_spec is None:
            deployed.clean_history()
            exported = deployed.run(np.asarray(obs["state"]))
            if not np.isfinite(exported).all():
                raise RuntimeError("Non-finite exported policy action")
            export_errors.append(float(np.max(np.abs(original - exported))))
            row["exported_numpy"] = exported.tolist()
        action_rows.append(row)
    report = {
        "purpose": "plumbing smoke only; not converged robot training",
        "devices": [str(d) for d in jax.devices()],
        "parameter_platforms": parameter_platforms,
        "checkpoint": str(checkpoint),
        "restored_training_from": str(args.restore) if args.restore else None,
        "elapsed_seconds": time.monotonic() - started,
        "num_envs": int(params_cfg.num_envs),
        "num_eval_envs": int(params_cfg.num_eval_envs),
        "requested_timesteps": int(params_cfg.num_timesteps),
        "observed_progress_steps": [event["steps"] for event in events],
        "restore_max_abs_error": max(restore_errors),
        "export_max_abs_error": max(export_errors, default=None),
        "export_atol": args.export_atol,
        "actions": action_rows,
    }
    if policy_spec is not None:
        report["validation"] = validation
    report_path.write_text(json.dumps(report, indent=2))
    np.testing.assert_allclose(restore_errors, 0, atol=1e-6, rtol=0)
    if export_errors and max(export_errors) > args.export_atol:
        raise AssertionError(f"Export quantization/action mismatch; see {report_path.name}")
    if args.rollout_steps:
        stage("evaluating")
        eval_cfg = default_config()
        eval_cfg._XML_PATH = cfg._XML_PATH
        eval_cfg.noise_config.level = 0.0
        eval_cfg.push_config.enable = False
        eval_cfg.cmd_config.cmd_prob = 0.0
        eval_env = LegWheelRobot(config=eval_cfg)
        report["evaluation"] = evaluate_reloaded_policy(eval_env, after, output, args.rollout_steps, checkpoint)
        if policy_spec is not None:
            report["evaluation"]["architectureSha256"] = policy_spec.fingerprint
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2), flush=True)
    print("TRAIN_RESTORE_EXPORT_SMOKE_OK" if policy_spec is None else "TRAIN_RESTORE_REGISTERED_SMOKE_OK", flush=True)
    return report


if __name__ == "__main__":
    main()

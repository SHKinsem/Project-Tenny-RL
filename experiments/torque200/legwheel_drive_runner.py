"""Drive an experiment's saved policy against its isolated original LegWheel model."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Thread
import time


COMMAND_LIMITS = {"forward": (-.2, .2), "yaw": (-1.5, 1.5), "height": (-.5, 0.), "roll": (-.2, .2)}
NEUTRAL = {"forward": 0., "yaw": 0., "height": -.25, "roll": 0.}
COMMAND_TIMEOUT = .75
FRAME_PERIOD = .05
_ORIGINAL_FACTORY = {"policy_hidden_layer_sizes": [64, 64], "value_hidden_layer_sizes": [512, 512, 512, 512],
                     "policy_obs_key": "state", "value_obs_key": "privileged_state"}


def parse_command(data):
    if set(data) != set(COMMAND_LIMITS):
        raise ValueError("Driving requires all four command axes")
    command = {}
    for key, (lo, hi) in COMMAND_LIMITS.items():
        value = data[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Driving command must be finite")
        command[key] = min(hi, max(lo, float(value)))
    return command


def checkpoint_sha256(checkpoint):
    from hashlib import sha256

    # Same contract as the training receipt. The manager supplies a fixed path
    # under the successful experiment attempt, never a browser-selected path.
    digest = sha256()
    for path in sorted(checkpoint.rglob("*")):
        if path.is_symlink():
            raise ValueError("Checkpoint cannot contain symbolic links")
        if path.is_file():
            digest.update(path.relative_to(checkpoint).as_posix().encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def load_checkpoint_policy(checkpoint, expected_digest, spec):
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import checkpoint as ppo_checkpoint, networks
    import numpy as np

    if not checkpoint.is_dir() or checkpoint_sha256(checkpoint) != expected_digest:
        raise ValueError("Saved checkpoint does not match the successful training receipt")
    if spec is not None:
        from policy_modules.runtime import _load_network
        ppo_network, _ = _load_network(checkpoint, spec)
    else:
        if (checkpoint / "policy-module.json").exists():
            raise ValueError("The saved actor requires its frozen custom policy declaration")
        config = json.loads((checkpoint / "ppo_network_config.json").read_text(encoding="utf-8"))
        factory = config["network_factory_kwargs"]
        if (config["action_size"] != 4 or config["normalize_observations"] is not True
                or any(factory.get(key) != value for key, value in _ORIGINAL_FACTORY.items())
                or factory.get("policy_id") is not None):
            raise ValueError("Saved checkpoint does not have the original LegWheel policy architecture")
        ppo_network = networks.make_ppo_networks(
            {"state": (26,), "privileged_state": (55,)}, 4, running_statistics.normalize, **_ORIGINAL_FACTORY,
        )
    params = ppo_checkpoint.load(checkpoint)
    normalizer = params[0]
    for key, dimension in (("state", 26), ("privileged_state", 55)):
        mean, std = normalizer.mean[key], normalizer.std[key]
        if (mean.shape != (dimension,) or std.shape != (dimension,)
                or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0)):
            raise ValueError("Saved checkpoint observation statistics are invalid")
    if checkpoint_sha256(checkpoint) != expected_digest:
        raise ValueError("Saved checkpoint changed while being loaded")
    return networks.make_inference_fn(ppo_network)(params, deterministic=True)


class LegwheelSimulation:
    def __init__(self, original_root, xml, checkpoint, expected_digest, spec):
        import jax
        import jax.numpy as jnp
        import mujoco
        import numpy as np

        sys.path.insert(0, str(original_root / "mujoco_legwheel_rl_public"))
        import legwheel
        from workbench_drive_pose import DrivePose

        if any(device.platform != "cpu" for device in jax.devices()):
            raise RuntimeError("The try-drive simulation requires the CPU runtime")
        if not Path(legwheel.__file__).resolve().is_relative_to(original_root / "mujoco_legwheel_rl_public"):
            raise ValueError("The original LegWheel environment module is unavailable")
        cfg = legwheel.default_config()
        cfg._XML_PATH = xml
        cfg.noise_config.level = 0.
        cfg.push_config.enable = False
        cfg.cmd_config.cmd_prob = 0.
        self.environment = env = legwheel.LegWheelRobot(config=cfg)
        if Path(env.xml_path).resolve() != xml:
            raise RuntimeError("The try-drive simulation did not load the imported plant")
        self.dt = float(env.dt)
        self.episode_steps = int(cfg.episode_length)
        self.jax, self.np = jax, np
        self.view = DrivePose(env.mj_model, mujoco)
        infer = load_checkpoint_policy(checkpoint, expected_digest, spec)
        key = jax.random.PRNGKey(0)

        @jax.jit
        def reset(command):
            state = env.reset(key, False)
            info = {**state.info, "command": command}
            return state.replace(info=info, obs=env._get_obs(state.data, info))

        @jax.jit
        def advance(state, command):
            # Build the same observation as the original environment with the
            # current command, then let the original step apply its actuator map.
            info = {**state.info, "command": command}
            obs = env._get_obs(state.data, info)
            action, _ = infer(obs, key)
            updated = env.step(state.replace(info=info, obs=obs), action)
            pitch = env._getSinPitch_newest(updated.data)
            roll = env._getSinRoll_newest(updated.data)
            return updated, obs["state"], action, pitch, roll

        self._reset = reset
        self._advance = advance
        self.reset()
        # Force compilation and validate both actors/data before announcing ready.
        # The one internal trial step is discarded and the public state stays at t=0.
        self.step(NEUTRAL)
        self.reset()

    def reset(self):
        self.frame = self._reset(self.np.array(list(NEUTRAL.values()), dtype=self.np.float32))
        self.steps = 0
        self.action = self.control = self.applied = None
        self.end_reason = self.reward = None
        self.observation = self.np.asarray(self.frame.obs["state"]).tolist()

    def step(self, command):
        np = self.np
        requested = np.asarray(list(command.values()), dtype=np.float32)
        result = self._advance(self.frame, requested)
        state, obs, action, pitch, roll = result
        data = state.data
        obs, action, ctrl, pos, vel, reward, done, pitch, roll = self.jax.device_get(
            (obs, action, data.ctrl, data.qpos, data.qvel, state.reward, state.done, pitch, roll)
        )
        if (not all(np.isfinite(value).all() for value in (obs, action, ctrl, pos, vel, reward, done, pitch, roll))
                or obs.shape != (26,) or action.shape != (4,) or ctrl.shape != (4,)):
            raise RuntimeError("The original environment produced invalid driving telemetry")
        self.frame = state
        self.steps += 1
        self.applied = dict(zip(COMMAND_LIMITS, requested.tolist(), strict=True))
        self.observation = obs.tolist()
        self.action = action.tolist()
        self.control = ctrl.tolist()
        self.reward = float(reward)
        if bool(done):
            reasons = []
            if pitch < -.6 or pitch > .85:
                reasons.append("pitch_limit")
            if abs(roll) > .6:
                reasons.append("roll_limit")
            self.end_reason = "+".join(reasons) or "environment_done"
        elif self.steps >= self.episode_steps:
            self.end_reason = "time_limit"

    def telemetry(self):
        data = self.frame.data
        qpos, qvel = self.jax.device_get((data.qpos, data.qvel))
        return {"simulatedSeconds": self.steps * self.dt, "controlSteps": self.steps,
                "controlDtSeconds": self.dt, "qpos": qpos.tolist(), "qvel": qvel.tolist(),
                "observation": self.observation, "appliedCommand": self.applied, "action": self.action,
                "ctrl": self.control, "pose": self.view.encode(qpos), "reward": self.reward,
                "terminated": self.end_reason not in (None, "time_limit"), "terminationReason": self.end_reason}


class Driver:
    """Own the episode clock and expire movement commands independently of the page."""

    def __init__(self, simulator):
        self.simulator = simulator
        self.status = "ready"
        self.command = dict(NEUTRAL)
        self.command_deadline = 0.

    def expire(self, now):
        if now < self.command_deadline or self.command == NEUTRAL:
            return False
        self.command = dict(NEUTRAL)
        return True

    def receive(self, message, now):
        op = message["op"]
        if op == "command" or op == "run" and set(message) != {"op"}:
            self.command = parse_command({key: value for key, value in message.items() if key != "op"})
            self.command_deadline = now + COMMAND_TIMEOUT
        if op == "run":
            if self.status in ("ready", "paused"):
                self.status = "running"
        elif op == "pause":
            self.command = dict(NEUTRAL)
            if self.status == "running":
                self.status = "paused"
        elif op == "reset":
            self.simulator.reset()
            self.command = dict(NEUTRAL)
            self.status = "ready"
        elif op != "command":
            raise ValueError("Unknown driving operation")

    def tick(self):
        self.simulator.step(self.command)
        if self.simulator.end_reason is not None:
            self.status = "ended"
            self.command = dict(NEUTRAL)

    def snapshot(self):
        return {"status": self.status, "command": self.command, **self.simulator.telemetry()}


def inbox_stream(fd, inbox):
    try:
        pending = b""
        while block := os.read(fd, 4096):
            parts = (pending + block).split(b"\n")
            pending = parts.pop()
            if len(pending) > 4096 or any(len(raw) > 4096 for raw in parts):
                raise ValueError("Driving request exceeds the IPC limit")
            for raw in parts:
                message = json.loads(raw)
                if type(message) is not dict or not isinstance(message.get("op"), str):
                    raise ValueError("Invalid driving request")
                inbox.put((time.monotonic(), message))
    finally:
        inbox.put((time.monotonic(), {"op": "close"}))


def serve(driver, inbox, emit):
    emit(driver.snapshot())
    next_step = next_frame = time.monotonic()
    while True:
        now = time.monotonic()
        delay = max(0., next_step - now) if driver.status == "running" else None
        if driver.command != NEUTRAL:
            until_expiry = max(0., driver.command_deadline - now)
            delay = until_expiry if delay is None else min(delay, until_expiry)
        try:
            received, message = inbox.get(timeout=delay)
        except Empty:
            message = None
        now = time.monotonic()
        if message is not None:
            if message["op"] == "close":
                return
            was_running = driver.status == "running"
            driver.receive(message, received)
            driver.expire(now)
            if not was_running:
                next_step = now
            emit(driver.snapshot())
        elif driver.expire(now):
            emit(driver.snapshot())

        if driver.status == "running" and now >= next_step:
            driver.tick()
            next_step = max(now, next_step + driver.simulator.dt)
            if now >= next_frame or driver.status != "running":
                emit(driver.snapshot())
                next_frame = now + FRAME_PERIOD


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--policy-module", type=Path)
    args = parser.parse_args(argv)

    def emit(**message):
        print(json.dumps(message, ensure_ascii=False, allow_nan=False), flush=True)

    os.environ.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.dont_write_bytecode = True

    inbox = Queue(maxsize=64)
    Thread(target=inbox_stream, args=(sys.stdin.fileno(), inbox), daemon=True).start()
    try:
        emit(type="state", state={"status": "loading"})
        from workbench_legwheel_assets import LegwheelAssets, verify_materialized
        from legwheel_original_runner import registered_policy

        root = args.original_root.resolve(strict=True)
        os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(root / "jax-cache"))
        manifest = json.loads(args.asset_manifest.read_text(encoding="utf-8"))
        original = LegwheelAssets(root).describe()
        keys = ("schemaVersion", "templateId", "entrypoint", "assetDigest", "files", "interfaceSources")
        if any(manifest.get(key) != original.get(key) for key in keys):
            raise ValueError("Imported original LegWheel assets or interface changed")
        xml = verify_materialized(args.asset_manifest.parent, manifest)
        spec = registered_policy(args.policy_module)
        simulation = LegwheelSimulation(root, xml.resolve(strict=True), args.checkpoint.resolve(strict=True),
                                        args.checkpoint_sha256, spec)
        emit(type="scene", scene=simulation.view.scene())
        serve(Driver(simulation), inbox, lambda state: emit(type="state", state=state))
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        emit(type="state", state={"status": "error", "error": str(exc)})
        raise


if __name__ == "__main__":
    main()


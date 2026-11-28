"""Run one original LegWheel step of the reproduction workflow in isolation."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


TRAIN_REPO = "mujoco_legwheel_rl_public"
DEPLOY_REPO = "mujoco_esp32_robot_deploy_public"
AUTHOR_CHECKPOINT = "ckpts/newobs-norecovery/000403660800"
AUTHOR_STEPS = 600
TRAIN_STEPS = 16
AUTHOR_FILES = {
    "src/policy/rl_policy.cpp": "02130fb6dd2e73a3157ec478a66c0093eb629f4412e50fb72132608fe4357122",
    "src/policy/rl_policy.h": "db04b830eb65983a853826a96174faec31d0734f27250477605d4dcedaa09c84",
    "tests/sim_verify_hold_obs.py": "acdb06c461d553a5ea5cb200f8fdb743ffe92bacc6041b17e3c4fb804f11abbc",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import {name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_author(deploy: Path, xml: Path, stage) -> dict:
    for relative, expected in AUTHOR_FILES.items():
        if sha256(deploy / relative) != expected:
            raise RuntimeError(f"Original author file does not match the archived bytes: {relative}")
    import jax

    if not jax.devices() or any(device.platform != "cpu" for device in jax.devices()):
        raise RuntimeError("The original author simulation requires a CPU JAX runtime")
    test_path = deploy / "tests" / "sim_verify_hold_obs.py"
    verifier = load_script("original_hold_obs_verifier", test_path)
    verifier.ensure_plant()
    import legwheel
    from policy.ckpt import POLICY_CPP, POLICY_H, assert_shared_ckpt

    if not Path(legwheel.__file__).resolve().is_relative_to((deploy / "vendor").resolve()):
        raise RuntimeError("The author test must use the deployment repository's vendored plant")
    checkpoint = assert_shared_ckpt()
    if checkpoint != AUTHOR_CHECKPOINT:
        raise RuntimeError("The original deployment checkout points at different author weights")
    original_default = legwheel.default_config

    def configure_imported_plant():
        cfg = original_default()
        cfg._XML_PATH = xml
        return cfg

    # Let the upstream verifier preserve its own observation settings and six command segments.
    legwheel.default_config = configure_imported_plant
    try:
        env = verifier._make_env()
    finally:
        legwheel.default_config = original_default
    if Path(env.xml_path).resolve() != xml:
        raise RuntimeError("The author simulation did not load the imported plant")
    stage("author_kinematic")
    kinematic = verifier.run_kinematic(env)
    stage("author_closed_loop")
    loop, summary = verifier.run_closed_loop(env)
    if (len(kinematic) != 6 or not all(probe["ok"] for probe in kinematic + loop)
            or summary["steps_compared"] != AUTHOR_STEPS or summary["n_ok"] != AUTHOR_STEPS
            or summary["n_fail"] != 0 or summary["n_reset"] != 0):
        raise RuntimeError("The author strategy failed the 600-step closed-loop observation check")
    dt = float(env.dt)
    return {
        "kinematic": kinematic,
        "closedLoop": {
            "stepsCompared": summary["steps_compared"], "controlDtSeconds": dt,
            "simulatedSeconds": summary["steps_compared"] * dt,
            "failures": summary["n_fail"], "resets": summary["n_reset"],
            "maxErrors": summary["max_err"], "authorCheckpoint": checkpoint,
            "authorPolicySha256": sha256(POLICY_CPP), "authorHeaderSha256": sha256(POLICY_H),
            "probeSourceSha256": sha256(test_path),
            "commandSegments": [
                {"id": label, "startSeconds": i * verifier.SEG_S,
                 "durationSeconds": verifier.SEG_S, "command": command}
                for i, (label, command) in enumerate(verifier.SCHEDULE)
            ],
        },
    }


def run_train(repo: Path, deploy: Path, xml: Path, output: Path, script: Path, stage, policy_spec=None) -> dict:
    smoke = load_script("original_training_smoke", script)
    raw = smoke.main([
        "--repo", str(repo), "--deploy-root", str(deploy), "--output", str(output),
        "--steps", str(TRAIN_STEPS), "--batch-size", "2", "--eval-envs", "2",
        "--expected-platform", "cpu", "--xml", str(xml), "--rollout-steps", str(AUTHOR_STEPS),
    ], on_stage=stage, policy_spec=policy_spec)
    checkpoint = Path(raw["checkpoint"])
    evaluation = raw["evaluation"]
    checkpoint_path = checkpoint.relative_to(output).as_posix()
    checkpoint_hash = smoke.checkpoint_digest(checkpoint)
    observed = max(raw["observed_progress_steps"])
    if (observed != TRAIN_STEPS or int(checkpoint.name) != TRAIN_STEPS
            or raw["restored_training_from"] is not None
            or raw["parameter_platforms"] != ["cpu"] or raw["num_envs"] != 2
            or raw["num_eval_envs"] != 2 or evaluation["checkpoint"] != checkpoint_path
            or evaluation["checkpointSha256"] != checkpoint_hash or not evaluation["finite"]
            or not 0 < evaluation["controlSteps"] <= AUTHOR_STEPS):
        raise RuntimeError("The smoke run did not produce and exercise a fresh 16-step CPU checkpoint")
    training = {
        "device": "cpu", "steps": observed, "stepsRequested": raw["requested_timesteps"],
        "trainEnvironments": raw["num_envs"], "evalEnvironments": raw["num_eval_envs"],
        "restoredFrom": None, "elapsedSeconds": raw["elapsed_seconds"],
        "checkpoint": checkpoint_path, "checkpointSha256": checkpoint_hash,
        "restoreMaxAbsError": raw["restore_max_abs_error"],
        "exportMaxAbsError": raw["export_max_abs_error"],
    }
    if policy_spec is None:
        training["exportSha256"] = sha256(output / "smoke_params.cpp.txt")
    else:
        training.update(
            policyModule={"id": policy_spec.id, "architectureSha256": policy_spec.fingerprint},
            validation=raw["validation"], exportSupported=False, exportSha256=None,
        )
    return {"training": training, "evaluation": evaluation}


def registered_policy(path: Path | None):
    if path is None:
        return None
    from policy_modules import parse_policy

    value = json.loads(path.read_text(encoding="utf-8"))
    frozen = parse_policy(value)
    if frozen.to_dict() != value:
        raise ValueError("The policy module is not in canonical frozen form")
    return frozen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("author", "train"), required=True)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--policy-module", type=Path, help="Service-frozen registered policy manifest for training")
    default_smoke = Path(__file__).with_name("training_smoke.py")
    if not default_smoke.is_file():
        default_smoke = Path(__file__).resolve().parents[2] / "tasks" / "training_smoke.py"
    parser.add_argument("--training-smoke", type=Path, default=default_smoke)
    args = parser.parse_args(argv)
    if args.phase == "author" and args.policy_module is not None:
        parser.error("The author verification uses the original author policy")

    def stage(name, **details):
        print(json.dumps({"phase": args.phase, "stage": name, **details}), flush=True)

    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.dont_write_bytecode = True
    start = time.monotonic()
    stage("verifying_assets")
    from workbench_legwheel_assets import LegwheelAssets, verify_materialized

    manifest = json.loads(args.asset_manifest.read_text(encoding="utf-8"))
    installed = LegwheelAssets(args.original_root).describe()
    # The actual XML, its dependencies and the source defining observations and
    # actions bind the experiment. Display labels can change between releases.
    identity = ("schemaVersion", "templateId", "entrypoint", "assetDigest", "files", "interfaceSources")
    if any(installed[key] != manifest.get(key) for key in identity):
        raise RuntimeError("The isolated model manifest no longer matches the original interface and assets")
    xml = verify_materialized(args.asset_manifest.parent, manifest).resolve(strict=True)
    repo = (args.original_root / TRAIN_REPO).resolve(strict=True)
    deploy = (args.original_root / DEPLOY_REPO).resolve(strict=True)
    output = args.output.resolve()
    if any((output / name).exists() for name in ("report.json", "training-smoke.json", "checkpoints", "evaluation.npz")):
        raise RuntimeError("The workflow requires a fresh attempt directory")
    if args.phase == "author":
        output.mkdir(parents=True, exist_ok=True)
        payload = run_author(deploy, xml, stage)
    else:
        payload = run_train(repo, deploy, xml, output, args.training_smoke, stage, registered_policy(args.policy_module))
    if verify_materialized(args.asset_manifest.parent, manifest).resolve(strict=True) != xml:
        raise RuntimeError("The imported plant changed while it was used")
    report = {"schemaVersion": 1, "phase": args.phase, "status": "succeeded",
              "assetDigest": manifest["assetDigest"], "plantXmlSha256": sha256(xml),
              "elapsedSeconds": time.monotonic() - start, **payload}
    temporary = output / "runner-report.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output / "report.json")
    stage("complete")


if __name__ == "__main__":
    main()

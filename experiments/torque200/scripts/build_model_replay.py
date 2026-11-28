"""Export synchronized browser poses from recorded native balance evaluations.

This offline command reads model geometry and kinematics. It never executes an
actor, advances physics, or writes to the native evaluation inputs.
"""

import argparse
from base64 import b64encode
from contextlib import ExitStack
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/torque200")]
from experiments.balance_diagnostics.legwheel import model_layout, quaternion_euler
from workbench_pose import PoseScene


VALUES_PER_MESH = 12
METRICS_PER_FRAME = 3


def json_bytes(value):
    return (json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def sample_lane(archive, world, initial, case, scene, data, layout, control_dt, stride):
    prefix = f"world_{world}_"
    trace = case["trace"]
    times = np.asarray(trace["t_s"], dtype=np.float64)
    end = len(times) - 1
    if end < 1 or times.shape != (end + 1,) or not np.allclose(
            times, np.arange(end + 1) * control_dt, rtol=0, atol=1e-10):
        raise ValueError("Evaluation timestamps do not match recorded control steps")
    if not math.isclose(trace["termination"]["time_s"], times[end], rel_tol=0, abs_tol=1e-10):
        raise ValueError("Evaluation termination time does not match its first-episode trace")
    qpos = archive[prefix + "qpos"]
    done = archive[prefix + "done"][:end]
    if (qpos.ndim != 2 or qpos.shape[1] != scene.model.nq or len(qpos) < end
            or done.shape != (end,) or not done[-1] or done[:-1].any()):
        raise ValueError("Raw trajectory omits or crosses the first terminal state")
    steps = np.arange(0, end + 1, stride)
    if steps[-1] != end:
        steps = np.append(steps, end)
    sampled = np.vstack((initial["state"]["qpos"], qpos[steps[1:] - 1]))
    if not np.isfinite(sampled).all():
        raise ValueError("Nonfinite sampled trajectory")

    root = layout["root_qpos"]
    positions = sampled[:, root:root + 3]
    pitch = np.asarray([quaternion_euler(row[root + 3:root + 7])[1] for row in sampled])
    if (not np.array_equal(positions, np.asarray(trace["base_position_m"])[steps])
            or not np.allclose(pitch, np.asarray(trace["pitch_rad"])[steps], rtol=0, atol=1e-12)):
        raise ValueError("Pose does not match evaluation position and pitch")
    frame_stride = METRICS_PER_FRAME + len(scene.geom_ids) * VALUES_PER_MESH
    frames = np.empty((len(steps), frame_stride), dtype="<f4")
    frames[:, 0] = times[steps]
    frames[:, 1] = np.linalg.norm(positions[:, :2] - positions[0, :2], axis=1)
    frames[:, 2] = np.rad2deg(pitch)
    parity_samples = {0, len(steps) // 2, len(steps) - 1}
    max_position_error_m = 0.
    max_rotation_error = 0.
    for index, qpos_frame in enumerate(sampled):
        data.qpos[:] = qpos_frame
        frames[index, METRICS_PER_FRAME:] = scene.transforms(data)
        if index in parity_samples:
            mujoco.mj_forward(scene.model, data)
            poses = frames[index, METRICS_PER_FRAME:].reshape(-1, VALUES_PER_MESH)
            max_position_error_m = max(max_position_error_m,
                float(np.max(np.abs(poses[:, :3] - data.geom_xpos[scene.geom_ids]))))
            max_rotation_error = max(max_rotation_error,
                float(np.max(np.abs(poses[:, 3:] - data.geom_xmat[scene.geom_ids]))))
    if max_position_error_m > 2e-7 or max_rotation_error > 1e-7:
        raise ValueError("Packed viewer pose differs from MuJoCo forward geometry")
    lane = dict(policyId=case["policy_id"], frameCount=len(frames), frameStride=frame_stride,
                frames=b64encode(frames).decode("ascii"))
    evidence = dict(policyId=lane["policyId"], frameCount=len(frames), lastStep=end,
                    maxPositionErrorM=max_position_error_m, maxRotationError=max_rotation_error)
    return lane, frames[0, METRICS_PER_FRAME:], times[steps], evidence


def build_replays(manifest_path, evaluation, output, sample_hz):
    started = perf_counter()
    manifest = json.loads(manifest_path.read_bytes())
    results_path = evaluation / "results.json"
    results_bytes = results_path.read_bytes()
    results = json.loads(results_bytes)
    if (manifest.get("schema_version") != 1 or results.get("kind") != "balance_diagnostics"
            or results.get("schema_version") != 1 or manifest["initial_states"] != results["initial_states"]):
        raise ValueError("Require matching version 1 balance diagnostic inputs and output")
    ids = [item["id"] for item in manifest["policies"]]
    if len(ids) != 2 or len(set(ids)) != 2 or ids != [item["id"] for item in results["policies"]]:
        raise ValueError("Require two policies in the same order as the native trace files")

    cases = {}
    for case in results["cases"]:
        key = case["initial_state_id"], case["policy_id"]
        if key in cases:
            raise ValueError("Duplicate evaluation case")
        cases[key] = case
    initial_states = results["initial_states"]
    case_ids = [item["id"] for item in initial_states]
    if (not case_ids or len(set(case_ids)) != len(case_ids)
            or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value) for value in case_ids)
            or set(cases) != {(case_id, policy_id) for case_id in case_ids for policy_id in ids}):
        raise ValueError("Require complete paired evaluations with safe case identifiers")

    descriptors = []
    for policy, identity in zip(manifest["policies"], results["policies"]):
        description = (manifest_path.parent / policy["descriptor"]).read_bytes()
        if sha256(description).hexdigest() != identity["descriptor_sha256"]:
            raise ValueError("Model descriptor changed since native evaluation")
        descriptors.append(json.loads(description))
    descriptor = descriptors[0]
    xml = Path(descriptor["xml_path"]).resolve(strict=True)
    control_dt = float(descriptor["eval_defaults"]["control_dt"])
    if (descriptor["task"] != descriptors[1]["task"]
            or xml != Path(descriptors[1]["xml_path"]).resolve(strict=True)
            or control_dt != descriptors[1]["eval_defaults"]["control_dt"]):
        raise ValueError("Policy descriptors must use the same physical model, task and timebase")
    if not math.isfinite(sample_hz) or sample_hz <= 0 or not 0 < control_dt <= 1:
        raise ValueError("Sampling rate and native control timestep must be positive")
    control_steps_per_frame = 1 / (sample_hz * control_dt)
    stride = round(control_steps_per_frame)
    if stride < 1 or not math.isclose(stride, control_steps_per_frame, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Sample rate must select a whole number of native control steps")

    model = mujoco.MjModel.from_xml_path(str(xml))
    layout = model_layout(model, descriptor["task"])
    scene = PoseScene(model, mujoco)
    data = mujoco.MjData(model)
    products = {"scene.json": json_bytes(scene.payload)}
    archive_paths = [evaluation / f"policy-{index}-long.npz" for index in range(2)]
    evidence = []
    with ExitStack() as stack:
        archives = [stack.enter_context(np.load(path, allow_pickle=False)) for path in archive_paths]
        for world, (case_id, initial) in enumerate(zip(case_ids, initial_states)):
            paired = [sample_lane(archive, world, initial, cases[case_id, policy_id], scene, data, layout,
                                  control_dt, stride) for archive, policy_id in zip(archives, ids)]
            (a, start_a, times_a, proof_a), (b, start_b, times_b, proof_b) = paired
            # The off-grid terminal step of a fallen lane can differ from the other lane's
            # next sample. Regular frames in the shared survival interval must align.
            common = min(len(times_a), len(times_b)) - 1
            if not np.array_equal(start_a, start_b) or not np.array_equal(times_a[:common], times_b[:common]):
                raise ValueError("Compared lanes do not share the same world pose and physical timebase")
            filename = f"replay-{case_id}.json"
            products[filename] = json_bytes(dict(schemaVersion=1, caseId=case_id, sampleHz=sample_hz,
                durationSeconds=max(float(times_a[-1]), float(times_b[-1])),
                cameraTarget=start_a[:3].tolist(), lanes=[a, b]))
            evidence.append(dict(caseId=case_id, lanes=[proof_a, proof_b]))

    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in products):
        raise FileExistsError("Output assets already exist. Use a separate package path.")
    for name, body in products.items():
        with (output / name).open("xb") as stream:
            stream.write(body)
    return dict(schemaVersion=1, sampleHz=sample_hz, controlDt=control_dt,
                resultsSha256=sha256(results_bytes).hexdigest(), xmlSha256=file_sha(xml),
                archives=[dict(name=path.name, sha256=file_sha(path)) for path in archive_paths],
                files=[dict(name=name, bytes=len(body), sha256=sha256(body).hexdigest())
                       for name, body in products.items()],
                cases=evidence, processSeconds=perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("evaluation", type=Path, help="Directory containing results.json and policy-N-long.npz")
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample-hz", type=float, default=20.)
    parser.add_argument("--verification", type=Path, help="Write SHA-256 and geometry parity records to this file")
    args = parser.parse_args()
    proof = build_replays(args.manifest, args.evaluation, args.output, args.sample_hz)
    if args.verification:
        with args.verification.open("xb") as stream:
            stream.write(json_bytes(proof))
    print(json.dumps(proof, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

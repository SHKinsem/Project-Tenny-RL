"""Build the immutable workbench comparison package from fresh fixed-policy evaluations."""
from __future__ import annotations

import argparse
from base64 import b64decode
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
from zipfile import ZIP_STORED, ZipFile

from experiments.mature_balance_finetune.report import measure_case
from .workbench_comparisons import (
    ARCHIVE_FILE, CASE_IDS, COMPARISON_ID, FILE_LIMITS, PREFIX, REPORT_FILE, SCENE_FILE, sha256,
)


POLICY_IDS = ("mature", "weak")
HORIZON = 120.
CONTROL_DT = .01
PHYSICS_DT = .0025
PITCH = (0., .01, -.01, .02, -.02)
METRIC_KEYS = ("survivalSeconds", "last10sDriftM", "pitchRmsRad", "qualified1cmSeconds")
WORST_RULE = "先看候选是否提前终止，越早终止越差。同等生存结果下，候选最后10秒真实XY平均位移越大越差。"
METRIC_LABELS = {
    "survivalSeconds": "首回合到真实终止或120秒观测上限的时间。达到上限记为截断。",
    "last10sDriftM": "首回合最后10秒，机身世界XY相对重置点距离的时间加权平均。观测不足30秒时留空。",
    "pitchRmsRad": "首回合相对重置参考俯仰的时间加权均方根，报告原单位为弧度。",
    "qualified1cmSeconds": "剔除首1秒。只有两端采样同时满足真实XY≤1cm、俯仰误差≤10°、平面速度≤0.1m/s的区间才计时。",
}
ARRAY_FIELDS = {
    "steps": "count of native post-control samples",
    "observation": "normalized or task-scaled observation vector, according to the frozen descriptor",
    "action": "dimensionless policy outputs",
    "qpos": "MuJoCo generalized position: free-root translation in m, rotation as wxyz quaternion, joint positions in rad",
    "qvel": "MuJoCo generalized velocity: free-root translation in m/s, angular and joint rates in rad/s",
    "ctrl": "last physics-substep actuator torque command in N·m",
    "xmat": "unitless world rotation matrices in native trace order; use qpos for post-integration visual poses",
    "reward": "original native per-step scalar reward, in task units",
    "done": "boolean native first-episode boundary and any later auto-reset episode boundaries",
}


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf8")


def _sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load(path):
    return json.loads(path.read_bytes())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _case_key(value):
    result = value["candidate"]
    failed = result["termination"]["terminated"]
    drift = result["last10sDriftM"]
    return (not failed, result["survivalSeconds"] if failed else HORIZON,
            -drift if drift is not None else math.inf)


def _metrics(case):
    trace = case["trace"]
    measurement = measure_case(trace)
    termination = measurement["termination"]
    window = measurement["windows"]["first_120s"]
    _require(measurement["observed_episode_seconds"] <= HORIZON
             and (termination["terminated"] or window["reached_requested_horizon"])
             and bool(termination.get("reason")), "Unverified first-episode cutoff")
    _require(case["measurement"]["windows"]["first_120s"] == window
             and case["measurement"]["termination"] == termination, "Stored metrics disagree with fresh remeasurement")
    return {
        "survivalSeconds": window["observed_seconds"],
        "last10sDriftM": window["last_10s_mean_xy_displacement_m"],
        "pitchRmsRad": math.radians(window["pitch_error_rms_deg"]),
        "qualified1cmSeconds": window["within_1cm_seconds_after_settling"],
        "termination": termination,
    }


def _compare_public(metrics, policy_id, case_id, public):
    expected = public[policy_id][case_id]
    _require(metrics["termination"]["reason"] == expected["termination"]["reason"]
             and metrics["survivalSeconds"] == expected["survivalSeconds"], "Public termination evidence differs")
    for key in METRIC_KEYS[1:]:
        actual, recorded = metrics[key], expected[key]
        _require(actual == recorded or (actual is not None and recorded is not None
                 and math.isclose(actual, recorded, rel_tol=0., abs_tol=1e-12)), f"Public {key} evidence differs")


def _public_evidence(root):
    inputs = _load(root / "inputs/manifest.json")
    freeze = _load(root / "inputs/runtime-freeze.json")
    candidate = _load(root / "selected-snapshot/summary.json")
    baseline = _load(root / "comparison/summary.json")
    mature_cases = {
        item["initial_state_id"]: {
            "survivalSeconds": item["observed_episode_seconds"],
            "last10sDriftM": item["first_120s_last_10s_mean_xy_displacement_m"],
            "pitchRmsRad": math.radians(item["first_120s_pitch_error_rms_deg"]),
            "qualified1cmSeconds": item["first_120s_within_1cm_seconds_after_settling"],
            "termination": {"reason": item["termination_reason"]},
        }
        for item in baseline["case_rows"] if item["policy_id"] == "initial"
    }
    weak_cases = {}
    for item in candidate["cases"]:
        measurement = item["measurement"]
        window = measurement["windows"]["first_120s"]
        weak_cases[item["initial_state_id"]] = {
            "survivalSeconds": window["observed_seconds"],
            "last10sDriftM": window["last_10s_mean_xy_displacement_m"],
            "pitchRmsRad": math.radians(window["pitch_error_rms_deg"]),
            "qualified1cmSeconds": window["within_1cm_seconds_after_settling"],
            "termination": measurement["termination"],
        }
    return inputs, candidate, freeze["files"][inputs["base_descriptor"]], {"mature": mature_cases, "weak": weak_cases}


def _models(results, inputs, selection, baseline_descriptor_sha):
    expected = (
        ("成熟基线（未更新）", 2801664, inputs["initial_checkpoint_sha256"], inputs["initial_array_digest"],
         baseline_descriptor_sha),
        ("弱轮角候选（seed 0）", selection["selected"]["steps"], selection["checkpoint_sha256"],
         selection["parameter_digest"], selection["descriptor_sha256"]),
    )
    _require(tuple(model["id"] for model in results["policies"]) == POLICY_IDS, "Unexpected models or order")
    models = {}
    for model, (label, steps, checkpoint_sha, parameter_digest, descriptor_sha) in zip(results["policies"], expected):
        source = model["source"]
        _require(source["id"] == model["id"] and source["training_steps"] == steps
                 and source["checkpoint_sha256"] == checkpoint_sha and source["parameter_digest"] == parameter_digest
                 and source["descriptor_sha256"] == model["descriptor_sha256"] == descriptor_sha,
                 "Model identity differs from public evidence")
        models[model["id"]] = {
            "id": model["id"], "label": label, "checkpoint": Path(source["checkpoint"]).name,
            "trainingSteps": steps, "checkpointSha256": checkpoint_sha, "parameterSha256": parameter_digest,
            "descriptorSha256": model["descriptor_sha256"], "policySha256": model["policy_sha256"],
        }
    return models


def _replays(package, cases, by_case):
    scene = _load(package / SCENE_FILE)
    _require(scene.get("schemaVersion") == 1 and scene.get("upAxis") == "z" and scene.get("meshes"),
             "Invalid replay scene")
    stride = 3 + 12 * len(scene["meshes"])
    for case in cases:
        case_id = case["id"]
        replay = _load(package / f"replay-{case_id}.json")
        _require(replay.get("schemaVersion") == 1 and replay.get("caseId") == case_id
                 and tuple(lane["policyId"] for lane in replay["lanes"]) == POLICY_IDS
                 and len(replay["cameraTarget"]) == 3
                 and all(math.isfinite(v) for v in replay["cameraTarget"]), "Invalid replay registration")
        duration = max(case[lane]["survivalSeconds"] for lane in ("baseline", "candidate"))
        _require(replay["durationSeconds"] == duration, "Replay horizon differs from measured horizon")
        for lane in replay["lanes"]:
            reference = by_case[lane["policyId"], case_id]["trace"]
            raw = b64decode(lane["frames"], validate=True)
            _require(lane["frameStride"] == stride and len(raw) == lane["frameCount"] * stride * 4
                     and 2 <= lane["frameCount"] <= len(reference["t_s"]), "Invalid replay frame layout")
            old_step = -1
            for index in range(lane["frameCount"]):
                seconds, drift, pitch = struct.unpack_from("<3f", raw, index * stride * 4)
                step = round(seconds / CONTROL_DT)
                _require(old_step < step < len(reference["t_s"])
                         and math.isclose(seconds, reference["t_s"][step], rel_tol=0., abs_tol=5e-6),
                         "Replay samples differ from recorded control intervals")
                x, y, _ = reference["base_position_m"][step]
                x0, y0, _ = reference["base_position_m"][0]
                _require(math.isclose(drift, math.hypot(x - x0, y - y0), abs_tol=5e-7)
                         and math.isclose(pitch, math.degrees(reference["pitch_rad"][step]), abs_tol=5e-6),
                         "Replay drift or pitch differs from physical trace")
                if index == 0:
                    _require(step == 0, "Replay omits reset state")
                old_step = step
            _require(old_step == len(reference["t_s"]) - 1, "Replay omits actual terminal sample")


def _source_archive(evaluation, results, package, report):
    expected_fields = {f"world_{index}_{name}.npy" for index in range(len(CASE_IDS)) for name in ARRAY_FIELDS}
    member_data = {}
    paths = []
    for index, policy_id in enumerate(POLICY_IDS):
        filename = f"policy-{index}-long.npz"
        path = evaluation / filename
        digest = _sha_file(path)
        evidence = results["preparation_evidence"]["historical_parity"][policy_id]
        _require(evidence["arrays_exact"] is True and evidence["compared_arrays"] == len(expected_fields)
                 and evidence["reproduced_npz"] == filename
                 and digest == evidence["reproduced_npz_sha256"] == evidence["historical_npz_sha256"],
                 "Frozen raw trajectory identity differs from reproduction evidence")
        with ZipFile(path) as native:
            actual = native.namelist()
            _require(set(actual) == expected_fields and len(actual) == len(expected_fields),
                     "Raw NPZ omits a world or a trace field")
        member = f"{policy_id}.npz"
        member_data[member] = {"sha256": digest, "size": path.stat().st_size, "policyId": policy_id}
        paths.append((path, member))
    provenance = results["preparation_evidence"]
    metadata = {
        "schemaVersion": 1, "id": COMPARISON_ID, "format": "NumPy NPZ (unaltered original evaluator output)",
        "models": [report["baseline"], report["candidate"]],
        "conditions": report["definition"], "cases": report["cases"],
        "initialStates": [{"world": index, **item} for index, item in enumerate(results["initial_states"])],
        "assetSha256": provenance["asset_sha256"], "xmlSha256": provenance["xml_sha256"],
        "nativeModuleSha256": provenance["native_module_sha256"],
        "sourceEvaluationSha256": _sha_file(evaluation / "results.json"),
        "naming": "world_<world index>_<field>. Rows are post-control; t=(row+1)*controlDtSeconds. "
                  "Initial state and indexing are given above. The raw evaluator can record later auto-resets; "
                  "truncate at the first done for published metrics.",
        "controlDtSeconds": CONTROL_DT, "physicsDtSeconds": PHYSICS_DT,
        "fields": ARRAY_FIELDS, "files": member_data,
    }
    with tempfile.NamedTemporaryFile(dir=package, suffix=".zip", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_STORED) as archive:
            for source, member in paths:
                archive.write(source, member)
            archive.writestr("manifest.json", _json_bytes(metadata))
        _require(temporary.stat().st_size <= FILE_LIMITS[ARCHIVE_FILE], "Trajectory archive exceeds download limit")
        for source, member in paths:
            _require(_sha_file(source) == member_data[member]["sha256"], "Raw NPZ changed during packaging")
        temporary.replace(package / ARCHIVE_FILE)
    finally:
        temporary.unlink(missing_ok=True)


def build(evaluation, package, public_root):
    results = _load(evaluation / "results.json")
    inputs, selection, baseline_descriptor_sha, public = _public_evidence(public_root)
    _require(results.get("kind") == "balance_diagnostics" and results.get("schema_version") == 1
             and results.get("horizon_s") == HORIZON and results["initial_states"] == inputs["initial_states"]
             and tuple(item["id"] for item in results["initial_states"]) == CASE_IDS,
             "Comparison must use the frozen five initial states and 120-second horizon")
    provenance = results["preparation_evidence"]
    options = provenance["options"]
    state_hash = sha256(json.dumps(results["initial_states"], sort_keys=True, allow_nan=False,
                                   separators=(",", ":")).encode())
    _require(provenance["initial_states_sha256"] == results["initial_states_sha256"] == state_hash
             and options["control_dt_s"] == CONTROL_DT and options["physics_dt_s"] == PHYSICS_DT,
             "Frozen evaluation conditions differ")
    models = _models(results, inputs, selection, baseline_descriptor_sha)
    by_case = {(item["policy_id"], item["initial_state_id"]): item for item in results["cases"]}
    _require(len(by_case) == len(results["cases"]) == len(POLICY_IDS) * len(CASE_IDS), "Duplicate or missing cases")
    cases = []
    for index, item in enumerate(results["initial_states"]):
        case_id = item["id"]
        metrics = []
        for policy_id in POLICY_IDS:
            case = by_case[policy_id, case_id]
            trace = case["trace"]
            _require(trace["metadata"]["initial_states_sha256"] == state_hash
                     and trace["metadata"]["policy_sha256"] == models[policy_id]["policySha256"]
                     and math.isclose(trace["pitch_rad"][0], PITCH[index], rel_tol=0., abs_tol=1e-12),
                     "Trajectory input identity differs")
            current = _metrics(case)
            _compare_public(current, policy_id, case_id, public)
            metrics.append(current)
        baseline, candidate = metrics
        delta = {key: candidate[key] - baseline[key] if candidate[key] is not None and baseline[key] is not None
                 else None for key in METRIC_KEYS}
        cases.append({
            "id": case_id, "label": item["label"], "initialPitchRad": PITCH[index],
            "partition": "primary" if index < 3 else "heldout",
            "baseline": baseline, "candidate": candidate, "delta": delta,
            "replayUrl": f"{PREFIX}-replay?caseId={case_id}",
        })
    _replays(package, cases, by_case)
    report = {
        "schemaVersion": 1, "id": COMPARISON_ID, "title": "成熟基线与弱轮角候选",
        "baseline": models["mature"], "candidate": models["weak"],
        "definition": {
            "horizonSeconds": HORIZON, "controlHz": round(1 / CONTROL_DT), "physicsHz": round(1 / PHYSICS_DT),
            "deltaDirection": "候选减基线", "metrics": METRIC_LABELS,
            "scope": "两份冻结策略在同一仿真条件下重新回放，包含三个主要初态和两个预留初态。候选为历史阶段筛选所得。",
        },
        "worstCaseId": min(cases, key=_case_key)["id"], "worstCaseRule": WORST_RULE,
        "cases": cases, "sceneUrl": f"{PREFIX}-scene", "archiveUrl": f"{PREFIX}-archive",
    }
    _source_archive(evaluation, results, package, report)
    report["archiveSha256"] = _sha_file(package / ARCHIVE_FILE)
    (package / REPORT_FILE).write_bytes(_json_bytes(report))
    files = {name: {"sha256": _sha_file(package / name), "size": (package / name).stat().st_size}
             for name in FILE_LIMITS if name != "manifest.json"}
    _require(all(info["size"] <= FILE_LIMITS[name] for name, info in files.items()), "Package exceeds route limits")
    (package / "manifest.json").write_bytes(_json_bytes({"schemaVersion": 1, "id": COMPARISON_ID, "files": files}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--public-root", type=Path,
                        default=Path(__file__).resolve().parents[2] / "docs/archives/balance-20261117/wheel-hold-ablation-20261116")
    args = parser.parse_args()
    report = build(args.evaluation, args.package, args.public_root)
    print(json.dumps({"cases": len(report["cases"]), "worstCaseId": report["worstCaseId"],
                      "archiveSha256": report["archiveSha256"]}))


if __name__ == "__main__":
    main()

"""Bounded historical experiment DTOs; no controller, model or simulator imports.

The adjacent catalog is also the explicit minimal deployment file manifest.
Only registered archive files are read. Recorded parameter evidence never grants
live preview or continuation rights.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import stat
import time

if __package__:
    from experiments.experiment_tools import load_study, select_snapshot, summarize
    from .workbench_api import WorkbenchError
else:
    from experiment_tools import load_study, select_snapshot, summarize
    from workbench_api import WorkbenchError


MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_ASSET_BYTES = 8 * 1024 * 1024
CATALOG_PATH = Path(__file__).with_name("workbench-experiment-catalog.json")
SELECTION_METRIC = "first_30s_rms_xy_displacement_m"
PARTITION_LABELS = {"primary": "主初态", "heldout": "预留初态"}
METRIC_LABELS = {
    "max_xy_displacement_m": "最大位移",
    "rms_xy_displacement_m": "位移 RMS",
    "last_10s_mean_xy_displacement_m": "末10秒平均位移",
    "horizontal_speed_rms_m_s": "水平速度 RMS",
    "pitch_error_rms_deg": "俯仰误差 RMS",
    "in_band_seconds_after_settling": "姿态合格时间",
    "within_1cm_seconds_after_settling": "1厘米内累计时间",
}


def _json(data):
    def reject(_):
        raise ValueError("Nonfinite JSON")

    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Duplicate JSON field")
            value[key] = item
        return value

    return json.loads(data, parse_constant=reject, object_pairs_hook=unique)


def _error(code="history_unavailable", status=503, message="历史实验资料不可读取。"):
    return WorkbenchError(code, status, message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _catalog():
    try:
        value = _json(CATALOG_PATH.read_bytes())
        if value.get("schemaVersion") != 1 or len(value["studies"]) != 2:
            raise ValueError("Invalid catalog")
        return value
    except (OSError, ValueError, TypeError, KeyError):
        raise _error() from None


def packaged_files():
    """Return the fixed relative paths and public archive hashes for deployment."""
    return [dict(relativePath=item["path"], sha256=item["sha256"])
            for study in _catalog()["studies"] for item in study["files"]]


def _capabilities():
    return {"preview": False, "resume": False}


def _unknown_evidence():
    return {"kind": "unknown", "status": "unknown", "currentVerification": "unverified",
            "canResume": False, "canPreview": False, "checkpointSha256": None,
            "descriptorSha256": None, "optimizerState": "unknown"}


class ExperimentReader:
    """Read immutable, registered historical records, without writing any input."""

    def __init__(self, data_root=None):
        bundled = Path(__file__).with_name("workbench-experiment-data")
        if data_root is not None:
            self.root = Path(data_root).absolute()
        elif bundled.exists() or bundled.is_symlink():
            self.root = bundled.absolute()
        else:
            self.root = Path(__file__).resolve().parents[2] / "docs/archives/balance-20261117"
        self.catalog = _catalog()

    def _study_spec(self, study_id):
        if not isinstance(study_id, str):
            raise _error("invalid_query", 400, "实验标识无效。")
        for item in self.catalog["studies"]:
            if item["id"] == study_id:
                return item
        raise _error("not_found", 404, "未登记该历史实验。")

    def _path(self, relative, *, optional=False):
        parts = Path(relative).parts
        if not parts or Path(relative).is_absolute() or any(p in ("..", ".") for p in parts):
            raise _error("source_invalid", 503, "历史资料登记路径无效。")
        path = self.root
        for part in (None, *parts):
            if part is not None:
                path = path / part
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                if optional:
                    return None
                raise _error() from None
            except OSError:
                raise _error() from None
            if (stat.S_ISLNK(metadata.st_mode) or
                    getattr(metadata, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
                raise _error("source_invalid", 503, "历史资料不允许链接或重解析路径。")
        if not path.is_file() or not path.resolve().is_relative_to(self.root.resolve()):
            raise _error("source_invalid", 503, "历史资料路径无效。")
        return path

    def _read(self, item):
        path = self._path(item["path"], optional=not item.get("required", False))
        if path is None:
            return None
        limit = MAX_JSON_BYTES if path.suffix == ".json" else MAX_ASSET_BYTES
        try:
            if path.stat().st_size > limit:
                raise _error("resource_too_large", 413, "历史资料超过读取上限。")
            with path.open("rb") as stream:
                data = stream.read(limit + 1)
            if len(data) > limit:
                raise _error("resource_too_large", 413, "历史资料超过读取上限。")
        except OSError:
            raise _error() from None
        if _sha(data) != item["sha256"]:
            raise _error("source_invalid", 503, "历史资料与登记的归档校验值不符。")
        return data

    def _loaded(self, study_id):
        spec = self._study_spec(study_id)
        files = {}
        warnings = []
        for item in spec["files"]:
            data = self._read(item)
            files[item["role"]] = data
            if data is None:
                warnings.append({"code": "history_evidence_missing", "message": "部分已登记历史证据缺失。",
                                 "assetId": item.get("assetId")})
        revision = "sha256:" + _sha(json.dumps({"catalog": spec, "files":
            {item["role"]: _sha(files[item["role"]]) if files[item["role"]] is not None else None
             for item in spec["files"]}}, sort_keys=True, separators=(",", ":")).encode())
        # load_study has one implicit optional descriptor input. It is deliberately
        # absent from the public package, so fail closed if an unregistered file is
        # inserted instead of permitting the adapter to follow it.
        descriptor = self.root / spec["selectionDirectory"] / "descriptor.json"
        if descriptor.exists() or descriptor.is_symlink():
            raise _error("source_invalid", 503, "历史包包含未登记的模型描述输入。")
        try:
            raw = _json(files["summary"])
            study = load_study(self.root / spec["summary"])
            report = summarize(study)
            if _sha((self.root / spec["summary"]).read_bytes()) != _sha(files["summary"]):
                raise ValueError("Source changed during read")
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
            raise _error("source_invalid", 503, "历史实验摘要格式无效或读取时发生变化。") from None
        return spec, files, revision, warnings, raw, study, report

    @staticmethod
    def _require_revision(expected, supplied):
        if supplied is not None and (not isinstance(supplied, str) or not supplied):
            raise _error("invalid_query", 400, "资料版本无效。")
        if supplied is not None and supplied != expected:
            raise _error("revision_conflict", 409, "历史资料版本已变化，请重新读取。")

    @staticmethod
    def _envelope(revision, warnings):
        return {"schemaVersion": 1, "revision": revision, "readAtMs": int(time.time() * 1000),
                "source": {"kind": "historical_archive", "consistency": "per_file",
                           "recordedAtMs": None, "archiveDate": "2026-11-17"},
                "warnings": warnings}

    @staticmethod
    def _item(spec, revision, raw, study):
        conditions = {condition["id"]: condition["label"] for condition in study["conditions"]}
        contract = raw.get("training_statuses", {})
        origin = raw.get("model_origin", {})
        return {"id": spec["id"], "title": spec["title"], "origin": "historical",
                "variable": spec["variable"], "baselineLabel": conditions[study["comparison"]["baseline"]],
                "treatmentLabel": conditions[study["comparison"]["treatment"]],
                "seedCount": len(study["seeds"]), "stepsPerRun": contract.get("steps_per_run"),
                "startingPoint": {"label": "成熟平衡模型", "parameterDigest": contract.get("initial_array_digest"),
                                  "checkpointSha256": origin.get("checkpoint_sha256")},
                "capabilities": _capabilities(), "revision": revision}

    def list(self, offset=0, limit=20, revision=None):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise _error("invalid_query", 400, "分页范围无效。")
        loaded = [self._loaded(item["id"]) for item in self.catalog["studies"]]
        current = "sha256:" + _sha("\n".join(row[2] for row in loaded).encode())
        self._require_revision(current, revision)
        warnings = [warning for row in loaded for warning in row[3]]
        items = [self._item(row[0], row[2], row[4], row[5]) for row in loaded]
        return {**self._envelope(current, warnings), "items": items[offset:offset + limit],
                "pagination": {"offset": offset, "limit": limit, "total": len(items),
                               "nextOffset": offset + limit if offset + limit < len(items) else None}}

    @staticmethod
    def _recorded_evidence(spec, files):
        if files.get("selected-summary") is None or files.get("selected-verification") is None:
            return None, _unknown_evidence()
        try:
            selected = _json(files["selected-summary"])
            verified = _json(files["selected-verification"])
            point = selected["selected"]
            identity = (f"weak_wheel-seed-{point['seed']}@{point['steps']}" if spec["format"] == "wheel_hold_ablation_summary"
                        else f"{point['policy_id']}@{point['steps']}")
            if verified.get("phase") != "verified":
                return None, _unknown_evidence()
            evidence = _unknown_evidence()
            evidence.update(kind="descriptor_only", status="historical_record", optimizerState="unavailable")
            digest = selected.get("descriptor_sha256", verified.get("descriptor_sha256"))
            evidence["descriptorSha256"] = digest if _valid_sha(digest) else None
            if spec["format"] == "wheel_hold_ablation_summary":
                error = verified.get("checkpoint_to_saved_policy_action_max_abs_error")
                checkpoint = selected.get("checkpoint_sha256")
                if not (verified.get("all_parameter_leaves_finite") is True and type(error) in (float, int) and
                        math.isfinite(error) and 0 <= error <= 1e-6 and _valid_sha(checkpoint) and
                        checkpoint == verified.get("checkpoint_sha256") and _valid_sha(selected.get("parameter_digest")) and
                        selected.get("parameter_digest") == verified.get("complete_parameter_digest")):
                    return None, _unknown_evidence()
                evidence.update(kind="recorded_full_parameters", checkpointSha256=checkpoint, optimizerState="restart")
            return identity, evidence
        except (ValueError, TypeError, KeyError):
            return None, _unknown_evidence()

    def detail(self, study_id, revision=None):
        spec, files, current, warnings, raw, study, report = self._loaded(study_id)
        self._require_revision(current, revision)
        selected_id, evidence = self._recorded_evidence(spec, files)
        selection = None
        try:
            chosen = select_snapshot(study, condition=study["comparison"]["treatment"], metric=SELECTION_METRIC)
            selection = {"metric": SELECTION_METRIC, "partition": "primary", "condition": chosen["condition"],
                         "selectedId": chosen["selected"]["id"], "eligibleCandidates": chosen["eligible_candidates"],
                         "retrospective": True}
        except ValueError:
            warnings.append({"code": "no_eligible_snapshot", "message": "没有满足主初态时域资格的阶段。"})
        snapshots = []
        for point in study.get("snapshots", []):
            snapshots.append({"id": point["id"], "condition": point["condition"], "seed": point["seed"],
                              "step": point["step"], "partition": point["partition"],
                              "values": copy.deepcopy(point["values"]), "eligible": copy.deepcopy(point["eligible"]),
                              "completeHorizons": {window: point["eligible"][window + "_rms_xy_displacement_m"]
                                                   for window in ("first_30s", "first_120s")},
                              "parameterEvidence": copy.deepcopy(evidence if point["id"] == selected_id else _unknown_evidence()),
                              "recommended": bool(selection and selection["selectedId"] == point["id"])})
        metrics = []
        for metric in study["metrics"]:
            window, short = next((w, metric["id"].removeprefix(w + "_"))
                                 for w in ("first_30s", "first_120s") if metric["id"].startswith(w + "_"))
            metrics.append({**metric, "label": ("30秒 · " if window == "first_30s" else "120秒 · ") + METRIC_LABELS[short]})
        assets = [{"id": "paired-report", "label": "配对结果 JSON", "kind": "json", "contentType": "application/json; charset=utf-8"},
                  {"id": "selected-evidence", "label": "已记录模型证据 JSON", "kind": "json", "contentType": "application/json; charset=utf-8"}]
        for item in spec["files"]:
            if item.get("assetId") and files[item["role"]] is not None:
                assets.append({"id": item["assetId"], "label": item["label"], "kind": "image", "contentType": "image/png"})
        return {**self._envelope(current, warnings), "study": self._item(spec, current, raw, study),
                "report": report, "metrics": metrics,
                "partitions": [{"id": key, "label": PARTITION_LABELS[key], "caseCount": len(cases)}
                               for key, cases in study["partitions"].items()],
                "snapshots": snapshots, "selection": selection, "assets": assets,
                "recordedParameterEvidence": {"snapshotId": selected_id, **evidence},
                "notes": ["历史记录；未重新训练或重新计算轨迹。", "固定初态先在 seed 内汇总，不计为独立训练 seed。",
                          "完整参数标记仅表示记录时证据；公开包不含模型，当前续训与实时预览均未验证。"]}

    def asset(self, study_id, asset_id, revision=None):
        if not isinstance(asset_id, str):
            raise _error("invalid_query", 400, "证据标识无效。")
        detail = self.detail(study_id, revision)
        if asset_id == "paired-report":
            body = detail["report"]
        elif asset_id == "selected-evidence":
            body = {"schemaVersion": 1, "studyId": study_id, "revision": detail["revision"],
                    "selection": detail["selection"], "recordedParameterEvidence": detail["recordedParameterEvidence"],
                    "notes": detail["notes"]}
        else:
            spec = self._study_spec(study_id)
            item = next((item for item in spec["files"] if item.get("assetId") == asset_id), None)
            if item is None:
                raise _error("not_found", 404, "未登记该历史证据。")
            data = self._read(item)
            if data is None:
                raise _error("not_found", 404, "该历史证据缺失。")
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise _error("source_invalid", 503, "历史图像格式无效。")
            return data, "image/png"
        return json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8"

"""Small persistent supervisor for the independent author-template CPU workflow."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
from uuid import uuid4

if os.name == "nt":
    import msvcrt
else:
    import fcntl

if __package__:
    from .policy_modules import DEFAULT_POLICY_ID, list_policies, load_policy, parse_policy
    from .workbench_api import WorkbenchError
    from .workbench_legwheel_drive import DriveManager, DriveSource
else:
    from policy_modules import DEFAULT_POLICY_ID, list_policies, load_policy, parse_policy
    from workbench_api import WorkbenchError
    from workbench_legwheel_drive import DriveManager, DriveSource


ID = re.compile(r"[0-9a-f]{32}\Z")
SHA = re.compile(r"[0-9a-f]{64}\Z")
STAGES = ("import", "verify", "train")
RUNNER_PHASES = {"verify": "author", "train": "train"}
LIMITS = {"verify": 180, "train": 900}
PROGRESS_STAGES = frozenset(("verifying_assets", "author_kinematic", "author_closed_loop",
                              "training", "saving", "reloading", "evaluating", "complete"))
MAX_REPORT = 256 * 1024
MAX_RECENT = 20


def _time():
    return datetime.now(timezone.utc).isoformat()


def _id(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("无效的实验标识。")
    return value


def _sha(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def _finite(value):
    return type(value) in {float, int} and math.isfinite(value)


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf8")


def _reject_constant(_):
    raise ValueError("实验报告包含无效数字。")


def _read(path):
    if path.is_symlink():
        raise ValueError("实验文件不能使用链接。")
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_REPORT + 1)
    except FileNotFoundError:
        return None
    if len(data) > MAX_REPORT:
        raise ValueError("实验报告超过读取上限。")
    return json.loads(data, parse_constant=_reject_constant)


def _write(path, value, *, new=False):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(_json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        if new:
            if os.name == "nt":
                os.rename(temp, path)  # Windows rename refuses an existing destination.
            else:
                os.link(temp, path)
        else:
            os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _lease(path, *, block):
    stream = path.open("a+b")
    try:
        if os.name == "nt":
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if block else msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX if block else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        if block:
            raise
        return None
    return stream


def _error(code, status, message):
    return WorkbenchError(code, status, message)


def _blank_stage():
    return {"status": "idle", "error": None, "report": None, "progress": None}


def _user_policy_path(root, module_id):
    if root.is_symlink():
        raise _error("legwheel_policy_unavailable", 503, "已保存策略的目录不能使用链接。")
    return root / f"{module_id}.json"


def _registered_policy_summary(spec, source):
    declaration = spec.to_dict()
    return {"id": spec.id, "label": spec.label, "source": source, "fingerprint": spec.fingerprint,
            "architectureSha256": spec.fingerprint, "exportSupported": False, "actor": spec.actor_dto(),
            "policySchemaVersion": declaration["schemaVersion"], "declaration": declaration}


def _policy_catalog(user_root, warnings=None):
    warnings = warnings if warnings is not None else []
    try:
        installed = list_policies(warnings=warnings)
    except (OSError, ValueError):
        installed = [_policy_module({})]
        warnings.append({"code": "registry_unavailable"})
    rows = {}
    for item in installed:
        fingerprint = item["fingerprint"]
        if fingerprint is None:
            rows[item["id"]] = {**item, "architectureSha256": None, "exportSupported": True, "declaration": None}
        else:
            try:
                spec = load_policy(item["id"], expected_fingerprint=fingerprint)
            except (OSError, ValueError):
                warnings.append({"id": item["id"], "code": "installed_policy_unavailable"})
                continue
            rows[item["id"]] = _registered_policy_summary(spec, item["source"])
    # The registry and user declarations share one immutable identifier space.
    if user_root.is_symlink():
        warnings.append({"code": "user_policy_directory_unavailable"})
        return list(rows.values())
    for path in sorted(user_root.glob("*.json")):
        try:
            spec = parse_policy(_read(_user_policy_path(user_root, path.stem)), expected_id=path.stem)
        except (OSError, ValueError):
            warnings.append({"id": path.stem[:40], "code": "user_policy_unavailable"})
            continue
        installed_item = rows.get(spec.id)
        if installed_item is not None and installed_item["architectureSha256"] != spec.fingerprint:
            warnings.append({"id": spec.id, "code": "installed_policy_shadowed"})
        # A later release can register an existing user's ID. Keep the previously
        # saved choice selectable, while prior experiments still use their freeze.
        rows[spec.id] = _registered_policy_summary(spec, "user")
    return list(rows.values())


def _policy_module(record):
    if "policyModule" in record:
        return record["policyModule"]
    # Records written before the selector always used the built-in author network.
    return {"id": DEFAULT_POLICY_ID, "label": "原版 Actor", "source": "original",
            "fingerprint": None, "architectureSha256": None, "exportSupported": True}


def _resolve_policy(module_id, fingerprint, user_root):
    item = next((row for row in _policy_catalog(user_root) if row["id"] == module_id), None)
    if item is None:
        raise _error("legwheel_policy_not_found", 404, "找不到已登记的策略模块。")
    if fingerprint is not None and fingerprint != item["architectureSha256"]:
        raise _error("legwheel_policy_changed", 409, "策略模块版本发生变化，请刷新后重新选择。")
    # The graph and canonical declaration were produced by the same parsed spec.
    return {key: value for key, value in item.items() if key != "declaration"}, item["declaration"]


def _input_digest(source, files, module=None):
    identity = {"source": source, "files": files}
    if module is not None:
        identity.update(policyModuleId=module["id"], policyModuleFingerprint=module["architectureSha256"])
    return hashlib.sha256(_json_bytes(identity)).hexdigest()


def _public_report(report, stage, manifest, module=None):
    phase = RUNNER_PHASES[stage]
    if (not isinstance(report, dict) or report.get("schemaVersion") != 1 or report.get("status") != "succeeded"
            or report.get("phase") != phase or report.get("assetDigest") != manifest["assetDigest"]):
        raise ValueError("报告与当前实验的资产或阶段不一致。")
    xml = next(item["sha256"] for item in manifest["files"] if item["path"] == manifest["entrypoint"])
    if report.get("plantXmlSha256") != xml or not _finite(report.get("elapsedSeconds")):
        raise ValueError("报告未证明使用了此实验导入的物理模型。")
    context = {key: report[key] for key in
               ("schemaVersion", "phase", "status", "assetDigest", "plantXmlSha256", "elapsedSeconds")}
    if stage == "verify":
        result = report["closedLoop"]
        kinematic = report.get("kinematic")
        if (result.get("stepsCompared") != 600 or not _sha(result.get("authorPolicySha256"))
                or type(result.get("failures")) is not int or result["failures"] != 0
                or type(result.get("resets")) is not int or result["resets"] != 0
                or not isinstance(kinematic, list) or len(kinematic) != 6
                or not all(isinstance(item, dict) and item.get("ok") is True for item in kinematic)):
            raise ValueError("原作者策略闭环验证缺少600步真实证据。")
        fields = ("stepsCompared", "controlDtSeconds", "simulatedSeconds", "failures", "resets",
                  "maxErrors", "authorCheckpoint", "authorPolicySha256", "authorHeaderSha256",
                  "probeSourceSha256", "commandSegments")
        return {**context, "kinematic": kinematic, "closedLoop": {key: result[key] for key in fields}}
    training, evaluation = report["training"], report["evaluation"]
    requested, steps = evaluation.get("requestedControlSteps"), evaluation.get("controlSteps")
    checkpoint_sha = training.get("checkpointSha256")
    export_supported = module is None or module["exportSupported"]
    if (training.get("device") != "cpu" or type(training.get("steps")) is not int
            or training["steps"] != 16 or training["steps"] != training.get("stepsRequested")
            or training.get("trainEnvironments") != 2 or training.get("evalEnvironments") != 2
            or training.get("restoredFrom", False) is not None or not _sha(checkpoint_sha)
            or training.get("checkpoint") != "checkpoints/000000000016"
            or not _finite(training.get("restoreMaxAbsError"))
            or evaluation.get("policySource") != "reloaded_checkpoint" or evaluation.get("finite") is not True
            or evaluation.get("checkpointSha256") != checkpoint_sha
            or training.get("checkpoint") != evaluation.get("checkpoint")
            or requested != 600 or type(steps) is not int or not 0 < steps <= requested
            or not _sha(evaluation.get("trajectorySha256")) or not _sha(evaluation.get("actionSha256"))):
        raise ValueError("CPU 训练、保存重载与评估的证据不一致。")
    if export_supported:
        if (training.get("exportSupported", True) is not True or not _sha(training.get("exportSha256"))
                or not _finite(training.get("exportMaxAbsError"))):
            raise ValueError("原版部署导出缺少可核验的证据。")
    elif (training.get("exportSupported") is not False or training.get("exportSha256") is not None
          or training.get("exportMaxAbsError") is not None):
        raise ValueError("此策略模块没有原版部署导出能力。")

    validation = None
    if not export_supported:
        policy = training.get("policyModule")
        if (not isinstance(policy, dict) or policy.get("id") != module["id"]
                or policy.get("architectureSha256") != module["architectureSha256"]
                or evaluation.get("architectureSha256") != module["architectureSha256"]):
            raise ValueError("训练与重载架构不属于此实验登记的策略模块。")
        validation = training.get("validation")
        metrics = ("logitsRestoreMaxAbsError", "observationNormalizationMaxAbsError", "numpyLogitsMaxAbsError",
                   "numpyActionMaxAbsError", "skipLogitsMaxAbsDelta", "skipGradientMaxAbsDelta",
                   "trainedActorMaxAbsDelta", "normalizerCount")
        if (not isinstance(validation, dict) or type(validation.get("probeCount")) is not int
                or validation["probeCount"] <= 0
                or not all(_finite(validation.get(key)) and validation[key] >= 0 for key in metrics)
                or validation["trainedActorMaxAbsDelta"] <= 0 or validation["normalizerCount"] <= 0):
            raise ValueError("自定义策略缺少可核验的训练、重载或推理证据。")
        validation = {key: validation[key] for key in ("probeCount", *metrics)}
    series = evaluation.get("series")
    if (evaluation.get("seriesColumns") != ["timeSeconds", "xyDriftMm", "pitchDegrees", "reward"]
            or not isinstance(series, list) or not 2 <= len(series) <= 120
            or not all(isinstance(row, list) and len(row) == 4 and all(_finite(v) for v in row) for row in series)):
        raise ValueError("重载评估缺少有效的采样曲线。")
    train_fields = ("device", "steps", "stepsRequested", "trainEnvironments", "evalEnvironments", "restoredFrom",
                    "elapsedSeconds", "checkpoint", "checkpointSha256", "exportSha256", "restoreMaxAbsError",
                    "exportMaxAbsError")
    eval_fields = ("policySource", "checkpoint", "checkpointSha256", "requestedControlSteps", "controlSteps",
                   "controlDtSeconds", "simulatedSeconds", "terminated", "terminationReason", "finite",
                   "trajectorySha256", "actionSha256", "totalReward", "maxXyDriftMm", "pitchRmsDegrees",
                   "seriesColumns", "series")
    train_result = {key: training.get(key) for key in train_fields}
    train_result.update(exportSupported=export_supported)
    eval_result = {key: evaluation[key] for key in eval_fields}
    if module is not None:
        train_result.update(policyModule=module, validation=validation)
        eval_result["architectureSha256"] = module["architectureSha256"]
    return {**context, "training": train_result, "evaluation": eval_result}


class LegwheelService:
    def __init__(self, artifacts, original_root, *, python=None, assets=None, run_phase=None):
        self.root = Path(artifacts).resolve() / "workbench-legwheel"
        self.policy_root = self.root / "policy-modules"
        self.original_root = Path(original_root).resolve()
        self.python = python or sys.executable
        if assets is None:
            if __package__:
                from .workbench_legwheel_assets import LegwheelAssets
            else:
                from workbench_legwheel_assets import LegwheelAssets
            assets = LegwheelAssets(self.original_root)
        self.assets = assets
        self.run_phase = run_phase or self._run_phase
        self.drive = DriveManager(self._drive_source, self._reserve_drive)

    @contextmanager
    def _locked(self):
        with _lease(self.root / "manager.lock", block=True):
            yield

    def _record(self, experiment_id):
        directory = self.root / _id(experiment_id)
        if directory.is_symlink():
            raise _error("legwheel_invalid_record", 503, "实验记录路径无效。")
        record = _read(directory / "experiment.json")
        if record is not None and (not isinstance(record, dict) or record.get("id") != experiment_id
                                   or record.get("schemaVersion") != 1):
            raise _error("legwheel_invalid_record", 503, "实验记录身份无效。")
        return record

    def _save(self, record):
        path = self.root / record["id"] / "experiment.json"
        path.parent.mkdir(exist_ok=True)
        record["updatedAt"] = _time()
        _write(path, record)

    def _reconcile(self):
        path = self.root / "active.json"
        active = _read(path)
        if active is None:
            return None
        lease = _lease(self.root / "active.lock", block=False)
        if lease is None:
            return active
        with lease:
            record = self._record(active["experimentId"])
            if record is not None:
                state = record["stages"][active["stage"]]
                if state["status"] == "running" and state.get("attempt") == active["attempt"]:
                    state.update(status="failed", error="上次执行已中断，可以重试。", progress=None)
                    self._save(record)
            path.unlink(missing_ok=True)
        return None

    def _attempt_path(self, record, stage):
        attempt_id = _id(record["stages"][stage]["attempt"])
        return self.root / record["id"] / stage / attempt_id

    def _reserve_drive(self):
        return _lease(self.root / "drive.lock", block=False)

    def _drive_source(self, experiment_id):
        if not self.root.exists():
            raise _error("legwheel_not_found", 404, "找不到此原版实验。")
        with self._locked():
            record = self._record(experiment_id)
            if record is None:
                raise _error("legwheel_not_found", 404, "找不到此原版实验。")
            stage = record["stages"]["train"]
            if stage["status"] != "succeeded":
                raise _error("drive_checkpoint_unavailable", 409, "此实验尚未完成短训和重载评估。")
            try:
                return self._verified_drive_source(record, stage["report"])
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                raise _error("drive_checkpoint_unavailable", 409, "此实验缺少可核验的试驾 checkpoint。") from None

    def _verified_drive_source(self, record, report):
        imported, attempt = self._attempt_path(record, "import"), self._attempt_path(record, "train")
        manifest = imported / "asset-manifest.json"
        if manifest.resolve(strict=True) != manifest or _read(manifest) != record["stages"]["import"]["report"]:
            raise ValueError("Asset identity changed")
        training, evaluation = report["training"], report["evaluation"]
        digest = training["checkpointSha256"]
        if (report["assetDigest"] != record["assetDigest"] or training["checkpoint"] != "checkpoints/000000000016"
                or evaluation["checkpoint"] != training["checkpoint"] or not _sha(digest)
                or evaluation["checkpointSha256"] != digest or evaluation["policySource"] != "reloaded_checkpoint"
                or evaluation["finite"] is not True):
            raise ValueError("Checkpoint provenance changed")
        checkpoint = attempt / training["checkpoint"]
        if checkpoint.resolve(strict=True) != checkpoint or not checkpoint.is_dir():
            raise ValueError("Checkpoint is outside the completed attempt")
        policy = None
        spec = record.get("policySpec")
        if spec is not None:
            module = _policy_module(record)
            policy = imported / "policy-module.json"
            copied = checkpoint / "policy-module.json"
            fingerprint = parse_policy(spec, expected_id=module["id"]).fingerprint
            if (policy.resolve(strict=True) != policy or copied.resolve(strict=True) != copied
                    or _read(policy) != spec or _read(copied) != spec
                    or fingerprint != module["architectureSha256"] or fingerprint != evaluation["architectureSha256"]
                    or training["policyModule"]["id"] != module["id"]
                    or training["policyModule"]["architectureSha256"] != fingerprint):
                raise ValueError("Frozen policy does not match the reloaded checkpoint")
        elif _policy_module(record)["architectureSha256"] is not None:
            raise ValueError("Missing frozen policy")
        return DriveSource(self.original_root, str(self.python), manifest, checkpoint, digest, policy)

    @staticmethod
    def _log_path(attempt):
        return attempt.with_suffix(".log")

    def _progress(self, record, stage):
        if stage not in RUNNER_PHASES:
            return {"stage": "importing"}
        path = self._log_path(self._attempt_path(record, stage))
        try:
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 64 * 1024))
                lines = stream.read(64 * 1024).splitlines()
        except OSError:
            return None
        for line in reversed(lines):
            try:
                value = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if (isinstance(value, dict) and value.get("phase") == RUNNER_PHASES[stage]
                    and value.get("stage") in PROGRESS_STAGES):
                progress = {"stage": value["stage"]}
                if type(value.get("steps")) is int:
                    progress["steps"] = value["steps"]
                return progress
        return None

    def _public(self, record, *, summary=False):
        stages = record["stages"]
        running = next((name for name in STAGES if stages[name]["status"] == "running"), None)
        status = "running" if running else ("failed" if any(s["status"] == "failed" for s in stages.values())
                                           else "succeeded" if stages["train"]["status"] == "succeeded" else "ready")
        value = {key: record[key] for key in ("id", "createdAt", "updatedAt", "source", "assetDigest")}
        module = _policy_module(record)
        value.update(experimentId=record["id"], status=status, policyModule=module,
                     runToEvaluation=record.get("runToEvaluation", False))
        if summary:
            value["policyModule"] = {key: module[key] for key in
                                     ("id", "label", "source", "architectureSha256", "exportSupported")}
            value["stages"] = {name: {"status": state["status"]} for name, state in stages.items()}
        else:
            value["policyModule"] = {**module, "declaration": record.get("policySpec")}
            value["stages"] = {name: {key: state[key] for key in ("status", "error", "report", "progress")}
                               for name, state in stages.items()}
            if running is not None:
                value["stages"][running]["progress"] = self._progress(record, running)
            value["canVerify"] = running is None and stages["import"]["status"] == "succeeded" and stages["verify"]["status"] != "succeeded"
            value["canTrain"] = running is None and stages["verify"]["status"] == "succeeded" and stages["train"]["status"] != "succeeded"
            value["canDrive"] = stages["train"]["status"] == "succeeded"
        return value

    def _experiments(self, experiment_id=None):
        if experiment_id is not None:
            _id(experiment_id)
        recent = []
        experiment = None
        active = None
        if self.root.exists():
            with self._locked():
                active = self._reconcile()
                records = [item for item in self.root.iterdir()
                           if ID.fullmatch(item.name) and item.is_dir() and not item.is_symlink()]
                for path in sorted(records, key=lambda item: item.stat().st_mtime_ns, reverse=True)[:MAX_RECENT]:
                    record = self._record(path.name)
                    if record:
                        recent.append(self._public(record, summary=True))
                if experiment_id is not None:
                    record = self._record(experiment_id)
                    if record:
                        experiment = self._public(record)
        if experiment_id is not None and experiment is None:
            raise _error("legwheel_not_found", 404, "找不到此原版实验。")
        return {"schemaVersion": 1, "experiments": recent,
                "activeExperimentId": active["experimentId"] if active else None}, experiment

    def recent(self):
        summary, _ = self._experiments()
        return summary

    def get(self, experiment_id=None):
        summary, experiment = self._experiments(experiment_id)
        template, template_error = None, None
        try:
            template = self.assets.describe()
        except (OSError, ValueError):
            template_error = "当前服务未找到完整的原版模型和资产。"
        if template is not None:
            template = {**template, "network": None}
            try:
                smoke = Path(__file__).with_name("training_smoke.py")
                if not smoke.is_file():
                    smoke = Path(__file__).resolve().parents[2] / "tasks" / "training_smoke.py"
                network = self.assets.describe_network(smoke)
                if not isinstance(network, dict):
                    raise ValueError("Missing verified network metadata")
                template["network"] = network
            except (OSError, ValueError):
                template["networkError"] = "当前服务未能验证原版网络架构。"
        warnings = []
        policies = _policy_catalog(self.policy_root, warnings)
        return {**summary, "template": template, "templateError": template_error, "experiment": experiment,
                "policyModules": policies, "policyModuleWarnings": warnings, "defaultPolicyModuleId": DEFAULT_POLICY_ID}

    def _save_policy(self, request):
        if set(request) != {"action", "declaration"}:
            raise ValueError("保存策略只接受完整的声明。")
        spec = parse_policy(request.get("declaration"))
        self.root.mkdir(parents=True, exist_ok=True)
        with self._locked():
            warnings = []
            rows = _policy_catalog(self.policy_root, warnings)
            if any(item["id"] == spec.id for item in rows):
                raise _error("legwheel_policy_conflict", 409, "此策略 ID 已存在，请使用新 ID。")
            path = _user_policy_path(self.policy_root, spec.id)
            self.policy_root.mkdir(exist_ok=True)
            row = _registered_policy_summary(spec, "user")
            try:
                _write(path, row["declaration"], new=True)
            except FileExistsError:
                raise _error("legwheel_policy_conflict", 409, "此策略 ID 已存在，请使用新 ID。") from None
            return {"schemaVersion": 1, "policyModule": row, "policyModules": [*rows, row], "policyModuleWarnings": warnings,
                    "defaultPolicyModuleId": DEFAULT_POLICY_ID}

    def _import_input(self, request):
        if set(request) - {"action", "source", "requestId", "files", "policyModuleId", "policyModuleFingerprint",
                           "runToEvaluation"}:
            raise ValueError("无效的导入字段。")
        experiment_id = _id(request.get("requestId"))
        source = request.get("source")
        files = request.get("files")
        module_id = request.get("policyModuleId", DEFAULT_POLICY_ID)
        fingerprint = request.get("policyModuleFingerprint")
        run_to_evaluation = request.get("runToEvaluation", False)
        if (not isinstance(module_id, str) or not 0 < len(module_id) <= 64
                or (fingerprint is not None and not _sha(fingerprint))):
            raise ValueError("无效的策略标识或版本。")
        if type(run_to_evaluation) is not bool:
            raise ValueError("runToEvaluation 必须是布尔值。")
        if source == "builtin" and "files" not in request:
            return experiment_id, source, None, module_id, fingerprint, run_to_evaluation
        if source != "local" or not isinstance(files, list) or not 0 < len(files) <= 256:
            raise ValueError("本机目录必须提交原版资产的文件清单。")
        for row in files:
            if (not isinstance(row, dict) or set(row) != {"path", "bytes", "sha256"}
                    or not isinstance(row["path"], str) or not 0 < len(row["path"]) <= 512
                    or type(row["bytes"]) is not int or not 0 < row["bytes"] <= 32 * 1024 * 1024
                    or not _sha(row["sha256"])):
                raise ValueError("无效的本机资产清单。")
        return experiment_id, source, sorted(files, key=lambda item: item["path"]), module_id, fingerprint, run_to_evaluation

    def _begin_stage(self, record, stage):
        token = uuid4().hex
        record["stages"][stage].update(_blank_stage(), status="running", attempt=token)
        attempt = self._attempt_path(record, stage)
        attempt.mkdir(parents=True)
        _write(self.root / "active.json", {"experimentId": record["id"], "stage": stage, "attempt": token})
        self._save(record)
        return attempt

    def submit(self, request):
        stage = request.get("action")
        if stage == "savePolicy":
            return self._save_policy(request)
        if stage not in STAGES:
            raise ValueError("无效的实验操作。")
        files = None
        if stage == "import":
            experiment_id, source, files, module_id, fingerprint, run_to_evaluation = self._import_input(request)
        else:
            if set(request) != {"action", "experimentId"}:
                raise ValueError("此操作只接受实验标识。")
            experiment_id = _id(request.get("experimentId"))
        self.root.mkdir(parents=True, exist_ok=True)
        with self._locked():
            active = self._reconcile()
            record = self._record(experiment_id)
            if stage == "import":
                if record is None:
                    module, spec = _resolve_policy(module_id, fingerprint, self.policy_root)
                    record = {"schemaVersion": 1, "id": experiment_id, "createdAt": _time(),
                              "source": source, "inputDigest": _input_digest(source, files, module), "assetDigest": None,
                              "policyModule": module, "policySpec": spec, "runToEvaluation": run_to_evaluation,
                              "stages": {name: _blank_stage() for name in STAGES}}
                else:
                    module = _policy_module(record)
                    if (record["inputDigest"] != _input_digest(source, files, record.get("policyModule"))
                            or module["id"] != module_id
                            or record.get("runToEvaluation", False) != run_to_evaluation
                            or (fingerprint is not None and fingerprint != module["architectureSha256"])):
                        raise _error("legwheel_conflict", 409, "同一导入请求的资产、策略模块或运行方式发生变化。")
            elif record is None:
                raise _error("legwheel_not_found", 404, "找不到此原版实验。")
            state = record["stages"][stage]
            if state["status"] == "succeeded" or (state["status"] == "running" and active is not None
                    and active["experimentId"] == experiment_id and active["stage"] == stage):
                return {"schemaVersion": 1, "experiment": self._public(record)}
            if stage != "import" and record["stages"][STAGES[STAGES.index(stage) - 1]]["status"] != "succeeded":
                raise _error("legwheel_stage_required", 409, "请先完成前一阶段。")
            lease = _lease(self.root / "active.lock", block=False)
            if lease is None:
                raise _error("legwheel_busy", 409, "已有原版实验运行中，请完成后重试。")
            try:
                attempt = self._begin_stage(record, stage)
                worker = threading.Thread(target=self._execute, args=(record, stage, attempt, files, lease),
                                          name=f"legwheel-{stage}", daemon=True)
                worker.start()
            except BaseException:
                lease.close()
                raise
            return {"schemaVersion": 1, "experiment": self._public(record)}

    def _run_phase(self, stage, attempt, manifest, lease, *, policy_module=None):
        runner = Path(__file__).with_name("legwheel_original_runner.py")
        env = {**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "",
               "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "PYTHONUTF8": "1"}
        args = [str(self.python), "-u", str(runner), "--phase", RUNNER_PHASES[stage],
                "--original-root", str(self.original_root), "--output", str(attempt),
                "--asset-manifest", str(manifest)]
        if policy_module is not None:
            args.extend(("--policy-module", str(policy_module)))
        kwargs = {"start_new_session": True, "pass_fds": (lease.fileno(),)} if os.name != "nt" else {}
        with self._log_path(attempt).open("wb") as log:
            process = subprocess.Popen(args, cwd=runner.parent, env=env, stdout=log, stderr=subprocess.STDOUT, **kwargs)
            try:
                code = process.wait(timeout=LIMITS[stage])
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5.)
                raise ValueError("该阶段已达到 CPU 时间上限，可以重试。") from None
        if code:
            raise ValueError(f"该阶段执行失败，执行器退出码 {code}。")
        report = _read(attempt / "report.json")
        if stage == "train" and isinstance(report, dict):
            files = [("evaluation.npz", report["evaluation"]["trajectorySha256"])]
            if policy_module is None:
                files.append(("smoke_params.cpp.txt", report["training"]["exportSha256"]))
            else:
                checkpoint_spec = attempt / "checkpoints/000000000016/policy-module.json"
                if _read(checkpoint_spec) != _read(policy_module):
                    raise ValueError("已保存 checkpoint 的策略声明与实验不一致。")
            for name, expected in files:
                path = attempt / name
                if path.is_symlink():
                    raise ValueError("训练产物不能使用链接。")
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError("本实验的训练或评估产物校验失败。")
        return report

    def _perform(self, record, stage, attempt, files, lease):
        result, error = None, None
        try:
            if stage == "import":
                result = self.assets.materialize(attempt, files)
                if result.get("schemaVersion") != 1 or not _sha(result.get("assetDigest")):
                    raise ValueError("导入未生成可验证的原版资产清单。")
                _write(attempt / "asset-manifest.json", result)
                if record.get("policySpec") is not None:
                    _write(attempt / "policy-module.json", record["policySpec"])
            else:
                imported_path = self._attempt_path(record, "import")
                manifest = imported_path / "asset-manifest.json"
                imported = _read(manifest)
                if not isinstance(imported, dict) or imported != record["stages"]["import"]["report"]:
                    raise ValueError("导入的原版资产身份发生变化，请重新导入。")
                options = {}
                spec = record.get("policySpec")
                module = _policy_module(record)
                if stage == "train" and spec is not None:
                    policy_path = imported_path / "policy-module.json"
                    if (_read(policy_path) != spec
                            or parse_policy(spec, expected_id=module["id"]).fingerprint != module["architectureSha256"]):
                        raise ValueError("冻结的策略模块发生变化，请重新导入。")
                    options["policy_module"] = policy_path
                result = _public_report(self.run_phase(stage, attempt, manifest, lease, **options), stage, imported,
                                        module)
        except ValueError as exc:
            error = str(exc) if not isinstance(exc, json.JSONDecodeError) else "阶段报告无法读取。"
        except Exception:
            error = "该阶段所需文件或完成证据不可读取。"
        if result is None and error is None:
            error = "阶段执行未完成，可以重试。"
        return result, error

    def _execute(self, record, stage, attempt, files, lease):
        with lease:
            while True:
                result, error = self._perform(record, stage, attempt, files, lease)
                with self._locked():
                    current = self._record(record["id"])
                    expected = record["stages"][stage]["attempt"]
                    if current is None or current["stages"][stage].get("attempt") != expected:
                        return
                    current["stages"][stage].update(status="failed" if error else "succeeded", error=error,
                                                   report=None if error else result, progress=None)
                    if stage == "import" and not error:
                        current["assetDigest"] = result["assetDigest"]
                    self._save(current)
                    if error or not current.get("runToEvaluation") or stage == STAGES[-1]:
                        (self.root / "active.json").unlink(missing_ok=True)
                        return
                    stage = STAGES[STAGES.index(stage) + 1]
                    try:
                        attempt = self._begin_stage(current, stage)
                    except OSError:
                        current["stages"][stage].update(status="failed", error="下一阶段无法启动，可以重试。")
                        self._save(current)
                        (self.root / "active.json").unlink(missing_ok=True)
                        return
                    record = current
                    files = None

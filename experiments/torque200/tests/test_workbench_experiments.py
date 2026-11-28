"""Historical web DTOs must retain numbers and never grant live model rights."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from experiments.torque200.workbench_experiments import ExperimentReader, MAX_JSON_BYTES, packaged_files
from experiments.torque200.workbench_api import WorkbenchError


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "docs/archives/balance-20261117"
MATURE = "mature-balance-finetune-20261116"
WHEEL = "wheel-hold-ablation-20261116"


class ExperimentReaderTests(unittest.TestCase):
    def setUp(self):
        self.reader = ExperimentReader()

    def assert_error(self, code, status, call):
        with self.assertRaises(WorkbenchError) as caught:
            call()
        self.assertEqual((caught.exception.code, caught.exception.status), (code, status))
        self.assertNotIn(str(ROOT), caught.exception.message)

    def copy_package(self, destination):
        for item in packaged_files():
            source = ARCHIVE / item["relativePath"]
            target = destination / item["relativePath"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        return ExperimentReader(destination)

    def test_both_reports_exactly_match_archived_reports_and_inputs_unchanged(self):
        before = {item["relativePath"]: hashlib.sha256((ARCHIVE / item["relativePath"]).read_bytes()).hexdigest()
                  for item in packaged_files()}
        listing = self.reader.list()
        self.assertEqual([item["id"] for item in listing["items"]], [MATURE, WHEEL])
        self.assertEqual(listing["pagination"]["total"], 2)
        for item in listing["items"]:
            with self.subTest(study=item["id"]):
                detail = self.reader.detail(item["id"], item["revision"])
                expected = json.loads((ARCHIVE / "experiment-toolkit-20261117" / (item["id"] + "-report.json")).read_text(encoding="utf-8"))
                self.assertEqual(detail["report"], expected)
                self.assertEqual(detail["revision"], item["revision"])
                self.assertEqual(item["origin"], "historical")
                self.assertEqual(item["stepsPerRun"], 2097152)
                self.assertEqual(item["seedCount"], 3)
                self.assertEqual(len(detail["snapshots"]), 54)
        self.assertEqual(before, {item["relativePath"]: hashlib.sha256((ARCHIVE / item["relativePath"]).read_bytes()).hexdigest()
                                  for item in packaged_files()})

    def test_explicit_projection_does_not_leak_original_or_local_paths(self):
        for identity in (MATURE, WHEEL):
            detail = self.reader.detail(identity)
            encoded = json.dumps(detail, ensure_ascii=False)
            for forbidden in (str(ROOT), "/home/", "C:\\Users\\", "$HOME/", "${REPO}", "summary_path", "checkpoint_path"):
                self.assertNotIn(forbidden, encoded)
            for asset_id in ("paired-report", "selected-evidence"):
                data, content_type = self.reader.asset(identity, asset_id, detail["revision"])
                self.assertEqual(content_type, "application/json; charset=utf-8")
                payload = json.loads(data)
                self.assertNotIn(str(ROOT), data.decode())
                self.assertNotIn("$HOME/", data.decode())
                if asset_id == "paired-report":
                    self.assertEqual(payload, detail["report"])

    def test_recorded_parameter_capabilities_never_enable_current_actions(self):
        for identity, kind, selected_id in (
            (MATURE, "descriptor_only", "high_lr-seed-1@1048576"),
            (WHEEL, "recorded_full_parameters", "weak_wheel-seed-0@786432"),
        ):
            detail = self.reader.detail(identity)
            evidence = detail["recordedParameterEvidence"]
            self.assertEqual((evidence["snapshotId"], evidence["kind"]), (selected_id, kind))
            self.assertEqual(evidence["currentVerification"], "unverified")
            self.assertFalse(evidence["canResume"])
            self.assertFalse(evidence["canPreview"])
            self.assertFalse(detail["study"]["capabilities"]["resume"])
            point = next(row for row in detail["snapshots"] if row["id"] == selected_id)
            self.assertEqual(point["parameterEvidence"]["kind"], kind)

    def test_recommendation_respects_complete_primary_horizon_and_not_step_zero(self):
        detail = self.reader.detail(WHEEL)
        self.assertEqual(detail["selection"]["selectedId"], "weak_wheel-seed-0@786432")
        recommended = [row for row in detail["snapshots"] if row["recommended"]]
        self.assertEqual(len(recommended), 1)
        self.assertEqual(recommended[0]["partition"], "primary")
        self.assertTrue(recommended[0]["completeHorizons"]["first_30s"])
        self.assertGreater(recommended[0]["step"], 0)
        incomplete = [row for row in detail["snapshots"] if not row["completeHorizons"]["first_30s"]]
        self.assertTrue(incomplete)
        self.assertFalse(any(row["recommended"] for row in incomplete))

    def test_minimum_package_is_sufficient_and_matches_archive_hashes(self):
        manifest = json.loads((ARCHIVE / "manifest.json").read_text(encoding="utf-8"))
        archive_hashes = {item["archived"]: item["archive_sha256"] for item in manifest["entries"]}
        package = packaged_files()
        self.assertEqual(len(package), 14)
        for item in package:
            self.assertEqual(item["sha256"], archive_hashes[item["relativePath"]])
        with tempfile.TemporaryDirectory() as temporary:
            reader = self.copy_package(Path(temporary))
            for identity in (MATURE, WHEEL):
                self.assertEqual(reader.detail(identity)["report"], self.reader.detail(identity)["report"])
                for asset in reader.detail(identity)["assets"]:
                    data, kind = reader.asset(identity, asset["id"])
                    if asset["kind"] == "image":
                        self.assertEqual(kind, "image/png")
                        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_missing_optional_evidence_keeps_report_and_marks_unknown(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reader = self.copy_package(root)
            before = reader.detail(WHEEL)
            (root / WHEEL / "selected-snapshot/verification.json").unlink()
            after = reader.detail(WHEEL)
            self.assertEqual(after["report"], before["report"])
            self.assertEqual(after["recordedParameterEvidence"]["kind"], "unknown")
            self.assertIsNone(after["recordedParameterEvidence"]["snapshotId"])
            self.assertTrue(after["warnings"])
            self.assertNotEqual(before["revision"], after["revision"])
            self.assert_error("revision_conflict", 409, lambda: reader.detail(WHEEL, before["revision"]))

    def test_revision_and_pagination_inputs(self):
        listing = self.reader.list(limit=1)
        self.assertEqual(len(listing["items"]), 1)
        self.assertEqual(listing["pagination"]["nextOffset"], 1)
        second = self.reader.list(offset=1, limit=1, revision=listing["revision"])
        self.assertEqual(second["items"][0]["id"], WHEEL)
        self.assertIsNone(second["pagination"]["nextOffset"])
        self.assert_error("revision_conflict", 409, lambda: self.reader.detail(WHEEL, "stale"))
        self.assert_error("revision_conflict", 409, lambda: self.reader.list(revision="stale"))
        self.assert_error("revision_conflict", 409, lambda: self.reader.asset(WHEEL, "comparison", "stale"))
        for offset, limit in ((True, 1), (-1, 1), (0, 0), (0, 101), (0, False)):
            self.assert_error("invalid_query", 400, lambda: self.reader.list(offset, limit))

    def test_ids_cannot_be_paths_and_no_script_assets(self):
        for identity in ("../" + WHEEL, "/tmp/history", "unknown"):
            self.assert_error("not_found", 404, lambda: self.reader.detail(identity))
        for asset in ("../comparison/summary.json", "train-wsl.sh", "descriptor.json", "C:\\Users\\input.json"):
            self.assert_error("not_found", 404, lambda: self.reader.asset(WHEEL, asset))

    def test_corruption_missing_required_source_and_size_are_explicit_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reader = self.copy_package(root)
            summary = root / WHEEL / "comparison/summary.json"
            original = summary.read_bytes()
            summary.write_bytes(original + b" ")
            self.assert_error("source_invalid", 503, lambda: reader.detail(WHEEL))
            summary.unlink()
            self.assert_error("history_unavailable", 503, lambda: reader.detail(WHEEL))
            with summary.open("wb") as stream:
                stream.truncate(MAX_JSON_BYTES + 1)
            self.assert_error("resource_too_large", 413, lambda: reader.detail(WHEEL))

    def test_rejects_unregistered_implicit_descriptor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reader = self.copy_package(root)
            (root / WHEEL / "selected-snapshot/descriptor.json").write_text("{}", encoding="utf-8")
            self.assert_error("source_invalid", 503, lambda: reader.detail(WHEEL))

    def test_rejects_symlink_input_and_ancestor_when_supported(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reader = self.copy_package(root)
            source = root / WHEEL / "comparison/summary.json"
            backup = root / "original.json"
            source.replace(backup)
            try:
                source.symlink_to(backup)
            except OSError:
                self.skipTest("Symlink creation is unavailable to this Windows process")
            self.assert_error("source_invalid", 503, lambda: reader.detail(WHEEL))

    def test_flat_deployment_import_does_not_load_training_libraries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.copy_package(root / "workbench-experiment-data")
            for filename in ("workbench_experiments.py", "workbench-experiment-catalog.json", "workbench_storage.py", "control_modes.py"):
                shutil.copyfile(ROOT / "experiments/torque200" / filename, root / filename)
            for source, target in ((ROOT / "experiments/experiment_tools", root / "experiment_tools"),
                                   (ROOT / "experiments/torque200/workbench_api", root / "workbench_api")):
                shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c",
                                     "import sys; import workbench_experiments as w; "
                                     "assert 'jax' not in sys.modules and 'mujoco' not in sys.modules; "
                                     "assert len(w.ExperimentReader().list()['items']) == 2"],
                                    cwd=root, env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_unknown_measurement_is_preserved_instead_of_zero_filled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reader = self.copy_package(root)
            summary = root / WHEEL / "comparison/summary.json"
            raw = json.loads(summary.read_text(encoding="utf-8"))
            row = next(row for row in raw["case_rows"] if row["policy_id"] != "initial" and row["initial_state_id"] == "nominal")
            condition, seed = row["condition"], row["seed"]
            row["first_120s_rms_xy_displacement_m"] = None
            summary.write_text(json.dumps(raw), encoding="utf-8")
            spec = next(item for item in reader.catalog["studies"] if item["id"] == WHEEL)
            next(item for item in spec["files"] if item["role"] == "summary")["sha256"] = hashlib.sha256(summary.read_bytes()).hexdigest()
            detail = reader.detail(WHEEL)
            seed_row = next(row for row in detail["report"]["condition_summaries"][condition]["primary"]["seed_results"] if row["seed"] == seed)
            self.assertIsNone(seed_row["values"]["first_120s_rms_xy_displacement_m"])


if __name__ == "__main__":
    unittest.main()

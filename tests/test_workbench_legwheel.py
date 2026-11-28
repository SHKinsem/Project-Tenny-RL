"""Exercise the persistent LegWheel stage gate without any training."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from experiments.torque200 import workbench_web
from experiments.torque200.policy_modules import DEFAULT_POLICY_ID, list_policies, parse_policy
from experiments.torque200.workbench_api import WorkbenchError
from experiments.torque200.workbench_legwheel import LegwheelService, _input_digest, _write


ID = "e" * 32
OTHER_ID = "f" * 32
ASSET = "a" * 64
XML = "b" * 64
CHECKPOINT = "c" * 64
FILE_SHA = "d" * 64
TEMPLATE = {"schemaVersion": 1, "templateId": "original-legwheel-v1", "assetDigest": ASSET,
            "entrypoint": "world.xml", "files": [{"path": "world.xml", "bytes": 3, "sha256": XML}]}


def stage_report(stage):
    report = {"schemaVersion": 1, "phase": "author" if stage == "verify" else "train", "status": "succeeded",
              "assetDigest": ASSET, "plantXmlSha256": XML, "elapsedSeconds": .1}
    if stage == "verify":
        report["kinematic"] = [{"ok": True} for _ in range(6)]
        report["closedLoop"] = {"stepsCompared": 600, "controlDtSeconds": .01, "simulatedSeconds": 6.,
                                "failures": 0, "resets": 0, "maxErrors": {"gyro": 1e-6},
                                "authorCheckpoint": "ckpts/author/checkpoint", "authorPolicySha256": FILE_SHA,
                                "authorHeaderSha256": FILE_SHA, "probeSourceSha256": FILE_SHA,
                                "commandSegments": []}
    else:
        checkpoint = "checkpoints/000000000016"
        report["training"] = {"device": "cpu", "steps": 16, "stepsRequested": 16, "trainEnvironments": 2,
                              "evalEnvironments": 2, "restoredFrom": None, "elapsedSeconds": .1,
                              "checkpoint": checkpoint, "checkpointSha256": CHECKPOINT, "exportSha256": FILE_SHA,
                              "restoreMaxAbsError": 0., "exportMaxAbsError": 0.}
        report["evaluation"] = {"policySource": "reloaded_checkpoint", "checkpoint": checkpoint,
                                "checkpointSha256": CHECKPOINT, "requestedControlSteps": 600, "controlSteps": 9,
                                "controlDtSeconds": .01, "simulatedSeconds": .09, "terminated": True,
                                "terminationReason": "environment_done", "finite": True, "trajectorySha256": FILE_SHA,
                                "actionSha256": FILE_SHA, "totalReward": .5, "maxXyDriftMm": .3, "pitchRmsDegrees": .9,
                                "seriesColumns": ["timeSeconds", "xyDriftMm", "pitchDegrees", "reward"],
                                "series": [[0., 0., 0., 0.], [.09, .3, .9, .5]]}
    return report


def custom_policy():
    return {"schemaVersion": 1, "id": "editor-test", "label": "网页自定义策略", "inputSize": 26,
            "layers": [{"size": 16, "activation": "silu"}, {"size": 16, "activation": "silu"},
                       {"size": 8, "activation": "linear"}],
            "skips": [{"from": 1, "to": 2}]}


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.assets = Mock()
        self.assets.describe.return_value = self.assets.materialize.return_value = TEMPLATE
        self.runner = Mock(side_effect=lambda stage, *_args: stage_report(stage))
        self.service = self.manager()

    def manager(self):
        return LegwheelService(self.root, self.root, assets=self.assets, run_phase=self.runner)

    def wait(self, stage, expected, manager=None):
        manager = manager or self.service
        deadline = time.monotonic() + 3.
        while time.monotonic() < deadline:
            record = manager.get(ID)["experiment"]
            if record["stages"][stage]["status"] == expected:
                return record
            time.sleep(.01)
        self.fail(f"{stage} did not reach {expected}: {record['stages'][stage]}")

    def imported(self):
        request = {"action": "import", "source": "builtin", "requestId": ID}
        self.service.submit(request)
        self.wait("import", "succeeded")
        return request

    def test_require_previous_stage_and_skip_already_completed_actions(self):
        request = self.imported()
        with self.assertRaises(WorkbenchError) as error:
            self.service.submit({"action": "train", "experimentId": ID})
        self.assertEqual(error.exception.status, 409)
        self.service.submit(request)
        self.assets.materialize.assert_called_once()
        for stage in ("verify", "train"):
            check = {"action": stage, "experimentId": ID}
            self.service.submit(check)
            self.wait(stage, "succeeded")
            self.service.submit(check)
        record = self.manager().get(ID)["experiment"]
        self.assertEqual(record["assetDigest"], ASSET)
        self.assertEqual(record["stages"]["train"]["report"]["evaluation"]["checkpointSha256"], CHECKPOINT)
        self.assertEqual(self.runner.call_count, 2)
        self.assertEqual(self.manager().get()["experiments"][0]["id"], ID)

    def test_network_evidence_is_optional_and_stays_out_of_old_experiment_manifests(self):
        self.imported()
        network = {"schemaVersion": 1, "actor": {"source": "author-export"}}
        self.assets.describe_network.return_value = network
        response = self.service.get(ID)
        self.assertEqual(response["template"]["network"], network)
        self.assertNotIn("network", TEMPLATE)
        self.assets.describe_network.side_effect = ValueError("unknown network")
        fallback = self.service.get(ID)
        self.assertIsNone(fallback["template"]["network"])
        self.assertTrue(fallback["template"]["networkError"])
        self.assertIsNone(fallback["templateError"])
        self.assertEqual(fallback["experiment"], response["experiment"])

    def test_drive_only_resolves_checkpoint_inside_the_completed_experiment(self):
        self.imported()
        with self.assertRaises(WorkbenchError) as pending:
            self.service._drive_source(ID)
        self.assertEqual(pending.exception.status, 409)
        for stage in ("verify", "train"):
            self.service.submit({"action": stage, "experimentId": ID})
            self.wait(stage, "succeeded")
        record = self.service._record(ID)
        attempt = self.service._attempt_path(record, "train")
        checkpoint = attempt / "checkpoints/000000000016"
        checkpoint.mkdir(parents=True)
        resolved = self.service._drive_source(ID)
        self.assertEqual(resolved.checkpoint, checkpoint)
        self.assertEqual(resolved.checkpoint_sha256, CHECKPOINT)
        self.assertIsNone(resolved.policy_module)
        with self.assertRaises(WorkbenchError) as unknown:
            self.service._drive_source(OTHER_ID)
        self.assertEqual(unknown.exception.status, 404)
        report = record["stages"]["train"]["report"]
        report["training"]["checkpoint"] = report["evaluation"]["checkpoint"] = "../../bypass"
        self.service._save(record)
        with self.assertRaises(WorkbenchError) as wrong:
            self.service._drive_source(ID)
        self.assertEqual(wrong.exception.status, 409)

    def test_recent_reads_only_summaries_and_live_lease_state(self):
        def recent():
            self.assets.describe.reset_mock()
            self.assets.describe_network.reset_mock()
            with patch("experiments.torque200.workbench_legwheel._policy_catalog",
                       side_effect=AssertionError("Recent must not load the policy catalog")):
                result = self.manager().recent()
            self.assets.describe.assert_not_called()
            self.assets.describe_network.assert_not_called()
            self.assertEqual(set(result), {"schemaVersion", "experiments", "activeExperimentId"})
            return result

        self.assertEqual(recent(), {"schemaVersion": 1, "experiments": [], "activeExperimentId": None})
        self.imported()
        self.assertEqual(recent()["experiments"], self.service.get()["experiments"])
        self.assertEqual(recent()["experiments"][0]["status"], "ready")
        entered, unblock = threading.Event(), threading.Event()

        def fail(stage, *_args):
            entered.set()
            unblock.wait(5.)
            return {**stage_report(stage), "assetDigest": FILE_SHA}

        self.runner.side_effect = fail
        self.service.submit({"action": "verify", "experimentId": ID})
        try:
            self.assertTrue(entered.wait(2.))
            running = recent()
            self.assertEqual(running["activeExperimentId"], ID)
            self.assertEqual(running["experiments"][0]["stages"]["verify"], {"status": "running"})
        finally:
            unblock.set()
        self.wait("verify", "failed")
        failed = recent()
        self.assertEqual(failed["experiments"][0]["status"], "failed")
        self.assertIsNone(failed["activeExperimentId"])

    def test_cross_manager_busy_and_same_job_is_idempotent(self):
        self.imported()
        entered, unblock = threading.Event(), threading.Event()

        def run(stage, *_args):
            entered.set()
            unblock.wait(3.)
            return stage_report(stage)

        self.runner.side_effect = run
        verify = {"action": "verify", "experimentId": ID}
        self.service.submit(verify)
        try:
            self.assertTrue(entered.wait(2.))
            other = self.manager()
            busy = other.submit(verify)["experiment"]
            self.assertEqual(busy["stages"]["verify"]["status"], "running")
            self.assertEqual(other.get()["activeExperimentId"], ID)
            with self.assertRaises(WorkbenchError) as error:
                other.submit({"action": "import", "source": "builtin", "requestId": OTHER_ID})
            self.assertEqual(error.exception.code, "legwheel_busy")
        finally:
            unblock.set()
        self.wait("verify", "succeeded")
        self.runner.assert_called_once()

    def test_wrong_checkpoints_and_orphaned_runs_are_retryable(self):
        self.imported()
        self.service.submit({"action": "verify", "experimentId": ID})
        self.wait("verify", "succeeded")
        wrong = stage_report("train")
        wrong["evaluation"]["checkpointSha256"] = FILE_SHA
        self.runner.side_effect = None
        self.runner.return_value = wrong
        self.service.submit({"action": "train", "experimentId": ID})
        failed = self.wait("train", "failed")
        self.assertTrue(failed["canTrain"])
        self.assertIsNone(failed["stages"]["train"]["report"])

        stage = self.service._record(ID)
        token = "1" * 32
        stage["stages"]["train"].update(status="running", attempt=token, error=None)
        orphan = self.service._attempt_path(stage, "train")
        orphan.mkdir()
        _write(orphan / "report.json", stage_report("train"))
        self.service._save(stage)
        _write(self.service.root / "active.json", {"experimentId": ID, "stage": "train", "attempt": token})
        recovered = self.manager()
        current = self.wait("train", "failed", manager=recovered)
        self.assertIn("中断", current["stages"]["train"]["error"])
        self.runner.return_value = stage_report("train")
        recovered.submit({"action": "train", "experimentId": ID})
        self.wait("train", "succeeded", manager=recovered)
        self.assertEqual(self.runner.call_count, 3)

    def test_local_manifest_is_bound_to_the_request_id(self):
        request = {"action": "import", "source": "local", "requestId": ID, "files": TEMPLATE["files"]}
        self.service.submit(request)
        self.wait("import", "succeeded")
        self.assertEqual(self.assets.materialize.call_args.args[1], TEMPLATE["files"])
        changed = {**request, "files": [{**TEMPLATE["files"][0], "bytes": 5}]}
        with self.assertRaises(WorkbenchError) as error:
            self.manager().submit(changed)
        self.assertEqual(error.exception.code, "legwheel_conflict")
        with self.assertRaises(WorkbenchError) as error:
            self.manager().get(OTHER_ID)
        self.assertEqual(error.exception.status, 404)

    def test_registered_policy_is_frozen_and_only_used_for_training(self):
        module = next(item for item in list_policies() if item["source"] == "registered")
        self._frozen_policy_lifecycle(module)

    def test_saved_policy_is_immutable_and_used_by_a_fresh_manager(self):
        policy = custom_policy()
        saved = self.service.submit({"action": "savePolicy", "declaration": policy})
        module = saved["policyModule"]
        self.assertEqual(module["source"], "user")
        self.assertEqual(module["declaration"], policy)
        self.assertEqual(module["architectureSha256"], parse_policy(policy).fingerprint)
        updated = self.manager()
        self.assertIn(module, updated.get()["policyModules"])
        with self.assertRaises(WorkbenchError) as error:
            updated.submit({"action": "savePolicy", "declaration": {**policy, "label": "重名尝试"}})
        self.assertEqual(error.exception.status, 409)
        path = updated.policy_root / (policy["id"] + ".json")
        self.assertEqual(json.loads(path.read_bytes()), policy)
        self.service = updated
        self._frozen_policy_lifecycle(module)

    def test_saving_rejects_invalid_declarations_and_reserved_module_ids(self):
        policy = custom_policy()
        registered = next(item for item in list_policies() if item["source"] == "registered")
        for changes in ({"id": "../module"}, {"inputSize": 24}, {"id": DEFAULT_POLICY_ID},
                        {"skips": [{"from": 0, "to": 2}]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.service.submit({"action": "savePolicy", "declaration": {**policy, **changes}})
        with self.assertRaises(WorkbenchError) as error:
            self.service.submit({"action": "savePolicy", "declaration": {**policy, "id": registered["id"]}})
        self.assertEqual(error.exception.status, 409)
        self.assertFalse(self.service.policy_root.exists())

    def test_catalog_collision_and_corruption_keep_frozen_experiments_readable(self):
        active = next(item for item in list_policies() if item["source"] == "registered")
        request = {"action": "import", "source": "builtin", "requestId": ID,
                   "policyModuleId": active["id"], "policyModuleFingerprint": active["fingerprint"]}
        self.service.submit(request)
        self.wait("import", "succeeded")
        self.service.submit({"action": "savePolicy", "declaration": custom_policy()})
        module_path = self.service.policy_root / (active["id"] + ".json")
        original = self.service.get(ID)["experiment"]["policyModule"]["declaration"]
        _write(module_path, original)
        merged = self.manager().get(ID)
        self.assertEqual(sum(row["id"] == active["id"] for row in merged["policyModules"]), 1)
        self.assertEqual(merged["policyModuleWarnings"], [])

        shadow = {**custom_policy(), "id": active["id"]}
        _write(module_path, shadow)
        (self.service.policy_root / "broken.json").write_text("{", encoding="utf8")
        result = self.manager().get(ID)
        self.assertEqual({row["code"] for row in result["policyModuleWarnings"]},
                         {"installed_policy_shadowed", "user_policy_unavailable"})
        self.assertIn(custom_policy()["id"], [row["id"] for row in result["policyModules"]])
        self.assertEqual(result["experiment"]["policyModule"]["architectureSha256"], active["fingerprint"])
        self.assertEqual(self.manager().submit(request)["experiment"]["policyModule"]["source"], "registered")
        with patch("experiments.torque200.policy_modules.registry._registered_policy", side_effect=ValueError):
            still_readable = self.manager().get(ID)
        self.assertIn("installed_policy_unavailable", {row["code"] for row in still_readable["policyModuleWarnings"]})
        self.assertEqual(still_readable["experiment"]["policyModule"]["architectureSha256"], active["fingerprint"])

    def test_opted_in_chain_completes_without_browser_requests_and_is_idempotent(self):
        trained = threading.Event()

        def run(stage, *_args):
            if stage == "train":
                trained.set()
            return stage_report(stage)

        self.runner.side_effect = run
        request = {"action": "import", "source": "builtin", "requestId": ID, "runToEvaluation": True}
        response = self.service.submit(request)
        self.assertTrue(response["experiment"]["runToEvaluation"])
        self.assertTrue(trained.wait(3.))
        self.wait("train", "succeeded")
        finished = self.manager().submit(request)["experiment"]
        self.assertEqual(finished["stages"]["train"]["status"], "succeeded")
        self.assertEqual([call.args[0] for call in self.runner.call_args_list], ["verify", "train"])
        self.assets.materialize.assert_called_once()

    def test_auto_chain_stops_on_failure_and_explicit_retry_continues(self):
        bad = stage_report("verify")
        bad["assetDigest"] = FILE_SHA
        self.runner.side_effect = [bad, stage_report("verify"), stage_report("train")]
        self.service.submit({"action": "import", "source": "builtin", "requestId": ID, "runToEvaluation": True})
        failed = self.wait("verify", "failed")
        self.assertEqual(failed["stages"]["train"]["status"], "idle")
        self.service.submit({"action": "verify", "experimentId": ID})
        self.wait("train", "succeeded")
        self.assertEqual([call.args[0] for call in self.runner.call_args_list], ["verify", "verify", "train"])

    def _frozen_policy_lifecycle(self, module):
        request = {"action": "import", "source": "builtin", "requestId": ID,
                   "policyModuleId": module["id"], "policyModuleFingerprint": module["fingerprint"]}
        self.service.submit(request)
        record = self.wait("import", "succeeded")
        self.assertEqual(record["policyModule"]["architectureSha256"], module["fingerprint"])
        self.assertFalse(record["policyModule"]["exportSupported"])
        record_path = self.service.root / ID / "experiment.json"
        stored = json.loads(record_path.read_bytes())
        spec_path = self.service._attempt_path(stored, "import") / "policy-module.json"
        self.assertEqual(parse_policy(json.loads(spec_path.read_bytes())).fingerprint, module["fingerprint"])

        with patch("experiments.torque200.workbench_legwheel._resolve_policy",
                   side_effect=AssertionError("An existing request should use its frozen module")):
            self.assertEqual(self.service.submit(request)["experiment"]["policyModule"], record["policyModule"])
        with self.assertRaises(WorkbenchError) as error:
            self.service.submit({**request, "policyModuleFingerprint": "9" * 64})
        self.assertEqual(error.exception.code, "legwheel_conflict")
        summary = self.manager().get()["experiments"][0]["policyModule"]
        self.assertEqual(summary["id"], module["id"])
        self.assertNotIn("actor", summary)

        def run(stage, *_args, **kwargs):
            report = stage_report(stage)
            if stage == "verify":
                self.assertEqual(kwargs, {})
                return report
            self.assertEqual(kwargs, {"policy_module": spec_path})
            report["training"].update(
                exportSupported=False, exportSha256=None, exportMaxAbsError=None,
                policyModule={"id": module["id"], "architectureSha256": module["fingerprint"]},
                validation={"probeCount": 8, "logitsRestoreMaxAbsError": 0.,
                            "observationNormalizationMaxAbsError": 1e-7, "numpyLogitsMaxAbsError": 1e-7,
                            "numpyActionMaxAbsError": 1e-7, "skipLogitsMaxAbsDelta": .1, "skipGradientMaxAbsDelta": .1,
                            "trainedActorMaxAbsDelta": .01, "normalizerCount": 16},
            )
            report["evaluation"]["architectureSha256"] = "9" * 64 if bad_identity[0] else module["fingerprint"]
            return report

        bad_identity = [True]
        self.runner.side_effect = run
        self.service.submit({"action": "verify", "experimentId": ID})
        self.wait("verify", "succeeded")
        train = {"action": "train", "experimentId": ID}
        self.service.submit(train)
        failed = self.wait("train", "failed")
        self.assertIn("架构", failed["stages"]["train"]["error"])
        bad_identity[0] = False
        self.service.submit(train)
        report = self.wait("train", "succeeded")["stages"]["train"]["report"]
        self.assertFalse(report["training"]["exportSupported"])
        self.assertIsNone(report["training"]["exportSha256"])
        self.assertEqual(report["evaluation"]["architectureSha256"], module["fingerprint"])

    def test_previous_experiment_defaults_without_rewriting_its_record(self):
        request = self.imported()
        previous = self.service._record(ID)
        previous.pop("policyModule")
        previous.pop("policySpec")
        previous["inputDigest"] = _input_digest("builtin", None)
        self.service._save(previous)
        path = self.service.root / ID / "experiment.json"
        original = path.read_bytes()
        self.assertEqual(self.manager().get(ID)["experiment"]["policyModule"]["id"], DEFAULT_POLICY_ID)
        self.assertEqual(self.manager().submit(request)["experiment"]["policyModule"]["id"], DEFAULT_POLICY_ID)
        self.assertEqual(path.read_bytes(), original)
        self.assets.materialize.assert_called_once()

    def test_http_guards_and_persistent_lookup(self):
        root = self.root
        controller = SimpleNamespace(original_root=root)
        class Handler(BaseHTTPRequestHandler):
            def handle_legwheel(self):
                workbench_web.dispatch(self, artifacts=root, mode="original", controller=controller)
            do_GET = do_POST = handle_legwheel

            def log_message(self, *_args):
                pass

        with (patch.object(workbench_web, "_legwheel_service", return_value=self.service),
              ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server):
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}/api/workbench/v1/legwheel"
            def post(payload, origin=None):
                headers = {"Content-Type": "application/json"}
                if origin:
                    headers["Origin"] = origin
                return urlopen(Request(base, json.dumps(payload).encode(), headers), timeout=2.)

            try:
                request = {"action": "import", "source": "builtin", "requestId": ID}
                save = {"action": "savePolicy", "declaration": custom_policy()}
                with self.assertRaises(HTTPError) as error:
                    post(save, "http://other.test")
                self.assertEqual(error.exception.code, 403)
                with self.assertRaises(HTTPError) as error:
                    post({**save, "declaration": {**custom_policy(), "label": "x" * 65600}})
                self.assertEqual(error.exception.code, 400)
                with self.assertRaises(HTTPError) as error:
                    post({**request, "command": "arbitrary"})
                self.assertEqual(error.exception.code, 400)
                with post(save) as response:
                    self.assertEqual(response.status, 202)
                    self.assertEqual(json.load(response)["policyModule"]["source"], "user")
                with post(request) as response:
                    self.assertEqual(response.status, 202)
                    self.assertEqual(json.load(response)["experiment"]["id"], ID)
                self.wait("import", "succeeded")
                with urlopen(base + "?view=recent", timeout=2.) as response:
                    self.assertEqual(json.load(response), self.service.recent())
                for suffix in ("?view=unknown", "?view=recent&experimentId=" + ID, "?view=recent&view=recent"):
                    with self.subTest(suffix=suffix), self.assertRaises(HTTPError) as error:
                        urlopen(base + suffix, timeout=2.)
                    self.assertEqual(error.exception.code, 400)
                with urlopen(base + "?experimentId=" + ID, timeout=2.) as response:
                    self.assertEqual(json.load(response)["experiment"]["assetDigest"], ASSET)
                with self.assertRaises(HTTPError) as error:
                    urlopen(base + "?experimentId=../" + ID, timeout=2.)
                self.assertEqual(error.exception.code, 400)
            finally:
                server.shutdown()
                thread.join(timeout=1.)


if __name__ == "__main__":
    unittest.main()

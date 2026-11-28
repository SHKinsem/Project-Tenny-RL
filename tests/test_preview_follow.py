"""Training policy refresh is bounded and never tears down the current view."""
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/torque200"))
from hybrid_web import Preview
from training_control import TrainingController


class FollowTests(unittest.TestCase):
    def setUp(self):
        self.run = "/runs/run-a"
        self.controller = Mock()
        self.controller.preview_progress.return_value = dict(active=True, phase="training", run_dir=self.run, steps=100)
        self.controller.request_preview.return_value = dict(kind="live", run_dir=self.run, request_id="next")
        self.preview = Preview("torque200", self.controller)
        self.preview.actor = self.actor = Mock()
        self.preview.simulator = self.simulator = Mock()
        self.preview.state.update(suspended=False, clients=1, preview_kind="live", model_run_id="run-a",
                                  preview_training_steps=10)
        self.updated_actor = Mock()
        self.reader = self.enterContext(patch.object(self.preview, "_read_live_policy"))
        self.reader.return_value = self.updated_actor, dict(model_run_id="run-a", preview_training_steps=100)
        self.clock = self.enterContext(patch("hybrid_web.time.monotonic", return_value=100.))

    def test_new_policy_restarts_same_simulator_and_checks_infrequently(self):
        self.preview._tick_follow()
        self.controller.preview_progress.assert_not_called()
        self.preview.set_follow(True)
        self.preview._tick_follow()
        self.assertEqual(self.preview.state["follow_status"], "syncing")
        self.preview._tick_follow()
        self.assertIs(self.preview.actor, self.updated_actor)
        self.assertEqual(self.preview.state["preview_training_steps"], 100)
        self.assertIs(self.preview.simulator, self.simulator)
        self.simulator.reset.assert_called_once()
        self.updated_actor.clean_history.assert_called_once()
        self.preview._tick_follow()
        self.controller.preview_progress.assert_called_once()
        self.clock.return_value += self.preview.FOLLOW_INTERVAL
        self.preview._tick_follow()
        self.controller.request_preview.assert_called_once()

    def test_pause_disconnect_and_fixed_cancel_pending_requests(self):
        for field, value in (("paused", True), ("clients", 0), ("follow_training", False)):
            with self.subTest(field=field):
                self.preview.set_follow(True)
                self.clock.return_value += self.preview.FOLLOW_INTERVAL
                self.preview._tick_follow()
                request = self.preview.follow_request
                self.assertIsNotNone(request)
                previous = self.preview.state[field]
                self.preview.state[field] = value
                self.preview._tick_follow()
                self.assertIsNone(self.preview.follow_request)
                self.controller.cancel_preview.assert_called_with(request)
                self.preview.state[field] = previous
        self.reader.assert_not_called()

    def test_stale_wrong_run_mismatched_config_and_timeout_keep_current_policy(self):
        for metadata in (dict(model_run_id="run-a", preview_training_steps=10),
                         dict(model_run_id="run-b", preview_training_steps=100),
                         dict(model_run_id="run-a", preview_training_steps=100, preview_experiment_config={})):
            self.reader.return_value = self.updated_actor, metadata
            self.preview.set_follow(True)
            self.clock.return_value += self.preview.FOLLOW_INTERVAL
            self.preview._tick_follow()
            self.preview._tick_follow()
            self.assertIs(self.preview.actor, self.actor)
            self.assertEqual(self.preview.state["preview_training_steps"], 10)
        self.clock.return_value += self.preview.FOLLOW_INTERVAL
        self.preview._tick_follow()
        self.clock.return_value += self.preview.FOLLOW_TIMEOUT + 1
        self.preview._tick_follow()
        self.assertEqual(self.preview.state["follow_status"], "error")
        self.assertTrue(self.preview.state["follow_error"])
        self.assertIsNone(self.preview.follow_request)
        self.simulator.reset.assert_not_called()

    def test_disabling_follow_during_policy_load_discards_late_actor(self):
        entered, unblock, disabled = threading.Event(), threading.Event(), threading.Event()
        self.preview.set_follow(True)
        self.preview._tick_follow()
        request = self.preview.follow_request

        def load(*_args, **_kwargs):
            entered.set()
            unblock.wait(2.)
            return self.updated_actor, dict(model_run_id="run-a", preview_training_steps=100)

        def disable():
            self.preview.set_follow(False)
            disabled.set()

        self.reader.side_effect = load
        worker = threading.Thread(target=self.preview._tick_follow, daemon=True)
        control = threading.Thread(target=disable, daemon=True)
        worker.start()
        try:
            self.assertTrue(entered.wait(1.))
            control.start()
            self.assertTrue(disabled.wait(1.))
        finally:
            unblock.set()
            worker.join(1.)
            if control.ident is not None:
                control.join(1.)
        self.controller.cancel_preview.assert_called_with(request)
        self.assertIs(self.preview.actor, self.actor)
        self.assertEqual(self.preview.state["preview_training_steps"], 10)

    def test_follow_progress_uses_the_manager_run_and_respects_stop(self):
        controller = object.__new__(TrainingController)
        controller._locked = nullcontext
        with tempfile.TemporaryDirectory() as path:
            run = Path(path)
            # The runner only owns phase and steps. Run identity comes from the manager.
            record = dict(mode="torque200", run_dir=str(run))
            runner = dict(phase="training", steps=100, run_dir="ignored")
            controller._current = Mock(return_value=(record, runner, True))
            controller._run_path = Mock(return_value=run)
            controller._latest = Mock(side_effect=AssertionError("archive scan"))
            self.assertEqual(controller.preview_progress("torque200"),
                             dict(active=True, phase="training", steps=100, run_dir=str(run)))
            (run / "stop.request").touch()
            self.assertEqual(controller.preview_progress("torque200")["phase"], "stopping")
            self.assertEqual(controller.preview_progress("original"), dict(active=False))


if __name__ == "__main__":
    unittest.main()

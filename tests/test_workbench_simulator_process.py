"""Exercise the spawn transport without native ML or graphics dependencies."""
import os
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/torque200"))
from workbench_simulator_process import SimulatorProcess, _World


def controlled_child(slots, operation, slot, args):
    if operation == "load":
        _, _, _, source, _ = args
        if source == "crash":
            os._exit(13)
        if source == "stall":
            time.sleep(30.)
        if source == "slow":
            time.sleep(.25)
        slots[slot] = _World(actor=16)
        return 1, {"pid": os.getpid()}
    if operation == "create":
        return None
    if operation == "remove":
        del slots[slot]
        return None
    actor, reset, size, paused, interval = args
    if reset:
        slots[slot].actor = 0
    slots[slot].actor += interval
    return (b"" if paused else b"jpeg"), {
        "actor": actor, "size": size, "elapsed": slots[slot].actor, "rendered": not paused,
    }


class SimulatorProcessTests(unittest.TestCase):
    def setUp(self):
        self.pool = SimulatorProcess(command=controlled_child, timeout=5.)
        self.addCleanup(self.pool._stop)

    def test_share_one_process_and_release_it_after_last_viewer(self):
        first = self.pool.viewport(lambda: False)
        second = self.pool.viewport(lambda: False)
        self.assertIsNone(self.pool.process)
        actor1, meta1 = first.load("mode", None, "saved", None)
        actor2, meta2 = second.load("mode", None, "saved", None)
        self.assertEqual(meta1["pid"], meta2["pid"])
        self.assertNotEqual(meta1["pid"], os.getpid())
        first.create("mode", None, None, (64, 48))
        first.configure_rendering(64, 48)
        first.reset()
        jpeg, state = first.frame(actor1, False, advance_seconds=.05)
        self.assertEqual((jpeg, state["size"], state["elapsed"]), (b"jpeg", (64, 48), .05))
        _, other = second.frame(actor2, False, advance_seconds=0.)
        self.assertEqual(other["elapsed"], 16.)
        paused, state = first.frame(actor1, True, advance_seconds=0.)
        self.assertEqual((paused, state["elapsed"], state["rendered"]), (jpeg, .05, False))
        first.close()
        self.assertTrue(self.pool.process.is_alive())
        second.close()
        self.assertIsNone(self.pool.process)
        self.assertEqual(self.pool.viewports, set())

    def test_crash_releases_pipe_and_requires_new_viewport(self):
        first = self.pool.viewport(lambda: False)
        with self.assertRaisesRegex(ValueError, "预览进程已结束"):
            first.load("mode", None, "saved", "crash")
        self.assertIsNone(self.pool.process)
        with self.assertRaisesRegex(ValueError, "预览进程已结束"):
            first.load("mode", None, "saved", None)
        fresh = self.pool.viewport(lambda: False)
        self.assertEqual(fresh.load("mode", None, "saved", None)[0], 1)

    def test_cancel_last_viewer_while_native_call_is_blocked(self):
        first = self.pool.viewport(lambda: True)
        started = time.monotonic()
        with self.assertRaisesRegex(ValueError, "已取消预览"):
            first.load("mode", None, "saved", "stall")
        self.assertLess(time.monotonic() - started, 5.)
        self.assertIsNone(self.pool.process)

    def test_cancel_only_when_no_shared_viewport_needs_the_process(self):
        cancelled = [False, False]
        first = self.pool.viewport(lambda: cancelled[0])
        second = self.pool.viewport(lambda: cancelled[1])
        _, first_meta = first.load("mode", None, "saved", None)
        _, second_meta = second.load("mode", None, "saved", None)
        self.assertEqual(first_meta["pid"], second_meta["pid"])
        cancelled[0] = True
        self.assertEqual(first.load("mode", None, "saved", "slow")[1]["pid"], second_meta["pid"])
        self.assertTrue(self.pool.process.is_alive())
        cancelled[1] = True
        with self.assertRaisesRegex(ValueError, "已取消预览"):
            first.load("mode", None, "saved", "stall")
        self.assertIsNone(self.pool.process)


if __name__ == "__main__":
    unittest.main()

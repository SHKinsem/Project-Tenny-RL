"""IPC and command contracts for the isolated LegWheel simulator."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/torque200"))
from legwheel_drive_runner import Driver, NEUTRAL, parse_command


class Sim:
    def __init__(self):
        self.reset()

    def reset(self):
        self.steps = 0
        self.end_reason = None
        self.command = None

    def step(self, command):
        self.steps += 1
        self.command = command
        if self.steps > 1:
            self.end_reason = "pitch_limit"

    def telemetry(self):
        return {"controlSteps": self.steps, "appliedCommand": self.command}


class DriverTests(unittest.TestCase):
    def test_command_is_clamped_and_requires_finite_axes(self):
        self.assertEqual(parse_command(dict(forward=2, yaw=-3, height=2, roll=-1)),
                         dict(forward=.2, yaw=-1.5, height=0., roll=-.2))
        with self.assertRaises(ValueError):
            parse_command({**NEUTRAL, "height": float("nan")})
        with self.assertRaises(ValueError):
            parse_command({"forward": .2})

    def test_ready_then_atomic_run_applies_axes_and_ends(self):
        driver = Driver(Sim())
        self.assertEqual(driver.snapshot()["status"], "ready")
        self.assertEqual(driver.snapshot()["controlSteps"], 0)
        command = {**NEUTRAL, "height": -.4, "yaw": .5}
        driver.receive({"op": "run", **command}, now=2.)
        driver.tick()
        self.assertEqual(driver.snapshot()["appliedCommand"], command)
        driver.tick()
        self.assertEqual(driver.snapshot()["status"], "ended")
        driver.receive({"op": "run"}, now=3.)
        self.assertEqual(driver.snapshot()["status"], "ended")
        driver.receive({"op": "reset"}, now=3.)
        self.assertEqual(driver.snapshot()["status"], "ready")
        self.assertEqual(driver.snapshot()["controlSteps"], 0)

    def test_deadman_and_pause_clears_every_axis(self):
        driver = Driver(Sim())
        driver.receive({"op": "run", "forward": .2, "yaw": .5, "height": -.4, "roll": .1}, now=2.)
        self.assertFalse(driver.expire(2.74))
        self.assertTrue(driver.expire(2.75))
        self.assertEqual(driver.snapshot()["command"], NEUTRAL)
        driver.receive({"op": "command", **{**NEUTRAL, "roll": .1}}, now=3.)
        driver.receive({"op": "pause"}, now=3.1)
        self.assertEqual(driver.snapshot()["status"], "paused")
        self.assertEqual(driver.snapshot()["command"], NEUTRAL)


if __name__ == "__main__":
    unittest.main()


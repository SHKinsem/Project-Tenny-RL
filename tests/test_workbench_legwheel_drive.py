"""Manager and HTTP checks with a real small subprocess, without ML dependencies."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from experiments.torque200 import workbench_web
from experiments.torque200.workbench_api import WorkbenchError
from experiments.torque200.workbench_legwheel_drive import DriveManager, DriveSource, NEUTRAL


EXPERIMENT = "1" * 32
REQUEST = "2" * 32
OTHER = "3" * 32
ROUTE = "/api/workbench/v1/legwheel-drive"
SCENE = {"schemaVersion": 1, "meshes": [{"name": "robot"}]}
CHILD = """
import json, sys
state = {"status":"ready", "command":dict(forward=0., yaw=0., height=-.25, roll=0.), "controlSteps":0}
def emit(kind, **fields):
    print(json.dumps(dict(type=kind, **fields)), flush=True)
emit("scene",scene=dict(schemaVersion=1,meshes=[dict(name="robot")]))
emit("state", state=state)
for line in sys.stdin:
    data=json.loads(line)
    op=data.pop("op")
    if data:
        state["command"]=data
    if op=="run":
        state.update(status="running",controlSteps=1,appliedCommand=state["command"])
    if op=="reset":
        state.update(status="ready",controlSteps=0)
    emit("state",state=state)
"""


class DriveTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.child = self.root / "child.py"
        self.child.write_text(CHILD, encoding="utf8")
        self.now = 0.
        self.processes = []
        self.source = Mock()
        self.source.argv.return_value = [sys.executable, "-u", str(self.child)]
        self.manager = DriveManager(lambda experiment: self.source, tempfile.TemporaryFile,
                                    clock=lambda: self.now, popen=self.spawn)
        self.addCleanup(self.cleanup)

    def spawn(self, *args, **kwargs):
        process = subprocess.Popen(*args, **kwargs)
        self.processes.append(process)
        return process

    def cleanup(self):
        if self.manager.active is not None:
            self.manager.submit({"action": "close", "sessionId": self.manager.active.id})
        for process in self.processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=2.)

    def opened(self, request_id=REQUEST):
        return self.manager.submit({"action": "open", "experimentId": EXPERIMENT, "requestId": request_id})

    def wait(self, token, predicate):
        deadline = time.monotonic() + 4.
        while time.monotonic() < deadline:
            value = self.manager.get(token)
            if predicate(value["state"]):
                return value
            time.sleep(.01)
        self.fail(f"Drive state did not reach expected value: {value}")

    def test_first_step_uses_atomic_command_and_stale_input_cannot_restore_motion(self):
        result = self.opened()
        token = result["sessionId"]
        self.assertEqual(self.opened()["sessionId"], token)
        with self.assertRaises(WorkbenchError) as busy:
            self.opened(OTHER)
        self.assertEqual(busy.exception.status, 409)
        with self.assertRaises(WorkbenchError) as denied:
            self.manager.get(OTHER)
        self.assertEqual(denied.exception.status, 404)
        self.wait(token, lambda state: state["status"] == "ready")
        self.assertEqual(self.manager.get(token, scene=True), SCENE)
        moving = {**NEUTRAL, "forward": 3., "yaw": -2.}
        self.manager.submit({"action": "run", "command": moving, "sessionId": token, "sequence": 1})
        running = self.wait(token, lambda state: state["status"] == "running")["state"]
        self.assertEqual(running["appliedCommand"], {**NEUTRAL, "forward": .2, "yaw": -1.5})
        self.manager.submit({"action": "command", "command": NEUTRAL, "sessionId": token, "sequence": 3})
        stale = self.manager.submit({"action": "command", "command": moving, "sessionId": token, "sequence": 2})
        self.assertEqual(stale["acceptedSequence"], 3)
        self.wait(token, lambda state: state["command"] == NEUTRAL)
        closed = self.manager.submit({"action": "close", "sessionId": token})
        self.assertEqual(closed["state"]["status"], "closed")
        self.assertIsNotNone(self.processes[0].poll())

    def test_deadmen_clear_commands_and_reap_an_abandoned_process(self):
        token = self.opened()["sessionId"]
        self.wait(token, lambda state: state["status"] == "ready")
        self.manager.submit({"action": "run", "command": {**NEUTRAL, "forward": .1},
                             "sessionId": token, "sequence": 1})
        self.wait(token, lambda state: state["command"]["forward"] == .1)
        self.now = 1.
        self.wait(token, lambda state: state["command"] == NEUTRAL)
        self.now = 11.1
        expired = self.wait(token, lambda state: state["status"] == "closed")
        self.assertFalse(expired["sceneReady"])
        self.assertIsNotNone(self.processes[0].poll())

    def test_close_by_request_id_cancels_validation_and_late_open(self):
        entered = threading.Event()
        def prepare(cancelled):
            entered.set()
            cancelled.wait(2.)
        self.source.validate.side_effect = prepare
        self.opened()
        self.assertTrue(entered.wait(1.))
        closed = self.manager.submit({"action": "close", "requestId": REQUEST})
        self.assertEqual(closed["state"]["status"], "closed")
        self.assertEqual(self.opened()["state"]["status"], "closed")
        self.assertEqual(self.processes, [])
        self.manager.submit({"action": "close", "requestId": OTHER})
        with self.assertRaises(WorkbenchError) as rejected:
            self.opened(OTHER)
        self.assertEqual(rejected.exception.status, 410)

    def test_checkpoint_hash_is_the_frozen_tree_digest(self):
        checkpoint = self.root / "checkpoint"
        checkpoint.mkdir()
        path = checkpoint / "weights"
        path.write_bytes(b"weights")
        digest = hashlib.sha256(b"weights\0" + hashlib.sha256(b"weights").digest()).hexdigest()
        source = DriveSource(self.root, sys.executable, self.root / "asset.json", checkpoint, digest, None)
        source.validate(threading.Event())
        path.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "摘要"):
            source.validate(threading.Event())

    def test_http_requires_session_and_enforces_same_origin(self):
        controller = SimpleNamespace(original_root=self.root)
        # Give the inner handler an explicit closed-over root.
        root = self.root
        class Handler(BaseHTTPRequestHandler):
            def drive(self):
                workbench_web.dispatch(self, artifacts=root, mode="original", controller=controller)
            do_GET = do_POST = drive

            def log_message(self, *_):
                pass

        with (patch.object(workbench_web, "_legwheel_service", return_value=SimpleNamespace(drive=self.manager)),
              ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server):
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}" + ROUTE
            payload = json.dumps({"action": "open", "experimentId": EXPERIMENT, "requestId": REQUEST}).encode()
            try:
                for suffix, status in (("", 400), ("?sessionId=" + OTHER, 404),
                                       ("?sessionId=" + OTHER + "&view=another", 400)):
                    with self.assertRaises(HTTPError) as rejected:
                        urlopen(base + suffix, timeout=2.)
                    self.assertEqual(rejected.exception.status, status)
                with self.assertRaises(HTTPError) as rejected:
                    urlopen(Request(base, payload, {"Content-Type": "application/json",
                                                    "Origin": "http://foreign.test"}), timeout=2.)
                self.assertEqual(rejected.exception.status, 403)
                with urlopen(Request(base, payload, {"Content-Type": "application/json"}), timeout=2.) as response:
                    token = json.load(response)["sessionId"]
                    self.assertEqual(response.status, 202)
                self.wait(token, lambda state: state["status"] == "ready")
                with urlopen(base + "?sessionId=" + token + "&view=scene", timeout=2.) as response:
                    self.assertEqual(json.load(response), SCENE)
            finally:
                server.shutdown()
                thread.join(timeout=1.)


if __name__ == "__main__":
    unittest.main()

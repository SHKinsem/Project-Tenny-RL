"""Single, leased CPU test-drive process behind an opaque per-tab token."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
from io import BufferedReader
import json
import logging
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import threading
import time
from uuid import uuid4

if __package__:
    from .legwheel_drive_runner import COMMAND_LIMITS, COMMAND_TIMEOUT, NEUTRAL, parse_command
    from .workbench_api import WorkbenchError
else:
    from legwheel_drive_runner import COMMAND_LIMITS, COMMAND_TIMEOUT, NEUTRAL, parse_command
    from workbench_api import WorkbenchError


UNITS = {"forward": "m/s", "yaw": "rad/s", "height": "rad", "roll": "rad"}
LIMITS = {axis: {"min": lo, "max": hi, "neutral": NEUTRAL[axis], "unit": UNITS[axis]}
          for axis, (lo, hi) in COMMAND_LIMITS.items()}
TOKEN = re.compile(r"[0-9a-f]{32}\Z")
PREPARE_SECONDS = 120.
LEASE_SECONDS = 10.
MAX_LINE = 2 * 1024 * 1024
MAX_PENDING = 32
RUNNER_STATES = {"loading", "ready", "running", "paused", "ended", "error"}
PUBLIC_STATE = {
    "status", "command", "appliedCommand", "pose", "controlSteps", "simulatedSeconds", "controlDtSeconds",
    "terminated", "terminationReason", "observation", "action", "ctrl", "qpos", "qvel",
    "xyDriftMm", "pitchDegrees", "plantPosition", "basePositionM", "velocity", "baseVelocityMps", "reward",
}


def _token(value):
    if not isinstance(value, str) or not TOKEN.fullmatch(value):
        raise ValueError("无效的试驾标识。")
    return value


def _err(code, status, message):
    return WorkbenchError("drive_" + code, status, message)


def _reject_constant(_):
    raise ValueError("Nonfinite drive packet")


def _bounded(command):
    try:
        if isinstance(command, dict):
            return parse_command(command)
    except (ValueError, OverflowError):
        pass
    raise ValueError("试驾指令须包含四个有限数值轴。")


@dataclass(frozen=True)
class DriveSource:
    original_root: Path
    python: str
    manifest: Path
    checkpoint: Path
    checkpoint_sha256: str
    policy_module: Path | None

    def argv(self):
        runner = Path(__file__).with_name("legwheel_drive_runner.py")
        args = [self.python, "-u", str(runner), "--original-root", str(self.original_root),
                "--asset-manifest", str(self.manifest), "--checkpoint", str(self.checkpoint),
                "--checkpoint-sha256", self.checkpoint_sha256]
        if self.policy_module is not None:
            args.extend(("--policy-module", str(self.policy_module)))
        return args

    def validate(self, cancelled):
        if self.checkpoint.resolve() != self.checkpoint or not self.checkpoint.is_dir():
            raise ValueError("试驾 checkpoint 路径无效。")
        digest = hashlib.sha256()
        for path in sorted(self.checkpoint.rglob("*")):
            if cancelled.is_set():
                return
            if path.is_symlink():
                raise ValueError("试驾 checkpoint 不能含链接。")
            if path.is_file():
                digest.update(path.relative_to(self.checkpoint).as_posix().encode() + b"\0")
                with path.open("rb") as stream:
                    digest.update(hashlib.file_digest(stream, "sha256").digest())
        if digest.hexdigest() != self.checkpoint_sha256:
            raise ValueError("试驾 checkpoint 摘要与已完成实验不一致。")


class _Session:
    def __init__(self, experiment_id, request_id, clock):
        self.id, self.request_id, self.experiment_id = uuid4().hex, request_id, experiment_id
        self.opened = self.seen = clock()
        self.command_expires = 0.
        self.sequence = 0
        self.state = {"status": "loading", "command": dict(NEUTRAL), "controlSteps": 0, "simulatedSeconds": 0.}
        self.scene = None
        self.pending = deque()
        self.cancelled, self.done, self.wake = threading.Event(), threading.Event(), threading.Event()


class DriveManager:
    def __init__(self, source, reserve, *, clock=time.monotonic, popen=subprocess.Popen):
        self.source, self.reserve, self.clock, self.popen = source, reserve, clock, popen
        self.lock = threading.RLock()
        self.active = None
        self.recent = deque(maxlen=16)
        self.cancelled_requests = deque(maxlen=32)

    def _snapshot(self, session):
        return {"schemaVersion": 1, "sessionId": session.id, "experimentId": session.experiment_id,
                "state": dict(session.state), "sceneReady": session.scene is not None,
                "acceptedSequence": session.sequence, "limits": LIMITS,
                "leaseSeconds": LEASE_SECONDS, "commandTimeoutSeconds": COMMAND_TIMEOUT}

    def _find(self, value, *, request=False):
        value = _token(value)
        field = "request_id" if request else "id"
        return next((item for item in (self.active, *self.recent)
                     if item is not None and getattr(item, field) == value), None)

    def _required(self, value):
        result = self._find(value)
        if result is None:
            raise _err("not_found", 404, "找不到此试驾会话。")
        return result

    def get(self, session_id, *, scene=False):
        with self.lock:
            session = self._required(session_id)
            if self._alive(session):
                session.seen = self.clock()
            if scene:
                if session.scene is None:
                    raise _err("scene_unavailable", 409, "试驾场景仍在准备。")
                return session.scene
            return self._snapshot(session)

    def _open(self, request):
        if set(request) != {"action", "experimentId", "requestId"}:
            raise ValueError("开启试驾只接受实验和请求标识。")
        experiment_id, request_id = _token(request["experimentId"]), _token(request["requestId"])
        with self.lock:
            former = self._find(request_id, request=True)
            if former is not None:
                if former.experiment_id != experiment_id:
                    raise _err("conflict", 409, "同一试驾请求不能切换实验。")
                return self._snapshot(former)
            if any(key == request_id and until > self.clock() for key, until in self.cancelled_requests):
                raise _err("closed", 410, "这次试驾请求已取消。")
            if self.active is not None:
                raise _err("busy", 409, "已有试驾会话，请先关闭。")
            source = self.source(experiment_id)
            lease = self.reserve()
            if lease is None:
                raise _err("busy", 409, "已有试驾会话，请先关闭。")
            session = _Session(experiment_id, request_id, self.clock)
            self.active = session
            try:
                threading.Thread(target=self._worker, args=(session, source, lease),
                                 name="legwheel-drive", daemon=True).start()
            except BaseException:
                self.active = None
                lease.close()
                raise
            return self._snapshot(session)

    def _cancel(self, session):
        if not session.done.is_set():
            session.state = {**session.state, "status": "closing", "command": dict(NEUTRAL)}
            session.cancelled.set()
            session.wake.set()

    def _alive(self, session):
        if session is not self.active or session.cancelled.is_set():
            return False
        now = self.clock()
        if (now - session.seen >= LEASE_SECONDS
                or (session.state["status"] == "loading" and now - session.opened >= PREPARE_SECONDS)):
            self._cancel(session)
            return False
        return True

    def _close(self, request):
        if set(request) not in ({"action", "sessionId"}, {"action", "requestId"}):
            raise ValueError("关闭试驾只接受一个会话或请求标识。")
        with self.lock:
            if "sessionId" in request:
                session = self._required(request["sessionId"])
            else:
                request_id = _token(request["requestId"])
                session = self._find(request_id, request=True)
                if session is None:
                    self.cancelled_requests.append((request_id, self.clock() + PREPARE_SECONDS))
                    return {"schemaVersion": 1, "sessionId": None, "state": {"status": "closed"}}
            self._cancel(session)
        session.done.wait(2.)
        with self.lock:
            return self._snapshot(session)

    def submit(self, request):
        action = request.get("action")
        if action == "open":
            return self._open(request)
        if action == "close":
            return self._close(request)
        if action not in {"run", "pause", "reset", "command"}:
            raise ValueError("未知试驾操作。")
        fields = {"action", "sessionId", "sequence"}
        has_command = "command" in request
        if (set(request) != (fields | {"command"} if has_command else fields)
                or (has_command and action not in {"run", "command"}) or (action == "command" and not has_command)):
            raise ValueError("无效的试驾操作字段。")
        sequence = request["sequence"]
        if type(sequence) is not int or not 1 <= sequence <= 2 ** 53 - 1:
            raise ValueError("无效的试驾操作序号。")
        packet = {"op": action}
        if has_command:
            packet.update(_bounded(request["command"]))
        with self.lock:
            session = self._required(request.get("sessionId"))
            if sequence <= session.sequence:
                return self._snapshot(session)
            if not self._alive(session) or session.state["status"] not in {
                    "ready", "running", "paused", "ended"}:
                raise _err("not_ready", 409, "试驾会话未就绪或已关闭。")
            if action == "run" and session.state["status"] == "ended":
                raise _err("reset_required", 409, "回合已结束，请先重置。")
            if action in {"pause", "reset"}:
                session.pending = deque(value for value in session.pending if value["op"] not in {"command", "run"})
                session.command_expires = 0.
            if session.pending and session.pending[-1]["op"] == "command" and has_command:
                session.pending.pop()
            if len(session.pending) >= MAX_PENDING:
                raise _err("busy", 409, "试驾指令处理较慢，请稍后重试。")
            session.sequence = sequence
            session.seen = self.clock()
            if has_command:
                session.command_expires = session.seen + COMMAND_TIMEOUT
            session.pending.append(packet)
            session.wake.set()
            return self._snapshot(session)

    def _read(self, session, stream):
        try:
            while not session.cancelled.is_set():
                line = stream.readline(MAX_LINE + 1)
                if not line or len(line) > MAX_LINE:
                    return
                try:
                    packet = json.loads(line, parse_constant=_reject_constant)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(packet, dict):
                    continue
                with self.lock:
                    if session.cancelled.is_set():
                        return
                    if packet.get("type") == "scene" and session.scene is None:
                        scene = packet.get("scene")
                        if isinstance(scene, dict) and scene.get("schemaVersion") == 1 and scene.get("meshes"):
                            session.scene = scene
                    elif packet.get("type") == "state" and isinstance(packet.get("state"), dict):
                        state = packet["state"]
                        if state.get("status") in RUNNER_STATES:
                            session.state = {key: value for key, value in state.items() if key in PUBLIC_STATE}
                            if state["status"] == "error":
                                session.state["error"] = "试驾仿真出错，请关闭后重试。"
        except (OSError, ValueError):
            pass

    def _drive(self, session, process):
        while process.poll() is None:
            with self.lock:
                now = self.clock()
                if not self._alive(session):
                    return
                if session.command_expires and now >= session.command_expires:
                    # A queued nonzero command is stale even if the runner has not read it.
                    revised = deque()
                    for packet in session.pending:
                        if packet["op"] == "command":
                            continue
                        revised.append({**packet, **NEUTRAL} if packet["op"] == "run" else packet)
                    revised.appendleft({"op": "command", **NEUTRAL})
                    session.pending = revised
                    session.command_expires = 0.
                while session.pending:
                    body = (json.dumps(session.pending[0], separators=(",", ":")) + "\n").encode("ascii")
                    try:
                        written = process.stdin.write(body)
                    except BlockingIOError:
                        break
                    if written is None:
                        break
                    if written != len(body):
                        raise OSError("Incomplete drive command")
                    session.pending.popleft()
            session.wake.wait(.05)
            session.wake.clear()

    @staticmethod
    def _reap(process):
        process.stdin.close()
        for timeout, sig in ((.20, signal.SIGTERM), (.40, getattr(signal, "SIGKILL", signal.SIGTERM))):
            try:
                process.wait(timeout=timeout)
                return
            except subprocess.TimeoutExpired:
                try:
                    if os.name == "nt":
                        process.kill()
                    else:
                        os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass
        process.wait(timeout=1.)

    def _worker(self, session, source, lease):
        process, reader, output, error = None, None, None, None
        try:
            with lease, tempfile.TemporaryFile() as diagnostics:
                source.validate(session.cancelled)
                with self.lock:
                    if not self._alive(session):
                        return
                argv = source.argv()
                kwargs = {"start_new_session": True, "pass_fds": (lease.fileno(),)} if os.name != "nt" else {}
                env = {**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "", "PYTHONUTF8": "1"}
                process = self.popen(argv, cwd=Path(argv[2]).parent, env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=diagnostics, bufsize=0, **kwargs)
                try:
                    if os.name != "nt":
                        os.set_blocking(process.stdin.fileno(), False)
                    output = BufferedReader(process.stdout)
                    reader = threading.Thread(target=self._read, args=(session, output), daemon=True)
                    reader.start()
                    self._drive(session, process)
                finally:
                    self._reap(process)
                    if reader is not None and reader.ident is not None:
                        reader.join(timeout=1.)
                    (output or process.stdout).close()
                    if not session.cancelled.is_set():
                        diagnostics.seek(max(0, diagnostics.tell() - 4096))
                        logging.getLogger(__name__).warning("LegWheel drive runner exited: %r", diagnostics.read())
        except ValueError as exc:
            error = str(exc)
        except (OSError, subprocess.SubprocessError):
            error = "无法启动或继续试驾仿真。"
        finally:
            with self.lock:
                session.state = {**session.state, "status": "closed" if session.cancelled.is_set() else "error",
                                 "command": dict(NEUTRAL)}
                if not session.cancelled.is_set():
                    session.state["error"] = error or "试驾仿真已停止，请重新开启。"
                session.pending.clear()
                session.scene = None
                if self.active is session:
                    self.active = None
                self.recent.append(session)
                session.done.set()

"""One disposable CPU render process shared by the currently viewed slots."""
from dataclasses import dataclass
import multiprocessing
import os
import time


@dataclass
class _World:
    simulator: object = None
    actor: object = None
    actor_id: int = 0
    candidate: object = None
    candidate_id: int = 0


def _command(worlds, operation, slot, args):
    if operation == "remove":
        world = worlds.pop(slot, None)
        if world is not None and world.simulator is not None:
            world.simulator.close()
        return None
    world = worlds.setdefault(slot, _World())
    if operation == "load":
        from hybrid_web import load_baseline, load_live_snapshot, load_saved

        mode, root, kind, source, refresh = args
        if kind == "live":
            loaded = load_live_snapshot(source, mode, root, refresh=refresh)
        elif source is None:
            loaded = load_baseline(mode, root)
        else:
            loaded = load_saved(source, mode, root)
        if loaded is None:
            return None
        world.candidate, metadata = loaded
        world.candidate_id += 1
        return world.candidate_id, metadata
    if operation == "create":
        from hybrid_web import Simulator

        mode, root, config, size, backend = args
        world.simulator = Simulator(mode, root, config, render_size=size, backend=backend)
        return None
    if operation == "scene":
        return world.simulator.scene_payload()
    if operation != "frame":
        raise ValueError("Unknown preview operation")
    actor_id, reset, size, paused, interval = args
    if actor_id != world.actor_id:
        if actor_id != world.candidate_id or world.candidate is None:
            raise ValueError("Unknown preview actor")
        world.actor, world.candidate = world.candidate, None
        world.actor_id = actor_id
        reset = True
    if reset:
        world.simulator.reset()
        if hasattr(world.actor, "clean_history"):
            world.actor.clean_history()
    world.simulator.configure_rendering(*size)
    jpg, state = world.simulator.frame(world.actor, paused, advance_seconds=interval)
    return (jpg if state.get("rendered", True) else b""), state


def _serve(connection, command):
    os.environ["JAX_PLATFORMS"] = "cpu"
    worlds = {}
    with connection:
        while True:
            try:
                operation, slot, args = connection.recv()
            except (EOFError, OSError):
                break
            try:
                reply = True, command(worlds, operation, slot, args)
            except Exception as exc:
                reply = False, str(exc)
            try:
                connection.send(reply)
            except (EOFError, OSError):
                break
    for world in worlds.values():
        if world.simulator is not None:
            world.simulator.close()


class SimulatorProcess:
    """Worker-thread-owned RPC connection. Process exit reclaims native caches."""

    def __init__(self, *, command=_command, timeout=120.):
        self.context = multiprocessing.get_context("spawn")
        self.command, self.timeout = command, timeout
        self.process = self.connection = None
        self.viewports = set()
        self.next_slot = 0

    def viewport(self, cancelled):
        self.next_slot += 1
        viewport = RemoteViewport(self, self.next_slot, cancelled)
        self.viewports.add(viewport)
        return viewport

    def _start(self):
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_serve, args=(child, self.command),
                                       name="workbench-renderer", daemon=True)
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.process, self.connection = process, parent

    def call(self, viewport, operation, *args):
        if viewport not in self.viewports:
            raise ValueError("预览进程已结束，请重新打开画面。")
        if self.process is None:
            self._start()
        connection = self.connection
        try:
            connection.send((operation, viewport.slot, args))
            deadline = time.monotonic() + self.timeout
            while not connection.poll(.1):
                if viewport.cancelled() and all(other.cancelled() for other in self.viewports if other is not viewport):
                    self._stop()
                    if operation == "remove":
                        return None
                    raise ValueError("已取消预览。")
                if time.monotonic() >= deadline:
                    self._stop()
                    raise ValueError("预览进程响应超时，请重新打开画面。")
            okay, result = connection.recv()
        except (EOFError, OSError) as exc:
            self._stop()
            raise ValueError("预览进程已结束，请重新打开画面。") from exc
        if not okay:
            raise ValueError(result)
        return result

    def release(self, viewport):
        if viewport not in self.viewports:
            return
        if len(self.viewports) == 1:
            self._stop()
        else:
            try:
                self.call(viewport, "remove")
            finally:
                self.viewports.discard(viewport)

    def _stop(self):
        process, connection = self.process, self.connection
        self.process = self.connection = None
        self.viewports.clear()
        if process is None:
            return
        connection.close()
        process.join(.25)
        if process.is_alive():
            process.terminate()
            process.join(.5)
        if process.is_alive():
            process.kill()
            process.join(.5)
        if not process.is_alive():
            process.close()


class RemoteViewport:
    def __init__(self, pool, slot, cancelled):
        self.pool, self.slot, self.cancelled = pool, slot, cancelled
        self._reset = False
        self._size = ()
        self._jpg = b""

    def load(self, mode, root, kind, source, *, refresh=False):
        return self.pool.call(self, "load", mode, root, kind, source, refresh)

    def create(self, mode, root, config, size, *, backend="jpeg"):
        self.pool.call(self, "create", mode, root, config, size, backend)

    def scene_payload(self):
        return self.pool.call(self, "scene")

    def reset(self):
        self._reset = True

    def configure_rendering(self, width, height):
        self._size = (width, height)

    def frame(self, actor, paused, *, advance_seconds):
        jpg, state = self.pool.call(self, "frame", actor, self._reset, self._size, paused, advance_seconds)
        self._reset = False
        if jpg:
            self._jpg = jpg
        return self._jpg, state

    def close(self):
        self.pool.release(self)

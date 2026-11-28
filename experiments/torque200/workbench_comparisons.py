"""Serve the fixed, integrity-checked paired evaluation package."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import stat

if __package__:
    from .workbench_api import WorkbenchError
else:
    from workbench_api import WorkbenchError


PREFIX = "/api/workbench/v1/comparison"
COMPARISON_ID = "mature-vs-weak-wheel"
CASE_IDS = ("nominal", "pitch-plus", "pitch-minus", "heldout-plus", "heldout-minus")
REPORT_FILE = "report.json"
SCENE_FILE = "scene.json"
ARCHIVE_FILE = "trajectories.zip"
DOWNLOAD_NAME = "tenny-mature-vs-weak-wheel-trajectories.zip"
FILE_LIMITS = {
    "manifest.json": 64 * 1024,
    REPORT_FILE: 256 * 1024,
    SCENE_FILE: 2 * 1024 * 1024,
    ARCHIVE_FILE: 160 * 1024 * 1024,
    **{f"replay-{name}.json": 8 * 1024 * 1024 for name in CASE_IDS},
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def _reject(_):
    raise ValueError("Nonfinite JSON")


def _source_invalid():
    return WorkbenchError("comparison_source_invalid", 503, "冻结对比资料校验失败。")


@contextmanager
def _open_file(root, name):
    path = root / name
    try:
        for item in (root, path):
            info = item.lstat()
            if (stat.S_ISLNK(info.st_mode) or
                    getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
                raise _source_invalid()
        if not stat.S_ISREG(info.st_mode):
            raise _source_invalid()
        limit = FILE_LIMITS[name]
        if info.st_size > limit:
            raise WorkbenchError("resource_too_large", 413, "对比资料超过读取上限。")
        with path.open("rb") as stream:
            yield stream, info.st_size
    except FileNotFoundError:
        raise WorkbenchError("comparison_unavailable", 503, "冻结对比资料尚未部署。") from None
    except OSError:
        raise _source_invalid() from None


def _read_file(root, name):
    with _open_file(root, name) as (stream, size):
        data = stream.read(size + 1)
        if len(data) != size:
            raise _source_invalid()
        return data


class ComparisonReader:
    """Project no filesystem path from a query or the frozen package inventory."""

    def __init__(self, data_root=None):
        bundled = Path(__file__).with_name("workbench-comparison-data")
        local = Path(__file__).resolve().parents[2] / "tasks/results/model-compare-20261128/package"
        self.root = Path(data_root).absolute() if data_root is not None else (
            bundled if bundled.exists() or bundled.is_symlink() else local)

    def _inventory(self):
        try:
            manifest = json.loads(_read_file(self.root, "manifest.json"), parse_constant=_reject)
            files = manifest["files"]
            if (manifest.get("schemaVersion") != 1 or manifest.get("id") != COMPARISON_ID
                    or set(files) != set(FILE_LIMITS) - {"manifest.json"}):
                raise ValueError("Invalid comparison inventory")
            return files
        except (ValueError, TypeError, KeyError, AttributeError):
            raise _source_invalid() from None

    def _verified(self, name, inventory):
        data = _read_file(self.root, name)
        if inventory[name] != {"sha256": sha256(data), "size": len(data)}:
            raise _source_invalid()
        return data

    def report(self):
        inventory = self._inventory()
        try:
            report = json.loads(self._verified(REPORT_FILE, inventory), parse_constant=_reject)
            if (report.get("schemaVersion") != 1 or report.get("id") != COMPARISON_ID
                    or tuple(case["id"] for case in report["cases"]) != CASE_IDS
                    or report.get("worstCaseId") not in CASE_IDS
                    or report.get("archiveSha256") != inventory[ARCHIVE_FILE]["sha256"]):
                raise ValueError("Invalid comparison report")
            return report
        except (ValueError, TypeError, KeyError, AttributeError):
            raise _source_invalid() from None

    def scene(self):
        return self._verified(SCENE_FILE, self._inventory())

    def replay(self, case_id):
        if case_id not in CASE_IDS:
            raise WorkbenchError("comparison_case_not_found", 404, "未登记这个固定初态。")
        return self._verified(f"replay-{case_id}.json", self._inventory())

    @contextmanager
    def archive(self):
        expected = self._inventory()[ARCHIVE_FILE]
        with _open_file(self.root, ARCHIVE_FILE) as (stream, size):
            if expected != {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(), "size": size}:
                raise _source_invalid()
            stream.seek(0)
            yield stream, size

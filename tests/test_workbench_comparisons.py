"""Integrity checks and read-only HTTP contract for the frozen comparison."""
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

from experiments.torque200 import workbench_web
from experiments.torque200.build_workbench_comparison import _case_key
from experiments.torque200.workbench_comparisons import (
    ARCHIVE_FILE, CASE_IDS, COMPARISON_ID, DOWNLOAD_NAME, FILE_LIMITS, PREFIX, ComparisonReader,
)


def checked_package(root):
    archive_path = root / ARCHIVE_FILE
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("mature.npz", b"baseline")
        archive.writestr("weak.npz", b"candidate")
    zip_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    report = {"schemaVersion": 1, "id": COMPARISON_ID, "worstCaseId": CASE_IDS[-1],
              "archiveSha256": zip_sha, "cases": [{"id": case} for case in CASE_IDS]}
    (root / "report.json").write_text(json.dumps(report), encoding="utf8")
    (root / "scene.json").write_text(json.dumps({"schemaVersion": 1, "upAxis": "z"}), encoding="utf8")
    for case_id in CASE_IDS:
        (root / f"replay-{case_id}.json").write_text(json.dumps({"caseId": case_id}), encoding="utf8")
    files = {}
    for name in FILE_LIMITS:
        if name != "manifest.json":
            source = (root / name).read_bytes()
            files[name] = {"sha256": hashlib.sha256(source).hexdigest(), "size": len(source)}
    (root / "manifest.json").write_text(json.dumps({"schemaVersion": 1, "id": COMPARISON_ID, "files": files}),
                                      encoding="utf8")
    return report


@contextmanager
def server(root):
    class Handler(BaseHTTPRequestHandler):
        def serve(self):
            workbench_web.dispatch(self, artifacts=root, mode="leg_force_bc")

        do_GET = do_HEAD = do_POST = do_PUT = serve

        def log_message(self, *_args):
            pass

    with patch.object(workbench_web, "_comparison_reader", return_value=ComparisonReader(root)):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as result:
            work = threading.Thread(target=result.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
            work.start()
            try:
                yield f"http://127.0.0.1:{result.server_port}{PREFIX}"
            finally:
                result.shutdown()
                work.join(timeout=1.)


class WorstCaseTests(unittest.TestCase):
    def test_worst_orders_candidate_failure_before_late_drift(self):
        def candidate(terminated, duration, drift):
            return {"candidate": {"termination": {"terminated": terminated}, "survivalSeconds": duration,
                                  "last10sDriftM": drift}}

        early = candidate(True, 5., None)
        later = candidate(True, 45., .3)
        wide = candidate(False, 120., .4)
        narrow = candidate(False, 120., .04)
        self.assertEqual(sorted((wide, narrow, later, early), key=_case_key), [early, later, wide, narrow])


class ComparisonRouteTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.report = checked_package(self.root)
        self.base = self.enterContext(server(self.root))

    def test_report_scene_and_each_case_are_selectable(self):
        with urlopen(self.base, timeout=2.) as result:
            self.assertEqual(json.load(result), self.report)
        with urlopen(self.base + "-scene", timeout=2.) as result:
            self.assertEqual(json.load(result)["upAxis"], "z")
        for case_id in CASE_IDS:
            with urlopen(self.base + "-replay?caseId=" + case_id, timeout=2.) as result:
                self.assertEqual(json.load(result)["caseId"], case_id)

    def test_archive_is_a_verified_attachment_and_head_has_no_body(self):
        for method in ("GET", "HEAD"):
            request = Request(self.base + "-archive", method=method)
            with urlopen(request, timeout=2.) as result:
                self.assertEqual(result.headers["Content-Type"], "application/zip")
                self.assertEqual(result.headers["Content-Disposition"], f'attachment; filename="{DOWNLOAD_NAME}"')
                self.assertEqual(int(result.headers["Content-Length"]), (self.root / ARCHIVE_FILE).stat().st_size)
                data = result.read()
                if method == "HEAD":
                    self.assertEqual(data, b"")
                else:
                    self.assertEqual(hashlib.sha256(data).hexdigest(), self.report["archiveSha256"])

    def test_routes_reject_paths_duplicate_parameters_and_every_write(self):
        for suffix, status in (("?path=report.json", 400), ("-replay?caseId=", 400),
                               ("-replay?caseId=nominal&caseId=nominal", 400),
                               ("-replay?caseId=..%2Freport.json", 404),
                               ("-archive?file=trajectories.zip", 400)):
            with self.subTest(suffix=suffix), self.assertRaises(HTTPError) as error:
                urlopen(self.base + suffix, timeout=2.)
            self.assertEqual(error.exception.code, status)
        for suffix in ("", "-scene", "-replay?caseId=nominal", "-archive"):
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(self.base + suffix, data=b"{}", method="POST"), timeout=2.)
            self.assertEqual(error.exception.code, 405)
            self.assertEqual(error.exception.headers["Allow"], "GET, HEAD")

    def test_changed_source_fails_closed(self):
        (self.root / "scene.json").write_bytes(b"{}")
        with self.assertRaises(HTTPError) as error:
            urlopen(self.base + "-scene", timeout=2.)
        self.assertEqual(error.exception.code, 503)
        self.assertEqual(json.load(error.exception)["error"]["code"], "comparison_source_invalid")
        with (self.root / ARCHIVE_FILE).open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaises(HTTPError) as error:
            urlopen(self.base + "-archive", timeout=2.)
        self.assertEqual(error.exception.code, 503)


if __name__ == "__main__":
    unittest.main()

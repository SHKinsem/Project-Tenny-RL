"""Real historical reports through production dispatch and the fixed Windows bridge."""
from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import unittest
from urllib.parse import urlencode, urlsplit

from experiments.torque200.tests.test_workbench_production_http import server
from tenny.proxy import ConsoleBridge


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / 'docs/archives/balance-20261117/experiment-toolkit-20261117'
PREFIX = '/api/workbench/v1/'


class ExperimentRouteTests(unittest.TestCase):
    @staticmethod
    def request(address, path, method='GET'):
        connection = HTTPConnection(*address, timeout=5)
        try:
            connection.request(method, path, body=b'{}' if method == 'POST' else None,
                               headers={'Content-Type': 'application/json'} if method == 'POST' else {})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def test_two_real_reports_assets_head_and_read_only_through_bridge(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with server(root / 'artifacts', root) as (upstream, calls):
                bridge = ConsoleBridge(f'http://127.0.0.1:{upstream[1]}')
                try:
                    address = ('127.0.0.1', urlsplit(bridge.url).port)
                    status, _, body = self.request(address, PREFIX + 'experiments?offset=0&limit=20')
                    self.assertEqual(status, 200, body)
                    listing = json.loads(body)
                    self.assertEqual(len(listing['items']), 2)
                    for item in listing['items']:
                        query = urlencode({'studyId': item['id'], 'revision': item['revision']})
                        status, _, body = self.request(address, PREFIX + 'experiment?' + query)
                        self.assertEqual(status, 200, body)
                        detail = json.loads(body)
                        expected = json.loads((ARCHIVE / (item['id'] + '-report.json')).read_text(encoding='utf-8'))
                        self.assertEqual(detail['report'], expected)
                        self.assertFalse(item['capabilities']['resume'])
                        self.assertFalse(item['capabilities']['preview'])
                        self.assertNotIn(b'/home/', body)
                        self.assertNotIn(b'C:\\', body)
                        png = next(asset for asset in detail['assets'] if asset['contentType'] == 'image/png')
                        asset_query = urlencode({'studyId': item['id'], 'assetId': png['id'], 'revision': detail['revision']})
                        status, headers, image = self.request(address, PREFIX + 'experiment-asset?' + asset_query)
                        self.assertEqual(status, 200)
                        self.assertTrue(image.startswith(b'\x89PNG\r\n\x1a\n'))
                        self.assertEqual(headers['Content-Type'], 'image/png')
                        status, head_headers, empty = self.request(address, PREFIX + 'experiment-asset?' + asset_query, 'HEAD')
                        self.assertEqual((status, empty), (200, b''))
                        self.assertEqual(int(head_headers['Content-Length']), len(image))
                    for route in ('experiments', 'experiment', 'experiment-asset'):
                        status, headers, _ = self.request(address, PREFIX + route, 'POST')
                        self.assertEqual(status, 405)
                        self.assertEqual(headers['Allow'], 'GET, HEAD')
                    self.assertEqual(calls, [])
                finally:
                    bridge.close()
            self.assertFalse((root / 'artifacts').exists())

    def test_invalid_parameters_and_versions_never_reach_legacy_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with server(root, root) as (address, calls):
                for suffix in ('experiments?offset=-1', 'experiments?limit=0', 'experiments?offset=0&offset=1',
                               'experiment?studyId=', 'experiment?path=secret', 'experiments?revision='):
                    self.assertEqual(self.request(address, PREFIX + suffix)[0], 400, suffix)
                self.assertEqual(self.request(address, PREFIX + 'experiment?studyId=missing')[0], 404)
                status, _, body = self.request(address, PREFIX + 'experiments')
                item = json.loads(body)['items'][0]
                self.assertEqual(self.request(address, PREFIX + 'experiment?' + urlencode({'studyId': item['id'], 'revision': 'old'}))[0], 409)
                self.assertEqual(self.request(address, PREFIX + 'experiment-asset?' + urlencode({'studyId': item['id'], 'assetId': '../secret'}))[0], 404)
                self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import select
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tenny.proxy import ConsoleBridge


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.received = []
        received = self.received
        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_GET(self):
                if self.path == '/api/workbench/v1/comparison-archive':
                    payload = bytes(range(256)) * 513
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/zip')
                    self.send_header('Content-Length', str(len(payload)))
                    self.send_header('Content-Disposition', 'attachment; filename="trajectories.zip"')
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Security-Policy', "connect-src 'self'")
                self.end_headers()
                self.wfile.write(b'{"mode":"hybrid_virtual_leg_force_100"}')
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self.do_GET()
        self.upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()
        self.bridge = ConsoleBridge(f'http://127.0.0.1:{self.upstream.server_port}/')

    def tearDown(self):
        self.bridge.close()
        self.upstream.shutdown()
        self.upstream.server_close()

    def request(self, path='/state', method='GET', headers=None, body=None, timeout=2):
        connection = http.client.HTTPConnection('127.0.0.1', self.bridge.server.server_port, timeout=timeout)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        status, payload = response.status, response.read()
        connection.close()
        return status, payload

    def test_state_and_stop_request_reach_only_fixed_upstream(self):
        status, payload = self.request()
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)['mode'], 'hybrid_virtual_leg_force_100')
        status, _ = self.request('/training', 'POST', {'Content-Type': 'application/json'}, '{"action":"stop"}')
        self.assertEqual(status, 200)
        self.assertEqual(self.received, [{'action': 'stop'}])

    def test_foreign_hosts_origins_and_proxy_targets_are_rejected(self):
        self.assertEqual(self.request(headers={'Host': 'evil.example'})[0], 400)
        self.assertEqual(self.request(headers={'Origin': 'https://evil.example'})[0], 403)
        self.assertEqual(self.request('http://evil.example/state', headers={'Host': '127.0.0.1'})[0], 404)
        self.assertEqual(self.request('/training', 'POST', {'Content-Type': 'text/plain'}, '{}')[0], 415)
        self.assertEqual(self.received, [])

    def test_legwheel_page_and_experiment_controls_use_the_existing_bridge(self):
        endpoint = '/api/workbench/v1/legwheel'
        for path in ('/legwheel', '/workbench/legwheel.mjs', '/workbench/legwheel.css',
                     '/workbench/legwheel-digest.mjs', '/workbench/legwheel-network.mjs',
                     '/workbench/legwheel-editor.mjs', '/workbench/legwheel-drive.mjs', '/workbench/legwheel-model.webp',
                     endpoint + '?experimentId=sample', endpoint + '-drive?sessionId=sample'):
            self.assertEqual(self.request(path)[0], 200)
        for action in ('verify', 'train'):
            command = {'action': action, 'experimentId': 'sample'}
            code, _ = self.request(endpoint, 'POST', {'Content-Type': 'application/json'}, json.dumps(command))
            self.assertEqual(code, 200)
            self.assertEqual(self.received[-1], command)

        command = {'action': 'close', 'sessionId': 'sample'}
        code, _ = self.request(endpoint + '-drive', 'POST', {'Content-Type': 'application/json'}, json.dumps(command))
        self.assertEqual(code, 200)
        self.assertEqual(self.received[-1], command)

    def test_unavailable_upstream_is_recoverable_502(self):
        self.upstream.shutdown()
        self.upstream.server_close()
        # The bridge's production upstream timeout is 15 seconds; Windows may
        # retry a refused SYN longer than this test's usual 2-second client wait.
        self.assertEqual(self.request(timeout=20)[0], 502)

    def test_paused_stream_disconnect_reaches_upstream_across_two_bridges(self):
        send_next = threading.Event()
        disconnected = threading.Event()

        class PausedStream(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_response(200)
                if self.path.startswith('/stream.pose'):
                    self.send_header('Content-Type', 'application/x-ndjson')
                else:
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                self.wfile.write(b'first')
                if not send_next.wait(3):
                    return
                self.wfile.write(b'next')
                readable, _, _ = select.select([self.connection], [], [], 3)
                if readable and not self.connection.recv(1):
                    disconnected.set()

        origin = ThreadingHTTPServer(('127.0.0.1', 0), PausedStream)
        threading.Thread(target=origin.serve_forever, daemon=True).start()
        self.addCleanup(origin.server_close)
        self.addCleanup(origin.shutdown)
        inner = ConsoleBridge(f'http://127.0.0.1:{origin.server_port}')
        self.addCleanup(inner.close)
        outer = ConsoleBridge(inner.url)
        self.addCleanup(outer.close)
        for endpoint in ('/stream.mjpg', '/stream.pose'):
            with self.subTest(endpoint=endpoint):
                send_next.clear()
                disconnected.clear()
                client = http.client.HTTPConnection('127.0.0.1', outer.server.server_port, timeout=3)
                self.addCleanup(client.close)
                client.request('GET', endpoint + '?viewport=1')
                with client.getresponse() as response:
                    self.assertEqual(response.read(5), b'first')
                    send_next.set()
                    self.assertEqual(response.read(4), b'next')
                self.assertTrue(disconnected.wait(2), 'closing an idle stream must propagate without another frame')

    def test_workbench_routes_are_explicit_without_turning_into_open_proxy(self):
        for path in ('/workbench/app.mjs', '/workbench/pose-renderer.mjs', '/workbench/pose-stream.mjs',
                     '/workbench/styles.css', '/api/workbench/v1/state?mode=leg_force_bc',
                     '/workbench/comparison-view.mjs', '/api/workbench/v1/comparison',
                     '/api/workbench/v1/comparison-scene', '/api/workbench/v1/comparison-replay?caseId=nominal',
                     '/api/workbench/v1/catalog', '/api/workbench/v1/descriptor', '/legacy', '/health/workbench'):
            self.assertEqual(self.request(path)[0], 200)
        for path in ('/workbench/../console_train.py', '/workbench/private.mjs', '/api/workbench/v1/start',
                     '/api/workbench/v1/not-a-route'):
            self.assertEqual(self.request(path)[0], 404)
        connection = http.client.HTTPConnection('127.0.0.1', self.bridge.server.server_port, timeout=2)
        try:
            connection.request('GET', '/')
            response = connection.getresponse()
            self.assertEqual(response.getheader('Content-Security-Policy'), "connect-src 'self'")
            response.read()
        finally:
            connection.close()

    def test_comparison_export_passes_through_both_bridges(self):
        gateway = ConsoleBridge(self.bridge.url)
        self.addCleanup(gateway.close)
        with self.subTest('archive'):
            connection = http.client.HTTPConnection('127.0.0.1', gateway.server.server_port, timeout=3)
            self.addCleanup(connection.close)
            connection.request('GET', '/api/workbench/v1/comparison-archive')
            with connection.getresponse() as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader('Content-Type'), 'application/zip')
                self.assertEqual(response.getheader('Content-Disposition'), 'attachment; filename="trajectories.zip"')
                self.assertEqual(response.read(), bytes(range(256)) * 513)
        for suffix in ('comparison', 'comparison-replay', 'comparison-archive', 'comparison-scene'):
            self.assertEqual(self.request('/api/workbench/v1/' + suffix, 'POST')[0], 405)
        self.assertFalse(self.received)


if __name__ == '__main__':
    unittest.main()

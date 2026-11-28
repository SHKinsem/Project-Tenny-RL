"""Exact tailnet origins, with a fake upstream and real isolated loopback sockets."""
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import unittest

from tenny.proxy import ConsoleBridge


ORIGIN = 'https://workbench.example.ts.net'


class AllowedOriginTests(unittest.TestCase):
    def setUp(self):
        self.received = []
        received = self.received

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                received.append((self.path, self.headers.get('Origin')))
                self.send_response(200)
                self.send_header('Content-Length', '2')
                self.end_headers()
                self.wfile.write(b'{}')

            do_POST = do_GET

        self.upstream = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()
        self.bridge = ConsoleBridge(f'http://127.0.0.1:{self.upstream.server_port}', allowed_origins=[ORIGIN])

    def tearDown(self):
        self.bridge.close()
        self.upstream.shutdown()
        self.upstream.server_close()

    def request(self, host, origin=None, *, method='GET', path='/state'):
        connection = HTTPConnection('127.0.0.1', self.bridge.server.server_port, timeout=3)
        headers = {'Host': host}
        if origin is not None:
            headers['Origin'] = origin
        if method == 'POST':
            headers['Content-Type'] = 'application/json'
        try:
            connection.request(method, path, body='{}' if method == 'POST' else None, headers=headers)
            response = connection.getresponse()
            response.read()
            return response.status
        finally:
            connection.close()

    def test_public_host_and_rewritten_loopback_accept_only_registered_origin(self):
        self.assertEqual(self.request('workbench.example.ts.net', ORIGIN, method='POST', path='/control'), 200)
        self.assertEqual(self.request('127.0.0.1:8097', ORIGIN, method='POST', path='/control'), 200)
        self.assertEqual(self.request('127.0.0.1:8097', 'http://127.0.0.1:8097'), 200)
        self.assertTrue(all(origin is None for _, origin in self.received))

    def test_foreign_origins_scheme_confusion_and_unregistered_hosts_are_rejected(self):
        for origin in ('https://evil.example', 'http://workbench.example.ts.net', 'null'):
            self.assertEqual(self.request('workbench.example.ts.net', origin), 403)
        self.assertEqual(self.request('workbench.example.ts.net.evil.example', ORIGIN), 400)
        self.assertEqual(self.request('evil.example', ORIGIN), 400)
        self.assertEqual(self.received, [])

    def test_routes_and_read_only_contract_still_apply(self):
        self.assertEqual(self.request('workbench.example.ts.net', ORIGIN, path='/api/workbench/v1/experiments', method='POST'), 405)
        self.assertEqual(self.request('workbench.example.ts.net', ORIGIN, path='http://evil.example/state'), 404)
        self.assertEqual(self.received, [])

    def test_invalid_origins_fail_before_starting_a_listener(self):
        for origin in ('*', 'https://*.example', 'https://user:pass@example', 'https://example/',
                       'https://example?query', 'https://example#fragment', 'ftp://example', 'https://example:99999', None):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                ConsoleBridge('http://127.0.0.1:1', allowed_origins=[origin])


if __name__ == '__main__':
    unittest.main()

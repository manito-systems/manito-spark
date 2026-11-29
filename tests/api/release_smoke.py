"""Loopback-only API smoke test with no model, engine process or GPU."""

import json
from pathlib import Path
import sys
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import manito_api as api


class ToyVocabulary:
    n_tokens = 256

    def token_id(self, _):
        return 0

    def is_control(self, _):
        return False

    def tokenize(self, text, special=True):
        return list(text.encode("utf-8"))


class ReleaseSmoke(unittest.TestCase):
    def test_routes_without_engine(self):
        s = api.ApiServer(api.Config(host="127.0.0.1", port=0, quiet=True), ToyVocabulary())
        s.app.engine.alive = lambda: True
        worker = threading.Thread(target=s.serve_forever, daemon=True)
        worker.start()
        opener = build_opener(ProxyHandler({}))
        base = "http://127.0.0.1:" + str(s.httpd.server_port)
        try:
            with opener.open(base + "/health", timeout=3) as r:
                self.assertEqual(json.load(r)["status"], "ok")
            with opener.open(base + "/v1/models", timeout=3) as r:
                self.assertEqual(json.load(r)["data"][0]["id"], s.app.cfg.model_name)
            req = Request(base + "/tokenize", b'{"content":"Spark"}', method="POST",
                          headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=3) as r:
                self.assertEqual(json.load(r)["tokens"], list(b"Spark"))
            with self.assertRaises(HTTPError) as error:
                opener.open(base + "/test-route-not-found", timeout=3)
            self.assertEqual(error.exception.code, 404)
            error.exception.close()
            # requests from other web origins and to other host names are refused
            for path, data, headers in (("/health", None, {"Host": "example.com"}),
                                        ("/health", None, {"Origin": "https://example.com"}),
                                        ("/health", None, {"Origin": "null"}),
                                        ("/tokenize", b'{"content":"Spark"}', {"Content-Type": "text/plain", "Origin": "https://example.com"})):
                with self.assertRaises(HTTPError) as error:
                    opener.open(Request(base + path, data, headers=headers), timeout=3)
                self.assertEqual(error.exception.code, 403)
                error.exception.close()
            with opener.open(Request(base + "/health", headers={"Origin": base, "Host": "localhost"}), timeout=3) as r:
                self.assertEqual(json.load(r)["status"], "ok")
        finally:
            s.shutdown()
            worker.join(timeout=3)


if __name__ == "__main__":
    unittest.main()

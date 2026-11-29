#!/usr/bin/env python3
"""CPU mock of the engine's request protocol for the API tests (no model, no GPU). A fuller version of
tests/serve/mock_serve.py: it follows the rules of the real service as they are written in
engine/serve/gen_service.py and kernels/serve.loom and exercised by tools/serve_test.py:

  POST /v1/embeddings {"model":"manito","input":[[max_new, flags, epoch_blocks, fixed_blocks, id0, ...]],"encoding_format":"base64"}
  -> data[0].embedding: base64 little-endian float32 [emitted, windows, hist0..3, stop reason, inactive, tokens...]
  * exactly one row; 1..max_prompt token ids; 1 <= max_new <= max_output; flags 0..15; anything else: HTTP 400
  * flags 2 (continue): only if the previous request stopped at its budget (reason 1): the budget grows by max_new
    and generation goes on; the answer holds ALL tokens of the request so far. After an end token or the context
    limit a continue request changes nothing and returns the same tokens and reason again.
  * prompt cache: the state survives a request. A new request whose ids START WITH the whole kept context (prompt
    + everything generated) continues from it (only the new ids are "processed"); a shorter or different request,
    or flags 8, starts from scratch. `log` records which happened and how many tokens were reused.
  * stop reasons: 1 budget, 2 end token (the end token is the last token returned), 3 context limit
    (a window runs only while position + 8 <= capacity)
  * one request at a time; a second request arriving meanwhile is served after it, and `overlaps` counts how often
    that happened (the API server must never let it happen)

What it generates: the next entry of `outputs` (a list of token ids, set by the test: real ids of a text, usually
ending with the end token) for every NEW request; when the list is used up, filler tokens until the budget ends.

In a test:   m = MockEngine(8814); m.start(); m.outputs.append(ids); ...; m.stop()
Stand-alone: python3 -I tests/api/mock_engine.py 8814 [capacity] [max_prompt]   (Ctrl+C stops it)
"""
import base64, json, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np

END_TOKENS = (248046, 248044)   # <|im_end|>, <|endoftext|>
FILLER = [1590, 198, 262, 460, 830, 478, 220, 16]   # ordinary text tokens ("    return x + 1" pieces)


class MockEngine:
    def __init__(self, port, capacity=4096, max_prompt=3584, max_output=4096, token_seconds=0.0, prompt_token_seconds=0.0):
        self.port, self.capacity, self.max_prompt, self.max_output = port, capacity, max_prompt, max_output
        self.token_seconds, self.prompt_token_seconds = token_seconds, prompt_token_seconds
        self.outputs = []          # scripted generations for the next new requests
        self.default_output = None # generated when `outputs` is empty (None: filler tokens until the budget ends)
        self.log = []              # one dict per request
        self.fail_next = 0         # answer the next N requests with HTTP 500
        self.garbage_next = 0      # answer the next N requests with a body that is not the protocol
        self.overlaps = 0
        self.context, self.sealed = [], False      # what the "device" holds
        self.req = None            # state of the last request
        self._busy = threading.Lock(); self._active = 0; self._count = threading.Lock()
        self.httpd = None

    # ---- protocol
    def handle(self, body):
        try:
            rows = body["input"]
            assert isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], list) and all(isinstance(x, int) and not isinstance(x, bool) for x in rows[0])
            row = rows[0]; max_new, flags, epoch, fixed = row[:4]; ids = row[4:]
            assert 1 <= len(ids) <= self.max_prompt and 1 <= max_new <= self.max_output and 0 <= flags < 16 and 0 <= epoch <= 256 and fixed >= 0
            assert all(0 <= t < 248320 for t in ids)
        except Exception:  # noqa: BLE001
            self.log.append(dict(rejected=True, row=body.get("input") if isinstance(body, dict) else None))
            return 400, {"error": {"message": f"manito: send one input row [max_new_tokens, flags, epoch_blocks, fixed_blocks, token ids...] with 1..{self.max_prompt} token ids"}}
        entry = dict(rejected=False, max_new=max_new, flags=flags, ids=list(ids) if not flags & 2 else None, started=time.time())
        if flags & 2:
            r = self.req
            entry.update(kind="continue", valid=bool(r and r["reason"] == 1))
            if r is None: r = self.req = dict(L=1, out=[], reason=2, budget=0, stream=[])
            if r["reason"] == 1: r["budget"] = len(r["out"]) + max_new; r["reason"] = 0
        else:
            P = len(self.context) - 1
            match = not flags & 8 and self.sealed and P >= 0 and len(ids) - 1 >= P and ids[:P + 1] == self.context
            entry.update(kind="new", cache_hit=bool(match), reused=P if match else 0, processed=len(ids) - (P if match else 0))
            time.sleep(self.prompt_token_seconds * entry["processed"])
            self.context, self.sealed = list(ids), False
            r = self.req = dict(L=len(ids), out=[], reason=0, budget=max_new, stream=self.outputs.pop(0) if self.outputs else list(self.default_output or []))
        before = len(r["out"])
        while r["reason"] == 0:
            if r["L"] - 1 + len(r["out"]) + 8 > self.capacity: r["reason"] = 3; break
            n = len(r["out"]); t = r["stream"][n] if n < len(r["stream"]) else FILLER[n % len(FILLER)]
            r["out"].append(t); self.context.append(t)
            if self.token_seconds: time.sleep(self.token_seconds)
            if t in END_TOKENS: r["reason"] = 2
            elif len(r["out"]) >= r["budget"] or len(r["out"]) >= self.max_output: r["reason"] = 1
        self.sealed = True
        entry.update(emitted=len(r["out"]), new_tokens=len(r["out"]) - before, reason=r["reason"], ended=time.time()); self.log.append(entry)
        n = len(r["out"]); x = np.zeros(8 + self.max_output, "<f4")
        x[0], x[1], x[2], x[6] = n, n, n, r["reason"]; x[8:8 + n] = r["out"]
        return 200, {"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": base64.b64encode(x.tobytes()).decode()}], "model": "manito"}

    # ---- HTTP
    def start(self):
        mock = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a): pass

            def _send(self, code, obj):
                data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
                self.send_response(code); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)

            def do_GET(self):
                self._send(200, {"object": "list", "data": [{"id": "manito", "object": "model"}]}) if self.path.startswith("/v1/models") else self._send(404, {"error": "not found"})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("content-length", 0)))
                with mock._count:
                    mock._active += 1
                    if mock._active > 1: mock.overlaps += 1
                try:
                    with mock._busy:
                        if mock.fail_next: mock.fail_next -= 1; self._send(500, {"error": {"message": "mock failure"}}); return
                        if mock.garbage_next: mock.garbage_next -= 1; self._send(200, b'{"data": [{"embedding": "not base64 !!"}]}'); return
                        try: body = json.loads(raw)
                        except ValueError: self._send(400, {"error": {"message": "bad json"}}); return
                        code, obj = mock.handle(body)
                        try: self._send(code, obj)
                        except OSError: pass
                finally:
                    with mock._count: mock._active -= 1

        ThreadingHTTPServer.allow_reuse_address = True
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), H); self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def stop(self):
        if self.httpd: self.httpd.shutdown(); self.httpd.server_close(); self.httpd = None

    def new_requests(self):
        return [e for e in self.log if not e["rejected"] and e["kind"] == "new"]


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8814
    assert 8813 <= port <= 8829, "test servers use ports 8813-8829 only"
    m = MockEngine(port, capacity=int(sys.argv[2]) if len(sys.argv) > 2 else 4096, max_prompt=int(sys.argv[3]) if len(sys.argv) > 3 else 3584).start()
    try:   # a readable default answer, if the real vocabulary can be loaded (CPU only)
        import os
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "server"))
        import manito_vocab
        m.default_output = manito_vocab.Vocab().tokenize("가짜 엔진이라 생각은 없습니다.\n</think>\n\n안녕하세요! 저는 시험용 가짜 엔진입니다. 🙂", special=True) + [END_TOKENS[0]]
    except Exception as e:  # noqa: BLE001
        print(f"(no vocabulary: answers are filler tokens) {e}")
    print(f"mock engine on 127.0.0.1:{port} (context {m.capacity}, prompt up to {m.max_prompt}); Ctrl+C stops it", flush=True)
    try:
        while True: time.sleep(3600)
    except KeyboardInterrupt:
        m.stop()

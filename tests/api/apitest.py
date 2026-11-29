"""Shared helpers of the API tests (tests/api/test_*.py): import path, check counting, the shared vocabulary,
and starting/stopping the mock engine and the API server INSIDE the test process (threads; ports 8813-8829 only).
Nothing here starts loom-serve or llama-server, and nothing is stopped by PID or name."""
import json, os, sys, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "server")); sys.path.insert(0, HERE)

checks = []

def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail and not ok else "")); sys.stdout.flush()
    return bool(ok)

def eq(name, got, want):
    return check(name, got == want, f"got {got!r:.700}, want {want!r:.700}")

def finish(title):
    bad = [c for c in checks if not c[1]]
    print(f"\n{title}: {len(checks) - len(bad)} of {len(checks)} checks passed" + ("" if not bad else "; FAILED: " + "; ".join(c[0] for c in bad)))
    sys.exit(1 if bad else 0)

_vocab = None

def vocab():
    global _vocab
    if _vocab is None:
        import manito_vocab
        _vocab = manito_vocab.Vocab()
    return _vocab

def http(method, url, body=None, timeout=60, headers=None):
    """-> (status, headers dict, parsed JSON or text). Never raises on HTTP error codes."""
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: status, hdr, raw = r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        status, hdr, raw = e.code, dict(e.headers), e.read()
    text = raw.decode("utf-8", "replace")
    try: return status, {k.lower(): v for k, v in hdr.items()}, json.loads(text)
    except ValueError: return status, {k.lower(): v for k, v in hdr.items()}, text

def sse(url, body, timeout=60, on_event=None):
    """POST with stream:true -> (status, headers, list of parsed data events; the text "[DONE]" is kept as a string)."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    events = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            hdr = {k.lower(): v for k, v in r.headers.items()}
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"): continue
                data = line[5:].strip()
                events.append(data if data == "[DONE]" else json.loads(data))
                if on_event and on_event(events[-1]) is False: break
            return r.status, hdr, events
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, [json.loads(e.read().decode())]

def assemble(events):
    """What a client (the coder's http_chat_stream) builds from the stream: content, reasoning, tool calls, finish reason."""
    content, reasoning, calls, finish_reason, last = [], [], {}, None, {}
    for ev in events:
        if not isinstance(ev, dict): continue
        last = ev if ev.get("choices") or ev.get("usage") else last
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("reasoning_content"): reasoning.append(d["reasoning_content"])
            if d.get("content"): content.append(d["content"])
            for tc in d.get("tool_calls") or []:
                c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                c["id"] = tc.get("id") or c["id"]; f = tc.get("function") or {}
                c["name"] += f.get("name") or ""; c["arguments"] += f.get("arguments") or ""
            if ch.get("finish_reason"): finish_reason = ch["finish_reason"]
    return {"content": "".join(content), "reasoning": "".join(reasoning), "tool_calls": [calls[i] for i in sorted(calls)], "finish_reason": finish_reason,
            "usage": next((e["usage"] for e in reversed(events) if isinstance(e, dict) and e.get("usage")), None),
            "timings": next((e["timings"] for e in reversed(events) if isinstance(e, dict) and e.get("timings")), None)}


class Stack:
    """A mock engine and an API server in this process. Use as a context manager; both are shut down through their own objects."""

    def __init__(self, engine_port=8814, api_port=8813, capacity=4096, max_prompt=3584, max_output=4096, start_engine=True, **api_options):
        import manito_api, mock_engine
        self.engine_port, self.api_port = engine_port, api_port
        self.mock = mock_engine.MockEngine(engine_port, capacity=capacity, max_prompt=max_prompt, max_output=max_output)
        if start_engine: self.mock.start()
        self.started_engine = start_engine
        api_options.setdefault("quiet", True)
        cfg = manito_api.Config(engine_url=f"http://127.0.0.1:{engine_port}", host="127.0.0.1", port=api_port, context=capacity, max_prompt=max_prompt,
                                max_output=max_output, end_tokens=list(mock_engine.END_TOKENS), **api_options)
        self.api = manito_api.ApiServer(cfg, vocab())
        self.thread = threading.Thread(target=self.api.serve_forever, daemon=True); self.thread.start()
        self.url = f"http://127.0.0.1:{api_port}"
        for _ in range(100):
            try:
                urllib.request.urlopen(self.url + "/props", timeout=2).read(); break
            except Exception: time.sleep(0.05)  # noqa: BLE001

    def __enter__(self): return self

    def __exit__(self, *exc):
        self.api.shutdown()
        if self.started_engine: self.mock.stop()

    def script(self, text=None, tokens=None, end=True):
        """The next NEW engine request generates this text (tokenized with the real vocabulary), then the end token."""
        import mock_engine
        ids = list(tokens) if tokens is not None else vocab().tokenize(text, special=True)
        self.mock.outputs.append(ids + ([mock_engine.END_TOKENS[0]] if end else []))
        return ids

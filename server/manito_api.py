#!/usr/bin/env python3
"""MANITO engine: local OpenAI-compatible API in front of the engine's own request protocol.

    client (MANITO Coder, curl, ...)  --HTTP/JSON, server-sent events-->  this server  --token rows-->  loom-serve (engine)

The engine only understands rows of token ids (POST /v1/embeddings, see engine/serve/gen_service.py) and answers
with the generated ids when a request ENDS. This server does everything around it, on the CPU:
  * text <-> tokens with the model's real vocabulary (server/manito_vocab.py: libllama, vocabulary only, no GPU)
  * chat messages and tool definitions -> prompt, model output -> reasoning / text / tool calls
    (server/manito_template.py: this model's chat template, checked against llama.cpp's own rendering)
  * streaming: a first request with a small token budget, then CONTINUE requests (flags 2) with growing budgets;
    each piece is sent on as server-sent events. Stop strings, max_tokens, a closed connection simply end the loop
    (the engine is idle between pieces; there is nothing to cancel)
  * multi-turn: the exact token list of the last conversation (prompt + generated) is kept; when the next request
    continues that conversation its row starts with exactly those tokens, so the engine's prompt cache only
    processes what is new
  * one request at a time (the engine has a single slot): further requests wait in line
  * limits and errors as JSON with HTTP codes; bad input never stops the server

Endpoints: POST /v1/chat/completions, POST /v1/completions, GET /v1/models, GET /health, and for looking inside:
GET /props, POST /tokenize, POST /detokenize, POST /apply-template. (/chat/completions etc. without /v1 also work.)

Start by hand (never as a service; the engine must already be running on --engine-url):
    python3 -I server/manito_api.py --package build/serve/best_c16k --engine-url http://127.0.0.1:8092 --port 8813
Stop: Ctrl+C in that terminal.          All options: --help. Details in docs/coder-api.md.
"""
import argparse, base64, dataclasses, hashlib, json, os, random, select, socket, string, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I does not add the script's folder
import manito_template as T   # noqa: E402
import manito_vocab           # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# What the engine can do today. `build_engine_row` is the only place that turns a request into an engine row;
# when the engine learns sampling, set "sampling" and extend the row there.
ENGINE_CAPS = {"sampling": False,    # greedy only
               "cancel": False}      # a running request cannot be stopped; pieces are kept short instead

# Control tokens that are part of the answer's text (llama-server calls them preserved tokens); every other
# control token the model emits is left out of the text.
PRESERVED = ("<think>", "</think>", "<tool_call>", "</tool_call>")
SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "seed", "repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty", "typical_p", "top_n_sigma")
MAX_BODY = 64 << 20


@dataclasses.dataclass
class Config:
    engine_url: str = "http://127.0.0.1:8092"
    host: str = "127.0.0.1"
    port: int = 8813
    context: int = 4096               # tokens the engine's context holds (manifest: cache_capacity)
    max_prompt: int = 3584            # most token ids one request row may carry (manifest: max_prompt)
    max_output: int = 4096            # most tokens one request (with its continuations) may generate (manifest: max_output)
    end_tokens: list = dataclasses.field(default_factory=lambda: [248046, 248044])
    model_name: str = "manito-qwen3.8-27b"
    chunk_tokens: tuple = (16, 32, 64)   # streaming: token budget of the first engine request, of the next ...; the last value repeats
    chunk_tokens_plain: int = 256        # not streaming: budget per engine request
    engine_timeout: float = 900.0        # seconds to wait for one engine request
    queue_timeout: float = 600.0         # seconds a request may wait in line for the single slot
    sampling: str = "fallback"           # the engine is greedy: "fallback" = answer greedily and say so, "refuse" = HTTP 400
    reserve_tokens: int = 2048        # CONTEXT SAFETY NET: a chat prompt may use at most context - this (room left to answer) ...
    trim_slack: int = 2048            # ... and when old messages have to be shortened, shorten this much further (fewer changes later)
    trim: bool = True                 # off: a conversation that does not fit is refused with 400 (as llama-server does)
    reuse: str = "exact"                 # "exact": a continued conversation re-sends the kept tokens; "render": always render from the messages
    speculation: bool = True             # False: engine flag 1 (no MTP speculation)
    prompt_cache: bool = True            # False: engine flag 8 (never continue from the kept state)
    quiet: bool = False
    package: str = ""
    ckpt_slots: int = 0                  # PREFIX CHECKPOINTS (manifest: ckpt_slots; kernels/ckpt.loom): slots on the device, 0 = the package has none
    ckpt_end_margin: int = 8             # the device takes the "prompt end" checkpoint this many tokens before the last prompt token
    ckpt: bool = True                    # False: the package's slots are not used (no save directives, old behaviour after a stopped answer)
    dims: int = 0                        # F32 values of an engine answer (manifest: dims); the checkpoint report sits in its last 12


TRACE_FILE = os.environ.get("MANITO_TRACE_FILE", "")     # bottleneck map: per-request timing lines (off unless set)
RECORD_FILE = os.environ.get("MANITO_RECORD_FILE", "")   # reuse analysis and replay benchmark: per chat request the messages, the prompt ids and the generated ids (off unless set)


class ApiError(Exception):
    def __init__(self, status, message, kind="invalid_request_error", **extra):
        super().__init__(message); self.status, self.message, self.kind, self.extra = status, message, kind, extra

    def body(self):
        return {"error": {"code": self.status, "message": self.message, "type": self.kind, **self.extra}}


def checkpoint_flags(directive):
    """Request flag bits that tell the device where to save (kernels/ckpt.loom manito_ckpt_plan_end, manito_ckpt_plan_at).
    directive: {"end": slot or None, "mid": (slot, position) or None}."""
    if not directive: return 0
    bits = 0
    if directive.get("end") is not None: bits |= 16 | ((int(directive["end"]) & 7) << 5)
    if directive.get("mid") is not None:
        slot, position = directive["mid"]
        if 1 <= int(position) <= 65535: bits |= 256 | ((int(slot) & 7) << 9) | (int(position) << 12)
    if bits and directive.get("coarse"): bits |= 1 << 28     # only boundaries of the largest prompt pass (128 tokens): restore = from token 0, bit for bit
    return bits


def plan_checkpoints(k, margin, ids, how, msgs, prev_msgs, tools, opt, tokenize, reuse="exact"):
    """Where the device should save checkpoints while it processes this prompt (engine/gen_serve.py --ckpt-slots k).
    Returns (directive for checkpoint_flags, rewrite frontier or None).  Only WHERE to save is decided here; whether a
    slot may be used is decided on the device, token by token (kernels/ckpt.loom).

    Two positions are worth keeping, both set by requests whose prompt was rendered from the messages (the first
    request, and every request after the client or this server rewrote old messages - the requests that restart
    prompt processing):
      frontier  the client rewrote messages in the middle (the Coder's compaction: old tool results become one
                line): the position right after the LAST rewritten message. Such a client works from old to new, so
                its next rewrite starts behind that position, and the prompt will still be identical up to there.
      render    the end of this rendered prompt: the next rendering has the same tokens up to there (the answers
                that follow are kept as generated, with their reasoning, and are rendered differently later).
    and with a third slot the end of every prompt that continues the kept tokens (a stopped answer continues there).
      one slot     slot 0 = frontier when this request has one, else render
      two slots    slot 0 = frontier, slot 1 = render
      three, more  slot 0 = end of every kept prompt, slot 1 = frontier, slot 2 = render
    With reuse="render" (every request rendered from the messages, so the NEXT request starts again from the end of
    this prompt) one slot always keeps render: a frontier in the only slot would make the request after a
    compaction go back to the frontier and process the whole conversation a second time (T2, 2026-11-21: about
    97,000 tokens / 155 s at 128K), while render loses at most the frontier's head start at the NEXT compaction
    (the frontier is about 2,000 tokens in; and the next request without a frontier overwrites the slot anyway).
    The frontier is still returned (for the trace).  Two or more slots: unchanged.
    The two anchors of a rendered prompt are taken on 128-token pass boundaries only ("coarse": at most 127 tokens
    before the wanted position): a restart there is bit-identical to processing the next rendered prompt from
    token 0 (kernels/ckpt.loom).  The end of a kept prompt is taken as close as the passes allow."""
    d = {"end": 0 if k >= 3 and how != "rendered" else None, "mid": None, "coarse": how == "rendered"}
    frontier = None
    if how == "rendered":
        if msgs is not None and prev_msgs:
            n = min(len(prev_msgs), len(msgs))
            changed = [j for j in range(n) if msgs[j] != prev_msgs[j]]
            if changed and changed[-1] + 1 < len(msgs):
                try:
                    head = T.render(msgs[:changed[-1] + 1], tools, add_generation_prompt=False, **opt); full = T.render(msgs, tools, **opt)
                    same = next((i for i, (u, v) in enumerate(zip(head, full)) if u != v), min(len(head), len(full)))
                    head_ids = tokenize(full[:same])
                    frontier = next((i for i, (u, v) in enumerate(zip(head_ids, ids)) if u != v), min(len(head_ids), len(ids))) - 2
                except T.TemplateError: frontier = None
        if frontier is not None and frontier < 256: frontier = None
        f_slot, r_slot = (0, 0) if k == 1 else (0, 1) if k == 2 else (1, 2)
        keep_frontier = frontier is not None and not (k == 1 and reuse == "render")
        if keep_frontier: d["mid"] = (f_slot, frontier)
        if k >= 2 or not keep_frontier: d["end"] = r_slot
    return d, frontier


def build_engine_row(prompt_ids, max_new, *, continue_previous=False, sampling=None, speculation=True, prompt_cache=True, caps=ENGINE_CAPS, checkpoints=None):
    """One engine request row [max_new, flags, epoch_blocks, fixed_blocks, ids...] and the sampling mode it will run with.

    flags: 1 = no speculation, 2 = continue the previous request with a new budget (the row then carries no prompt,
    only a placeholder id), 8 = do not use the prompt cache. epoch_blocks and fixed_blocks stay 0 (engine defaults).
    `sampling` is the dict of sampling_request(): the engine is greedy today, so a request that asks for sampling
    runs greedily and the returned mode says "greedy-fallback". THIS is where real sampling gets connected."""
    wanted = bool(sampling and sampling.get("wanted"))
    mode = "greedy-fallback" if wanted else "greedy"
    word2 = word3 = 0
    temperature = float(sampling.get("temperature") or 0.0) if sampling else 0.0
    if wanted and caps.get("sampling") and temperature > 0:
        # Engine packages built with --sampling (kernels/sample.loom): header word 2 = temperature x 1000 | top_k << 16,
        # word 3 = top_p x 1000 | seed << 10. The draw of a token is fixed by (seed, position, token id), so the pieces of
        # one streamed answer and its continuations stay one consistent sampled stream as long as the seed is the same:
        # the seed is chosen once per API request and kept in the sampling dict.
        if "engine_seed" not in sampling:
            seed = sampling.get("seed")
            sampling["engine_seed"] = (int(seed) if seed is not None and int(seed) >= 0 else random.getrandbits(21)) & 0x1FFFFF
        top_k = sampling.get("top_k"); top_p = sampling.get("top_p")
        k = 0 if top_k is None or int(top_k) <= 0 else min(int(top_k), 65535)
        p = 1000 if top_p is None or not 0.0 < float(top_p) < 1.0 else max(1, int(round(float(top_p) * 1000)))
        word2 = min(65535, max(1, int(round(temperature * 1000)))) | (k << 16)
        word3 = p | (sampling["engine_seed"] << 10)
        ignored = [f for f in ("min_p", "repeat_penalty", "presence_penalty", "frequency_penalty", "typical_p", "top_n_sigma") if sampling.get(f) not in (None, 0, 0.0, 1, 1.0)]
        mode = "sampled" + ("; ignored: " + ",".join(ignored) if ignored else "")
    flags = (0 if speculation else 1) | (2 if continue_previous else 0) | (0 if prompt_cache else 8) | (0 if continue_previous else checkpoint_flags(checkpoints))
    row = [int(max_new), flags, word2, word3] + ([0] if continue_previous else [int(t) for t in prompt_ids])
    return row, mode


def sampling_request(body):
    """The sampling fields of a request. "wanted" is true when greedy decoding would not honour them:
    temperature above 0, or a repetition/presence/frequency penalty that changes the choice."""
    s = {}
    for k in SAMPLING_FIELDS:
        if body.get(k) is None: continue
        if isinstance(body[k], bool) or not isinstance(body[k], (int, float)): raise ApiError(400, f"'{k}' must be a number")
        s[k] = body[k]
    reasons = []
    if s.get("temperature", 0) > 0: reasons.append("temperature")
    if s.get("repeat_penalty", 1.0) != 1.0: reasons.append("repeat_penalty")
    if s.get("presence_penalty", 0) != 0: reasons.append("presence_penalty")
    if s.get("frequency_penalty", 0) != 0: reasons.append("frequency_penalty")
    s["wanted"], s["because"] = bool(reasons), reasons
    return s


class Engine:
    """HTTP client of the engine and what this server knows about the engine's kept state."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.context = None        # token ids the engine holds (prompt + generated) after the last request; None = unknown
        self._alive = (0.0, False)

    def alive(self, max_age=2.0):
        now = time.time()
        if now - self._alive[0] < max_age: return self._alive[1]
        try:
            with urllib.request.urlopen(self.cfg.engine_url.rstrip("/") + "/v1/models", timeout=2) as r: ok = r.status == 200 and b'"manito"' in r.read(65536)
        except Exception:  # noqa: BLE001
            ok = False
        self._alive = (now, ok)
        return ok

    def run(self, row):
        body = json.dumps({"model": "manito", "input": [row], "encoding_format": "base64"}).encode()
        req = urllib.request.Request(self.cfg.engine_url.rstrip("/") + "/v1/embeddings", body, {"content-type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.engine_timeout) as r: raw = r.read()
        except urllib.error.HTTPError as e:
            self.context = None
            detail = e.read(2000).decode("utf-8", "replace")
            raise ApiError(502, f"the engine rejected the request (HTTP {e.code}): {detail[:500]}", "server_error") from None
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            self.context = None; self._alive = (time.time(), False)
            raise ApiError(503, f"the engine at {self.cfg.engine_url} does not answer ({getattr(e, 'reason', e)}); is loom-serve running?", "unavailable_error") from None
        seconds = time.perf_counter() - t0
        try:
            emb = json.loads(raw)["data"][0]["embedding"]
            x = np.frombuffer(base64.b64decode(emb, validate=True), dtype="<f4") if isinstance(emb, str) else np.asarray(emb, dtype=np.float32)
            n = int(x[0]); reason = int(x[6])
            if x.size < 8 or not np.isfinite(x[:8 + max(n, 0)]).all() or not 0 <= n <= x.size - 8 or reason not in (0, 1, 2, 3): raise ValueError("header out of range")
            tokens = [int(v) for v in x[8:8 + n]]
        except Exception as e:  # noqa: BLE001
            self.context = None
            raise ApiError(502, f"the engine's answer could not be read ({type(e).__name__}: {e})", "server_error") from None
        out = {"tokens": tokens, "reason": reason, "windows": int(x[1]), "seconds": seconds}
        c = self.cfg
        if c.ckpt_slots and c.dims and x.size == c.dims:     # kernels/ckpt.loom manito_ckpt_report: what the device did, not what this server assumes
            tail = [int(v) for v in x[c.dims - 12:c.dims - 4]]
            out["ckpt"] = {"slots": tail[:4][:c.ckpt_slots], "restores": tail[4], "saves": tail[5], "base": tail[6], "mode": tail[7]}
        return out


class Reply:
    """Generated tokens -> text (whole UTF-8 characters only), stop strings, and the parsed message so far."""

    def __init__(self, app, tools=None, thinking=False, parallel=True, tool_choice="auto", stops=(), parse=True):
        self.app, self.tools, self.thinking, self.parallel, self.tool_choice, self.stops, self.do_parse = app, tools, thinking, parallel, tool_choice, tuple(stops), parse
        self.utf8 = manito_vocab.Utf8Stream()
        self.tokens, self.text, self.ended, self.stopped = [], "", False, False

    def feed(self, tokens):
        """Adds newly generated tokens. Returns True when generation is over for this reply (end token or stop string)."""
        data = b""
        for t in tokens:
            self.tokens.append(t)
            if t in self.app.end_tokens: self.ended = True; break
            if t in self.app.hidden_tokens: continue
            data += self.app.vocab.piece(t)
        if self.stopped: return True
        scan_from = max(0, len(self.text) - max((len(s) for s in self.stops), default=0))
        self.text += self.utf8.feed(data)
        if self.ended: self.text += self.utf8.flush()
        hits = [i for i in (self.text.find(s, scan_from) for s in self.stops) if i >= 0]
        if hits: self.text = self.text[:min(hits)]; self.stopped = True
        return self.ended or self.stopped

    def close(self):
        if not self.stopped: self.text += self.utf8.flush()

    def visible(self, final):
        """The text that may be shown now: while more can come, an end that could be the start of a stop string waits."""
        if final or self.stopped or not self.stops: return self.text
        return self.text[:len(self.text) - T._held(self.text, self.stops)]

    def parsed(self, final):
        text = self.visible(final)
        if not self.do_parse: return {"reasoning": "", "content": text, "tool_calls": [], "open_call": False, "in_reasoning": False}
        return T.parse_output(text, self.tools, thinking=self.thinking, final=final, parallel=self.parallel, tool_choice=self.tool_choice)


def _random_id(n):
    return "".join(random.choices(string.ascii_letters + string.digits, k=n))


class App:
    def __init__(self, cfg, vocab):
        self.cfg, self.vocab, self.engine = cfg, vocab, Engine(cfg)
        self.end_tokens = set(cfg.end_tokens)
        keep = {vocab.token_id(t) for t in PRESERVED}
        self.im_end = vocab.token_id("<|im_end|>")
        # control tokens that never belong to the answer's text (<|im_start|>, <|vision_start|>, ...)
        self.hidden_tokens = {t for t in range(vocab.n_tokens) if vocab.is_control(t) and t not in keep}
        self.trim_memo = {}            # context safety net: original message (hash) -> its shortened form
        self.slot = threading.Lock()   # the engine's single slot
        self.waiting = 0
        self.last = None               # the last finished chat: what is needed to continue it with identical tokens
        self.ckpt_on = bool(cfg.ckpt_slots and cfg.ckpt and cfg.prompt_cache)
        self.keep_after_stop = self.ckpt_on and cfg.ckpt_slots >= 3     # only with a slot at the end of every kept prompt (see remember)
        self.prev_msgs = None          # checkpoints: the messages of the previous chat request (to see where a client rewrote history)
        self.ckpt_seen = {}            # checkpoints: the device's latest report
        self.started = time.time()
        self.stats = {"requests": 0, "errors": 0, "generated_tokens": 0, "engine_requests": 0}

    def log(self, text):
        if not self.cfg.quiet: print(time.strftime("%H:%M:%S ") + text, file=sys.stderr, flush=True)

    # ---------------------------------------------------------------- request fields
    def common_fields(self, body):
        if body.get("n") not in (None, 1): raise ApiError(400, "only n = 1 is supported (the engine has one slot)")
        mt = None
        for k in ("max_tokens", "max_completion_tokens", "n_predict"):
            if body.get(k) is not None:
                if isinstance(body[k], bool) or not isinstance(body[k], int): raise ApiError(400, f"'{k}' must be an integer")
                mt = body[k]
        if mt is not None and mt < 0: mt = None    # llama-server: -1 = until the model stops or the context is full
        stop = body.get("stop")
        stops = [] if stop is None else [stop] if isinstance(stop, str) else stop
        if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops): raise ApiError(400, "'stop' must be a string or a list of strings")
        stops = [s for s in stops if s]
        if len(stops) > 16: raise ApiError(400, "at most 16 stop strings")
        stream = body.get("stream", False)
        if not isinstance(stream, bool): raise ApiError(400, "'stream' must be true or false")
        so = body.get("stream_options") or {}
        sampling = sampling_request(body)
        if sampling["wanted"] and not ENGINE_CAPS["sampling"] and self.cfg.sampling == "refuse":
            raise ApiError(400, f"the engine only decodes greedily and this server is set to refuse sampling requests ({', '.join(sampling['because'])}); send temperature 0", "invalid_request_error")
        return {"max_tokens": mt, "stops": stops, "stream": stream, "include_usage": bool(isinstance(so, dict) and so.get("include_usage")), "sampling": sampling}

    def chat_fields(self, body):
        f = self.common_fields(body)
        tools = body.get("tools")
        if tools is not None:
            if not isinstance(tools, list): raise ApiError(400, "'tools' must be an array")
            for t in tools:
                if not (isinstance(t, dict) and isinstance(t.get("function"), dict) and isinstance(t["function"].get("name"), str) and t["function"]["name"]):
                    raise ApiError(400, "every tool needs {\"type\": \"function\", \"function\": {\"name\": ...}}")
        warnings = []
        choice = body.get("tool_choice", "auto")
        if choice not in ("auto", "none"):
            if choice == "required" or isinstance(choice, dict): warnings.append("tool_choice-not-enforced"); choice = "auto"
            else: raise ApiError(400, "'tool_choice' must be \"auto\", \"none\", \"required\" or an object")
        rf = body.get("response_format")
        if rf is not None and not (isinstance(rf, dict) and rf.get("type", "text") == "text"):
            raise ApiError(400, "response_format other than {\"type\": \"text\"} is not supported: the engine cannot constrain its output to a JSON schema")
        for k in ("json_schema", "grammar"):
            if body.get(k): raise ApiError(400, f"'{k}' is not supported: the engine cannot constrain its output")
        if body.get("logprobs"): warnings.append("logprobs-ignored")
        parallel = body.get("parallel_tool_calls", True)
        if not isinstance(parallel, bool): raise ApiError(400, "'parallel_tool_calls' must be true or false")
        if "messages" not in body: raise ApiError(400, "'messages' is required")
        try:
            opt = T.resolve_options(body); msgs = T.normalize_messages(body["messages"])
            add_gen = body.get("add_generation_prompt", True)
            if add_gen is not True: raise ApiError(400, "add_generation_prompt = false (continuing a given assistant message) is not supported")
            T.render(msgs, tools, **opt)   # the template's own checks, before anything waits for the engine
        except T.TemplateError as e:
            raise ApiError(e.status, str(e), "invalid_request_error" if e.status == 400 else "server_error") from None
        f.update(tools=tools or None, tool_choice=choice, parallel=parallel, opt=opt, msgs=msgs, warnings=warnings, no_checkpoint=body.get("manito_no_checkpoint") is True)   # test clients: this request saves no checkpoint (the slots stay as they are)
        return f

    # ---------------------------------------------------------------- context safety net
    def prompt_budget(self):
        """Most tokens a chat prompt should have: the row limit, and the context minus the room kept for the answer
        (never more than an eighth of a small context)."""
        return min(self.cfg.max_prompt, self.cfg.context - min(self.cfg.reserve_tokens, self.cfg.context // 8))

    def fit_messages(self, f):
        """A conversation that no longer fits the engine's context is SHORTENED instead of refused: old, large message
        bodies are replaced by their beginning plus a note, oldest first - tool results, then long tool-call arguments
        (file contents the model wrote), then long texts. Never touched: the first two messages (instructions, first
        request) and the newest ones (six; two if that is not enough). What was shortened once stays shortened in every later request (memo), so the
        prompt keeps the same beginning and the engine's prompt cache still applies.
        Returns (messages, how many are shortened, prompt tokens). The result may still be too long: check_room refuses it."""
        msgs, tools, opt, memo = f["msgs"], f["tools"], f["opt"], self.trim_memo
        if not self.cfg.trim: return msgs, 0, None
        key = lambda m: hashlib.sha1(json.dumps(m, sort_keys=True, ensure_ascii=False).encode()).hexdigest()  # noqa: E731
        keys = [key(m) for m in msgs]
        out = [memo.get(k, m) for k, m in zip(keys, msgs)]
        count = lambda ms: len(self.vocab.tokenize(T.render(ms, tools, **opt), special=True))  # noqa: E731
        budget = self.prompt_budget()
        n = count(out)
        if n > budget:
            target = budget - min(self.cfg.trim_slack, self.cfg.context // 8)
            note = lambda size: f"\n…(서버가 문맥 한계 때문에 줄였습니다: 원래 {size}자. 필요하면 파일을 다시 읽으세요)"  # noqa: E731
            def shorten(m, stage):
                if stage == "tool" and m["role"] == "tool" and len(m["content"]) > 600:
                    return {**m, "content": m["content"][:200] + note(len(m["content"]))}
                if stage == "calls" and m["role"] == "assistant" and any(isinstance(v, str) and len(v) > 600 for _, args in m["tool_calls"] for v in args.values()):
                    return {**m, "tool_calls": [(name, {k: (v[:200] + note(len(v)) if isinstance(v, str) and len(v) > 600 else v) for k, v in args.items()}) for name, args in m["tool_calls"]]}
                if stage == "text" and m["role"] in ("assistant", "user") and (len(m["content"]) > 1500 or m.get("reasoning")):
                    c = m["content"]
                    return {**m, "content": c if len(c) <= 1500 else c[:500] + note(len(c)), "reasoning": ""}
                return None
            done = False
            for recent in (6, 2):                          # first keep the six newest messages whole; if that is not enough, only the two newest
                for stage in ("tool", "calls", "text"):
                    pending = 0
                    for i in range(2, max(2, len(out) - recent)):
                        new = shorten(out[i], stage)
                        if new is None: continue
                        out[i] = new; memo[keys[i]] = new; pending += 1
                        if pending >= 3:                   # re-count now and then (a count is one render + tokenization)
                            pending = 0; n = count(out)
                            if n <= target: done = True; break
                    if not done: n = count(out); done = n <= target
                    if done: break
                if done: break
            if len(memo) > 4000: self.trim_memo = {k: memo[k] for k in keys if k in memo}
        return out, sum(1 for a, b in zip(out, msgs) if a is not b), n

    # ---------------------------------------------------------------- prompt
    def plan_chat_prompt(self, f):
        """Token ids of the prompt. If the request continues the last conversation, the ids start with exactly the
        tokens the engine already holds (kept prompt + what it generated); otherwise they come from the rendered text."""
        msgs, tools, opt = f["msgs"], f["tools"], f["opt"]
        full = T.render(msgs, tools, **opt)
        rendered = self.vocab.tokenize(full, special=True)
        L = self.last
        if self.cfg.reuse != "exact" or L is None or opt["preserve_thinking"] is False: return rendered, "rendered"
        k = len(L["messages"])
        if L["key"] != self._key(tools, opt) or len(msgs) <= k or msgs[:k] != L["messages"]: return rendered, "rendered"
        a = msgs[k]
        if a["role"] != "assistant" or a["content"].strip(T.WS) != L["content"].strip(T.WS) or a["tool_calls"] != L["calls"]: return rendered, "rendered"
        head = T.render(msgs[:k + 1], tools, add_generation_prompt=False, **opt)
        if not (head.endswith("<|im_end|>\n") and full.startswith(head)): return rendered, "rendered"
        closing = "" if L["ended"] == "eos" else ("\n</think>\n\n" if L["in_reasoning"] else "") + "<|im_end|>"
        ids = L["tokens"] + self.vocab.tokenize(closing + "\n" + full[len(head):], special=True)
        budget = self.prompt_budget()
        if len(ids) > budget and len(rendered) <= budget: return rendered, "rendered"   # the kept reasoning no longer leaves room: start over without it
        return ids, "kept"

    def checkpoint_directive(self, ids, how, msgs=None, tools=None, opt=None):
        """This request's save directive and the rewrite frontier it found (plan_checkpoints)."""
        if not self.ckpt_on: return None, None
        return plan_checkpoints(self.cfg.ckpt_slots, self.cfg.ckpt_end_margin, ids, how, msgs, self.prev_msgs, tools, opt, lambda text: self.vocab.tokenize(text, special=True), reuse=self.cfg.reuse)

    @staticmethod
    def _key(tools, opt):
        return json.dumps([tools, opt], sort_keys=True, ensure_ascii=False)

    def check_room(self, n_prompt, max_tokens):
        """Tokens that may be generated after a prompt of n_prompt tokens; raises when the prompt does not fit."""
        c = self.cfg
        if n_prompt < 1: raise ApiError(400, "the prompt is empty")
        if n_prompt > c.max_prompt:
            raise ApiError(400, f"the request is {n_prompt} tokens long, but this engine package accepts at most {c.max_prompt} tokens per request (prompt including the whole conversation so far; context {c.context})",
                           "exceed_context_size_error", n_prompt_tokens=n_prompt, n_ctx=c.context, max_prompt=c.max_prompt)
        room = c.context - n_prompt - 7     # a window runs only while position + 8 <= capacity
        if room < 1:
            raise ApiError(400, f"the request is {n_prompt} tokens long and leaves no room to answer in the engine's context of {c.context} tokens", "exceed_context_size_error", n_prompt_tokens=n_prompt, n_ctx=c.context, max_prompt=c.max_prompt)
        return min(room, c.max_output, max_tokens if max_tokens is not None else c.max_output)

    # ---------------------------------------------------------------- generation
    def generate(self, prompt_ids, limit, budgets, sampling, checkpoints=None):
        """Yields {"new": [token ids], "reason": engine stop reason, "seconds", "first": bool, "cached": int} per engine request.
        The caller stops iterating when it has enough (stop string, client gone). Must run while holding the slot."""
        eng, cfg = self.engine, self.cfg
        known = eng.context
        cached = len(known) - 1 if cfg.prompt_cache and known and len(prompt_ids) >= len(known) and prompt_ids[:len(known)] == known else 0
        # bottleneck map: how many leading tokens of this prompt equal what the engine holds (what a prefix checkpoint could have reused)
        self.last_common = next((i for i, (u, v) in enumerate(zip(prompt_ids, known)) if u != v), min(len(prompt_ids), len(known))) if known else 0
        self.last_known = len(known) if known else 0
        budget_of = lambda i: budgets[min(i, len(budgets) - 1)]  # noqa: E731
        # When this server does not know what the engine holds (just started, or after an engine error), the request
        # must not continue anything: device memory can outlive an engine restart (flag 8 = start at token 0).
        row, mode = build_engine_row(prompt_ids, min(budget_of(0), limit), sampling=sampling, speculation=cfg.speculation, prompt_cache=cfg.prompt_cache and known is not None, checkpoints=checkpoints)
        have, i = [], 0
        while True:
            r = eng.run(row); self.stats["engine_requests"] += 1
            if r["tokens"][:len(have)] != have or (len(r["tokens"]) == len(have) and r["reason"] in (0, 1)):
                eng.context = None
                raise ApiError(502, "the engine's answer does not continue the request (no new tokens, or different earlier tokens)", "server_error")
            new, have = r["tokens"][len(have):], r["tokens"]
            eng.context = list(prompt_ids) + have
            if i == 0 and "ckpt" in r:      # the device says where prompt processing started (0 = from the first token)
                self.ckpt_seen = r["ckpt"]; cached = r["ckpt"]["base"] if r["ckpt"]["mode"] in (1, 2) else 0
                self.stats["ckpt_restores"] = r["ckpt"]["restores"]; self.stats["ckpt_saves"] = r["ckpt"]["saves"]
            done = r["reason"] in (2, 3) or len(have) >= limit
            yield {"new": new, "reason": r["reason"], "seconds": r["seconds"], "windows": r["windows"], "first": i == 0, "cached": cached, "mode": mode, "done": done, "ckpt": r.get("ckpt") if i == 0 else None}
            if done: return
            i += 1
            row, mode = build_engine_row(None, min(budget_of(i), limit - len(have)), continue_previous=True, sampling=sampling, speculation=cfg.speculation, prompt_cache=cfg.prompt_cache)

    @staticmethod
    def timings(n_prompt, cached, pieces):
        """llama-server style timings. The engine reports no split between prompt and generation time, so the prompt
        time is estimated: time of the first piece minus its tokens at the speed of the later pieces."""
        total = sum(s for _, s in pieces); n = sum(k for k, _ in pieces)
        later_n, later_s = sum(k for k, _ in pieces[1:]), sum(s for _, s in pieces[1:])
        known = later_n > 0
        prompt_s = max(0.0, pieces[0][1] - pieces[0][0] * later_s / later_n) if known else 0.0
        gen_s = max(total - prompt_s, 1e-9)
        return {"cache_n": cached, "prompt_n": n_prompt - cached, "prompt_ms": round(prompt_s * 1e3, 3), "prompt_per_second": round((n_prompt - cached) / prompt_s, 2) if prompt_s > 0 else 0.0,   # a number always (llama-server clients round it)
                "predicted_n": n, "predicted_ms": round(gen_s * 1e3, 3), "predicted_per_second": round(n / gen_s, 2) if n else 0.0,
                "total_ms": round(total * 1e3, 3), "first_piece_ms": round(pieces[0][1] * 1e3, 3) if pieces else 0.0, "engine_requests": len(pieces), "prompt_time_estimated": known, "cache_n_inferred": True}

    def remember(self, f, prompt_ids, reply, parsed, finish):
        """After a chat answer: keep what the next turn needs to re-send identical tokens. Only for answers the client
        received whole (ended by the end token, or cut by the token limit); after a stop string the engine holds tokens
        the client never saw, so nothing can be continued."""
        ok = not reply.stopped and ((reply.ended and reply.tokens and reply.tokens[-1] == self.im_end) or (not reply.ended and finish in ("length", "tool_calls")))
        if not ok or self.cfg.reuse != "exact":
            # With a checkpoint at the end of every kept prompt (three slots or more) the older exchange stays: the next
            # request then starts with the same tokens as this prompt (the kept form), and the device restarts at this
            # prompt's end instead of at token 0.  With fewer slots there is no such checkpoint, and the kept form
            # (longer: it carries the reasoning of earlier answers) would only cost more than a fresh rendering.
            if not (self.keep_after_stop and self.cfg.reuse == "exact"): self.last = None
            return
        self.last = {"key": self._key(f["tools"], f["opt"]), "messages": f["msgs"], "content": parsed["content"],
                     "calls": [(c["name"], json.loads(c["arguments"])) for c in parsed["tool_calls"]],
                     "tokens": list(prompt_ids) + list(reply.tokens), "ended": "eos" if reply.ended else "length", "in_reasoning": parsed["in_reasoning"]}


def client_gone(sock):
    """True when the client closed its side of the connection (checked between engine requests)."""
    try:
        if not select.select([sock], [], [], 0)[0]: return False
        return sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except (BlockingIOError, InterruptedError): return False
    except (OSError, ValueError): return True


def make_handler(app):
    cfg = app.cfg

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "manito-api/0.1"

        def log_message(self, *a): pass

        def send_error(self, code, message=None, explain=None):
            """Errors the HTTP library itself finds (a request line that is not HTTP, a header that is too long): JSON like every other error."""
            if getattr(self, "request_version", "HTTP/0.9") == "HTTP/0.9": self.request_version = "HTTP/1.1"
            try: self.send_json(code, {"error": {"code": code, "message": message or "bad request", "type": "invalid_request_error" if code < 500 else "server_error"}})
            except OSError: pass

        # ------------------------------------------------------------ plumbing
        def send_json(self, status, obj, headers=None):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(data))); self.send_header("Connection", "close")
            for k, v in (headers or {}).items(): self.send_header(k, v)
            self.end_headers(); self.wfile.write(data); self.close_connection = True

        def fail(self, e):
            app.stats["errors"] += 1
            app.log(f"{self.command} {self.path} -> {e.status} {e.message[:200]}")
            if getattr(self, "streaming", False):   # the event stream has begun: the error travels inside it, as llama-server does
                self.event(e.body()); return
            self.send_json(e.status, e.body())

        def read_body(self):
            self._t_body = time.time()      # the request line and headers have arrived (bottleneck map: start of this request)
            try: n = int(self.headers.get("Content-Length", ""))
            except ValueError: raise ApiError(411, "Content-Length is required") from None
            if n < 0 or n > MAX_BODY: raise ApiError(413, f"request body too large (limit {MAX_BODY >> 20} MiB)")
            raw = self.rfile.read(n)
            if len(raw) != n: raise ApiError(400, "request body shorter than its Content-Length")
            try: body = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as e: raise ApiError(400, f"the request body is not valid JSON: {e}") from None
            if not isinstance(body, dict): raise ApiError(400, "the request body must be a JSON object")
            return body

        def check_local(self):
            """Serve only requests addressed to this machine by name (a page that rebinds its own domain name to
            127.0.0.1 sends that name as Host) and not sent by a web page of another origin (a cross-site request
            carries that page's Origin). curl and the OpenAI client libraries send neither."""
            from urllib.parse import urlsplit
            def local(url):
                try: return urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1")
                except ValueError: return False
            host, origin = self.headers.get("Host"), self.headers.get("Origin")
            if host is not None and not local("//" + host.strip()): raise ApiError(403, "requests must be addressed to 127.0.0.1 or localhost")
            if origin is not None and not local(origin.strip()): raise ApiError(403, "requests from web pages of other origins are refused")

        def guarded(self, fn):
            try: self.check_local(); fn()
            except ApiError as e:
                try: self.fail(e)
                except OSError: pass
            except (BrokenPipeError, ConnectionResetError): pass
            except Exception as e:  # noqa: BLE001  - never let a request take the server down
                import traceback
                app.log("internal error:\n" + traceback.format_exc())
                try: self.fail(ApiError(500, f"internal error: {type(e).__name__}: {e}", "server_error"))
                except OSError: pass

        def start_events(self, headers):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8"); self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close")
            for k, v in headers.items(): self.send_header(k, v)
            self.end_headers(); self.streaming = True; self.close_connection = True

        def event(self, obj):
            self.wfile.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode("utf-8")) + b"\n\n"); self.wfile.flush()

        def take_slot(self):
            app.waiting += 1
            try:
                if not app.slot.acquire(timeout=cfg.queue_timeout):
                    raise ApiError(503, f"the engine is busy with another request (waited {cfg.queue_timeout:.0f} s in line)", "unavailable_error")
            finally: app.waiting -= 1

        # ------------------------------------------------------------ routes
        def do_GET(self): self.guarded(self.route_get)
        def do_POST(self): self.guarded(self.route_post)
        def do_PUT(self): self.guarded(self.not_allowed)
        def do_DELETE(self): self.guarded(self.not_allowed)
        def do_PATCH(self): self.guarded(self.not_allowed)
        def do_HEAD(self): self.guarded(self.not_allowed)

        def do_OPTIONS(self):
            self.send_response(204); self.send_header("Allow", "GET, POST, OPTIONS"); self.send_header("Content-Length", "0"); self.send_header("Connection", "close"); self.end_headers(); self.close_connection = True

        def not_allowed(self):
            raise ApiError(405, f"{self.command} is not supported", "invalid_request_error")

        def engine_ready(self):
            """While a request is running the engine is certainly there (and is not asked again: it has one slot)."""
            return app.slot.locked() or app.engine.alive()

        def route_get(self):
            path = self.path.split("?")[0].rstrip("/") or "/"
            if path in ("/health", "/v1/health"):
                if not self.engine_ready(): raise ApiError(503, f"the engine at {cfg.engine_url} does not answer", "unavailable_error")
                self.send_json(200, {"status": "ok", "busy": app.slot.locked(), "waiting": app.waiting})
            elif path in ("/v1/models", "/models"):
                if not self.engine_ready(): raise ApiError(503, f"the engine at {cfg.engine_url} does not answer", "unavailable_error")
                self.send_json(200, {"object": "list", "data": [{"id": cfg.model_name, "object": "model", "created": int(app.started), "owned_by": "manito-engine",
                                                               "meta": {"n_ctx": cfg.context, "max_prompt": cfg.max_prompt, "max_output": cfg.max_output, "n_vocab": app.vocab.n_tokens}}]})
            elif path == "/props":
                self.send_json(200, {"model": cfg.model_name, "model_path": app.vocab.gguf, "engine_url": cfg.engine_url, "package": cfg.package, "n_ctx": cfg.context, "max_prompt": cfg.max_prompt,
                                     "max_output": cfg.max_output, "default_generation_settings": {"n_ctx": cfg.context}, "total_slots": 1, "engine_caps": ENGINE_CAPS, "sampling_policy": cfg.sampling,
                                     "reuse": cfg.reuse, "checkpoints": {"slots": cfg.ckpt_slots, "on": app.ckpt_on, "device": app.ckpt_seen}, "chunk_tokens": list(cfg.chunk_tokens), "chat_template": app.vocab.chat_template(), "stats": app.stats, "engine_ready": self.engine_ready()})
            elif path == "/":
                self.send_json(200, {"name": "manito-api", "endpoints": ["POST /v1/chat/completions", "POST /v1/completions", "GET /v1/models", "GET /health", "GET /props", "POST /tokenize", "POST /detokenize", "POST /apply-template"]})
            else:
                raise ApiError(404, f"no such endpoint: GET {path}", "not_found_error")

        def route_post(self):
            path = self.path.split("?")[0].rstrip("/")
            routes = {"/v1/chat/completions": self.chat, "/chat/completions": self.chat, "/v1/completions": self.completions, "/completions": self.completions,
                      "/tokenize": self.tokenize, "/detokenize": self.detokenize, "/apply-template": self.apply_template}
            if path not in routes: raise ApiError(404, f"no such endpoint: POST {path}", "not_found_error")
            routes[path](self.read_body())

        def tokenize(self, body):
            if not isinstance(body.get("content"), str): raise ApiError(400, "'content' must be a string")
            self.send_json(200, {"tokens": app.vocab.tokenize(body["content"], special=bool(body.get("parse_special", True)))})

        def detokenize(self, body):
            t = body.get("tokens")
            if not isinstance(t, list) or not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < app.vocab.n_tokens for x in t): raise ApiError(400, "'tokens' must be a list of token ids")
            self.send_json(200, {"content": app.vocab.detokenize(t)})

        def apply_template(self, body):
            f = app.chat_fields(body)
            text = T.render(f["msgs"], f["tools"], **f["opt"])
            self.send_json(200, {"prompt": text, "n_tokens": len(app.vocab.tokenize(text, special=True))})

        # ------------------------------------------------------------ generation endpoints
        def chat(self, body):
            f = app.chat_fields(body)
            self.run_generation(f, chat=True)

        def completions(self, body):
            f = app.common_fields(body)
            p = body.get("prompt")
            if isinstance(p, list) and len(p) == 1 and isinstance(p[0], str): p = p[0]
            if isinstance(p, str): ids = app.vocab.tokenize(p, special=True)
            elif isinstance(p, list) and p and all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < app.vocab.n_tokens for x in p): ids = list(p)
            else: raise ApiError(400, "'prompt' must be a non-empty string or a list of token ids")
            f.update(prompt_ids=ids, warnings=[])
            self.run_generation(f, chat=False)

        def run_generation(self, f, chat):
            app.stats["requests"] += 1; self._t_recv = getattr(self, "_t_body", time.time())
            if not app.slot.locked() and not app.engine.alive(max_age=0.5):
                raise ApiError(503, f"the engine at {cfg.engine_url} does not answer; is loom-serve running?", "unavailable_error")
            self.take_slot()
            try: self.generate_locked(f, chat)
            finally: app.slot.release()

        def generate_locked(self, f, chat):
            t_start = time.time()
            n_trimmed = 0; trace = []; t_recv = getattr(self, "_t_recv", t_start)
            if chat:
                f["msgs"], n_trimmed, _ = app.fit_messages(f)       # context safety net: shorten old large messages when the conversation no longer fits
                ids, how = app.plan_chat_prompt(f)
            else: ids, how = f["prompt_ids"], "raw"
            limit = app.check_room(len(ids), f["max_tokens"]); t_planned = time.time()
            created = int(time.time()); rid = ("chatcmpl-" if chat else "cmpl-") + _random_id(24)
            base = {"id": rid, "object": "chat.completion.chunk" if chat else "text_completion", "created": created, "model": cfg.model_name, "system_fingerprint": "manito-engine"}
            reply = Reply(app, f.get("tools"), thinking=f["opt"]["enable_thinking"], parallel=f["parallel"], tool_choice=f["tool_choice"], stops=f["stops"]) if chat else Reply(app, stops=f["stops"], parse=False)
            mode = build_engine_row(ids, 1, sampling=f["sampling"])[1]
            headers = {"x-manito-sampling": mode, "x-manito-prompt": how}
            if n_trimmed: headers["x-manito-context"] = f"shortened {n_trimmed} old messages to fit {cfg.context} tokens"; app.stats["trimmed_requests"] = app.stats.get("trimmed_requests", 0) + 1
            if f["warnings"]: headers["x-manito-warnings"] = ",".join(f["warnings"])
            pieces, cached, reason, aborted = [], 0, 0, False
            directive, frontier = app.checkpoint_directive(ids, how, f.get("msgs") if chat else None, f.get("tools"), f.get("opt")) if (limit > 0 and f["max_tokens"] != 0 and not f.get("no_checkpoint")) else (None, None)
            if chat: app.prev_msgs = f["msgs"]
            ck = None
            sent = {"reasoning": 0, "content": 0, "calls": 0}
            call_ids = []

            def deltas(final):
                """What is new since the last call, as stream events."""
                p = reply.parsed(final); out = []
                if chat:
                    if len(p["reasoning"]) > sent["reasoning"]: out.append({"reasoning_content": p["reasoning"][sent["reasoning"]:]}); sent["reasoning"] = len(p["reasoning"])
                    if len(p["content"]) > sent["content"]: out.append({"content": p["content"][sent["content"]:]}); sent["content"] = len(p["content"])
                    for i in range(sent["calls"], len(p["tool_calls"])):
                        c = p["tool_calls"][i]; call_ids.append(_random_id(32))
                        out.append({"tool_calls": [{"index": i, "id": call_ids[i], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]})
                    sent["calls"] = len(p["tool_calls"])
                elif len(p["content"]) > sent["content"]:
                    out.append(p["content"][sent["content"]:]); sent["content"] = len(p["content"])
                return p, out

            if limit > 0 and f["max_tokens"] != 0:
                # small pieces when streaming, and also when stop strings are given (to stop soon after one appears)
                budgets = cfg.chunk_tokens if f["stream"] or f["stops"] else (cfg.chunk_tokens_plain,)
                for piece in app.generate(ids, limit, budgets, f["sampling"], checkpoints=directive):
                    pieces.append((len(piece["new"]), piece["seconds"])); cached, reason = piece["cached"], piece["reason"]; trace.append([len(piece["new"]), round(piece["seconds"], 5), piece["windows"]])
                    if piece.get("ckpt"): ck = piece["ckpt"]
                    over = reply.feed(piece["new"])
                    if f["stream"]:
                        try:
                            if piece["first"]:
                                self.start_events({**headers, "x-manito-cached-tokens": str(cached)})
                                if chat: self.event({**base, "choices": [{"index": 0, "finish_reason": None, "delta": {"role": "assistant", "content": None}}]})
                            for d in deltas(final=False)[1]:
                                self.event({**base, "choices": [{"index": 0, "finish_reason": None, "delta": d}]} if chat else {**base, "choices": [{"index": 0, "text": d, "logprobs": None, "finish_reason": None}]})
                        except OSError: aborted = True
                    if over or piece["done"]: break
                    if aborted or client_gone(self.connection): aborted = True; break
            reply.close()
            n_out = len(reply.tokens)
            app.stats["generated_tokens"] += n_out
            parsed, last_deltas = deltas(final=True)
            finish = "stop" if (reply.ended or reply.stopped) else "length"
            if chat and parsed["tool_calls"]: finish = "tool_calls"
            if chat and not aborted: app.remember(f, ids, reply, parsed, finish)
            elif not (app.keep_after_stop and chat): app.last = None       # with an end-of-prompt checkpoint the older exchange stays (see remember)
            timings = App.timings(len(ids), cached, pieces) if pieces else App.timings(len(ids), 0, [(0, 0.0)])
            usage = {"prompt_tokens": len(ids), "completion_tokens": n_out, "total_tokens": len(ids) + n_out, "prompt_tokens_details": {"cached_tokens": cached}}
            extra = {"usage": usage, "timings": timings, "x-manito-sampling": mode}
            app.log(f"{'chat' if chat else 'completion'} {'stream' if f['stream'] else 'plain'}: prompt {len(ids)} ({how}, {cached} reused{', checkpoint slot restored' if ck and ck['mode'] == 2 else ''}), generated {n_out} in {len(pieces)} engine request(s), "
                    f"finish {finish}{' (client gone)' if aborted else ''}, engine stop {reason}, {time.time() - t_start:.2f} s, sampling {mode}")
            if TRACE_FILE:      # bottleneck map: one JSON line per request (MANITO_TRACE_FILE); pieces = [new tokens, engine seconds, windows so far]
                with open(TRACE_FILE, "a") as tf:
                    tf.write(json.dumps({"t": round(t_recv, 3), "prompt": len(ids), "cached": cached, "how": how, "trimmed": n_trimmed, "generated": n_out, "finish": finish, "aborted": aborted, "stream": bool(f["stream"]), "common_prefix": getattr(app, "last_common", 0), "engine_held": getattr(app, "last_known", 0), "ckpt": ck, "ckpt_directive": directive, "ckpt_frontier": frontier,
                                         "wait_and_parse_s": round(t_start - t_recv, 5), "plan_s": round(t_planned - t_start, 5), "engine_s": round(sum(p[1] for p in pieces), 5), "total_s": round(time.time() - t_recv, 5), "pieces": trace}) + "\n")
            if RECORD_FILE:     # tools/reuse_analysis.py, tests/api/replay_bench.py: everything needed to rebuild this request's prompt offline
                with open(RECORD_FILE, "a") as rf:
                    rf.write(json.dumps({"t": round(t_recv, 3), "chat": chat, "how": how, "ids": list(ids), "generated": list(reply.tokens), "finish": finish, "aborted": aborted, "trimmed": n_trimmed, "cached": cached,
                                         "max_tokens": f["max_tokens"], "sampling": {k: v for k, v in f["sampling"].items() if k != "because"}, "stream": bool(f["stream"]), "stops": f["stops"],
                                         "msgs": f.get("msgs"), "tools": f.get("tools"), "opt": f.get("opt"), "ckpt": ck, "ckpt_directive": directive, "engine_s": round(sum(p[1] for p in pieces), 5), "first_piece_s": round(pieces[0][1], 5) if pieces else 0.0}, ensure_ascii=False) + "\n")
            if aborted: return
            if f["stream"]:
                if not getattr(self, "streaming", False):
                    self.start_events({**headers, "x-manito-cached-tokens": str(cached)})
                    if chat: self.event({**base, "choices": [{"index": 0, "finish_reason": None, "delta": {"role": "assistant", "content": None}}]})
                for d in last_deltas:
                    self.event({**base, "choices": [{"index": 0, "finish_reason": None, "delta": d}]} if chat else {**base, "choices": [{"index": 0, "text": d, "logprobs": None, "finish_reason": None}]})
                self.event({**base, "choices": [{"index": 0, "finish_reason": finish, "delta": {}} if chat else {"index": 0, "text": "", "logprobs": None, "finish_reason": finish}], **extra})
                if f["include_usage"]: self.event({**base, "choices": [], "usage": usage})
                self.event(b"[DONE]")
                return
            if chat:
                msg = {"role": "assistant", "content": parsed["content"]}
                if parsed["reasoning"]: msg["reasoning_content"] = parsed["reasoning"]
                if parsed["tool_calls"]:
                    msg["tool_calls"] = [{"id": call_ids[i], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for i, c in enumerate(parsed["tool_calls"])]
                out = {**base, "object": "chat.completion", "choices": [{"index": 0, "finish_reason": finish, "message": msg}], **extra}
            else:
                out = {**base, "choices": [{"index": 0, "text": parsed["content"], "logprobs": None, "finish_reason": finish}], **extra}
            self.send_json(200, out, {**headers, "x-manito-cached-tokens": str(cached)})

    return Handler


class ApiServer:
    """The HTTP server as an object: serve_forever() in a thread, shutdown() to stop (used by the tests and by main)."""

    def __init__(self, cfg, vocab):
        if cfg.host not in ("127.0.0.1", "localhost", "::1"): raise ValueError("this server is for the local machine only: listen on 127.0.0.1")
        self.app = App(cfg, vocab)
        ThreadingHTTPServer.allow_reuse_address = True
        self.httpd = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(self.app))
        self.httpd.daemon_threads = True

    def serve_forever(self): self.httpd.serve_forever(poll_interval=0.2)

    def shutdown(self): self.httpd.shutdown(); self.httpd.server_close()


def config_from_args(argv=None):
    env = os.environ.get
    ap = argparse.ArgumentParser(description="Local OpenAI-compatible API for the MANITO engine (CPU side; the engine itself must already be running).")
    ap.add_argument("--engine-url", default=env("MANITO_ENGINE_URL", "http://127.0.0.1:8092"), help="where loom-serve listens (engine/run_serve.sh uses port 8092) [MANITO_ENGINE_URL]")
    ap.add_argument("--host", default=env("MANITO_API_HOST", "127.0.0.1")); ap.add_argument("--port", type=int, default=int(env("MANITO_API_PORT", "8813")), help="default 8813")
    ap.add_argument("--package", default=env("MANITO_PACKAGE", ""), help="engine package folder (its src/manifest.json gives context, longest prompt, end tokens), e.g. build/serve/best_c16k [MANITO_PACKAGE]")
    ap.add_argument("--manifest", default=env("MANITO_MANIFEST", ""), help="path of a manifest.json instead of --package")
    ap.add_argument("--context", type=int, default=0, help="override: context size in tokens"); ap.add_argument("--max-prompt", type=int, default=0, help="override: most tokens per request row")
    ap.add_argument("--max-output", type=int, default=0, help="override: most generated tokens per request")
    ap.add_argument("--gguf", default=manito_vocab.DEFAULT_GGUF, help="model file (only its vocabulary and chat template are read) [MANITO_GGUF]")
    ap.add_argument("--llama-dir", default=manito_vocab.DEFAULT_LIB_DIR, help="folder of libllama.so [MANITO_LLAMA_DIR]"); ap.add_argument("--cpu-lib", default=manito_vocab.DEFAULT_CPU_LIB)
    ap.add_argument("--model-name", default=env("MANITO_MODEL_NAME", "manito-qwen3.8-27b"))
    ap.add_argument("--chunk-tokens", default=env("MANITO_CHUNK_TOKENS", "16,32,64"), help="streaming: token budgets of the first, second, ... engine request; the last repeats [MANITO_CHUNK_TOKENS]")
    ap.add_argument("--chunk-tokens-plain", type=int, default=int(env("MANITO_CHUNK_TOKENS_PLAIN", "256")), help="not streaming: budget per engine request")
    ap.add_argument("--engine-timeout", type=float, default=900.0); ap.add_argument("--queue-timeout", type=float, default=600.0)
    ap.add_argument("--sampling", choices=("fallback", "refuse"), default=env("MANITO_SAMPLING", "fallback"), help="a request with temperature > 0: answer greedily and mark it (fallback) or reject it (refuse)")
    ap.add_argument("--reserve-tokens", type=int, default=int(env("MANITO_RESERVE_TOKENS", "2048")), help="context safety net: room kept for the answer; a longer conversation gets its old large messages shortened")
    ap.add_argument("--no-trim", action="store_true", help="context safety net off: a conversation that does not fit is refused with 400")
    ap.add_argument("--reuse", choices=("exact", "render"), default=env("MANITO_REUSE", "exact"), help="exact: a continued conversation re-sends the kept tokens (prompt cache hits); render: always render from the messages")
    ap.add_argument("--no-speculation", action="store_true", help="engine flag 1"); ap.add_argument("--no-prompt-cache", action="store_true", help="engine flag 8")
    ap.add_argument("--no-checkpoints", action="store_true", default=env("MANITO_CKPT", "1") == "0", help="do not use the package's prefix checkpoint slots (comparison runs) [MANITO_CKPT=0]")
    ap.add_argument("--allow-template-mismatch", action="store_true", help="start even if the GGUF's chat template is not the one this server implements")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    manifest = a.manifest or (os.path.join(a.package if os.path.isabs(a.package) else os.path.join(ROOT, a.package), "src", "manifest.json") if a.package else "")
    m = {}
    if manifest:
        try: m = json.load(open(manifest))
        except (OSError, ValueError) as e: sys.exit(f"cannot read the package manifest {manifest}: {e}")
    elif not (a.context and a.max_prompt): sys.exit("give --package <engine package folder> (or --manifest, or --context and --max-prompt)")
    try: chunks = tuple(int(x) for x in a.chunk_tokens.split(",")); assert chunks and all(c >= 1 for c in chunks) and a.chunk_tokens_plain >= 1
    except (ValueError, AssertionError): sys.exit("--chunk-tokens must be positive numbers, e.g. 16,32,64")
    if not 1024 <= a.port <= 65535: sys.exit(f"port {a.port} is not allowed (use 1024-65535)")
    context = a.context or m.get("cache_capacity"); max_prompt = a.max_prompt or m.get("max_prompt"); max_output = a.max_output or m.get("max_output") or context
    if not context or not max_prompt: sys.exit(f"the manifest {manifest} has no cache_capacity / max_prompt")
    ENGINE_CAPS["sampling"] = bool(m.get("sampling"))      # engine package built with --sampling: temperature / top_k / top_p / seed run on the device
    cfg = Config(engine_url=a.engine_url, host=a.host, port=a.port, context=int(context), max_prompt=int(max_prompt), max_output=int(max_output), end_tokens=list(m.get("end_tokens", [248046, 248044])),
                 model_name=a.model_name, chunk_tokens=chunks, chunk_tokens_plain=a.chunk_tokens_plain, engine_timeout=a.engine_timeout, queue_timeout=a.queue_timeout, sampling=a.sampling, reuse=a.reuse, reserve_tokens=a.reserve_tokens, trim=not a.no_trim,
                 speculation=not a.no_speculation, prompt_cache=not a.no_prompt_cache, quiet=a.quiet, package=a.package or manifest,
                 ckpt_slots=int(m.get("ckpt_slots") or 0), ckpt_end_margin=int(m.get("ckpt_end_margin") or 8), ckpt=not a.no_checkpoints, dims=int(m.get("dims") or 0))
    return cfg, a


def main(argv=None):
    cfg, a = config_from_args(argv)
    try: vocab = manito_vocab.Vocab(a.gguf, a.llama_dir, a.cpu_lib)
    except manito_vocab.VocabError as e: sys.exit(f"vocabulary: {e}")
    if T.template_fingerprint(vocab.chat_template() or "") != T.TEMPLATE_SHA256:
        msg = f"the chat template stored in {a.gguf} is not the one server/manito_template.py implements"
        if not a.allow_template_mismatch: sys.exit(msg + " (see tests/api/test_template.py; --allow-template-mismatch starts anyway)")
        print("WARNING: " + msg, file=sys.stderr)
    missing = [t for t in cfg.end_tokens if not vocab.is_end(t)]
    if missing: print(f"WARNING: the package's end tokens {missing} are not end tokens of this vocabulary", file=sys.stderr)
    try: server = ApiServer(cfg, vocab)
    except ValueError as e: sys.exit(str(e))
    except OSError as e: sys.exit(f"cannot listen on {cfg.host}:{cfg.port}: {e}")
    print(f"manito-api on http://{cfg.host}:{cfg.port}/v1  ->  engine {cfg.engine_url}\n  context {cfg.context} tokens, at most {cfg.max_prompt} tokens per request, at most {cfg.max_output} generated; "
          f"streaming budgets {','.join(map(str, cfg.chunk_tokens))}; sampling: greedy ({cfg.sampling}); reuse: {cfg.reuse}; checkpoint slots: {cfg.ckpt_slots}{'' if cfg.ckpt or not cfg.ckpt_slots else ' (not used)'}\n  vocabulary {vocab.n_tokens} tokens from {a.gguf} (CPU only)\n"
          f"  engine {'answers' if server.app.engine.alive() else 'does NOT answer yet (requests get HTTP 503 until it does)'}\n  stop with Ctrl+C", flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: print("\nstopping", flush=True)
    finally: server.httpd.server_close()


if __name__ == "__main__":
    main()

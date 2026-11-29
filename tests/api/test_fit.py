#!/usr/bin/env python3
"""Context safety net of the API server (App.fit_messages), CPU only: a conversation that does not fit is shortened,
oldest large bodies first, the head and the newest messages stay, and the shortening is stable across requests."""
import copy, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apitest import check, eq, finish, vocab
import manito_api as A, manito_template as T

cfg = A.Config(context=4096, max_prompt=4000, max_output=4096, reserve_tokens=512, trim_slack=512)
app = A.App(cfg, vocab())
tools = [{"type": "function", "function": {"name": "read_file", "description": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
         {"type": "function", "function": {"name": "write_file", "description": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]
big = lambda tag, n: "\n".join(f"{tag} line {i}: value = {i * 7}" for i in range(n))  # noqa: E731
raw = [{"role": "system", "content": "You are a coding assistant."}, {"role": "user", "content": "프로젝트를 살펴보고 고쳐 주세요."}]
for k in range(6):
    raw += [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": f"c{k}", "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{k}.py"})}}]},
            {"role": "tool", "tool_call_id": f"c{k}", "content": big(f"file{k}", 60)}]
raw += [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "w", "function": {"name": "write_file", "arguments": json.dumps({"path": "out.py", "content": big("written", 80)})}}]},
        {"role": "tool", "tool_call_id": "w", "content": "ok"}, {"role": "user", "content": "이제 요약해 주세요."}]
def fields(messages): return {"msgs": T.normalize_messages(messages), "tools": tools, "opt": T.resolve_options({"chat_template_kwargs": {"enable_thinking": False}})}
count = lambda ms, f: len(app.vocab.tokenize(T.render(ms, f["tools"], **f["opt"]), special=True))  # noqa: E731
f = fields(raw); before = count(f["msgs"], f); budget = app.prompt_budget()
check("the test conversation is too long for the context", before > budget, f"{before} tokens, budget {budget}")
out, n, tokens = app.fit_messages(f)
check("it fits after shortening", tokens <= budget and n > 0, f"{tokens} tokens, {n} messages shortened")
eq("the two head messages are untouched", out[:2], f["msgs"][:2])
eq("the two newest messages are untouched", out[-2:], f["msgs"][-2:])
check("shortened bodies say so", all("줄였습니다" in json.dumps(b, ensure_ascii=False) for a, b in zip(f["msgs"], out) if a is not b))
check("oldest tool results go first", out[3] is not f["msgs"][3])
# the next request (same history + one more exchange) gets the SAME shortened prefix
raw2 = copy.deepcopy(raw) + [{"role": "assistant", "content": "요약: 여섯 파일을 읽고 out.py 를 썼습니다."}, {"role": "user", "content": "고마워요. 한 줄로 다시."}]
f2 = fields(raw2); out2, n2, tokens2 = app.fit_messages(f2)
eq("the next request keeps the shortened beginning exactly (prompt cache still applies)", out2[:len(out)], out)
check("and still fits", tokens2 <= budget, f"{tokens2}")
# a conversation that fits is not touched
small = fields(raw[:4]); o3, n3, _ = A.App(cfg, vocab()).fit_messages(small)      # a server that has not seen the long conversation
check("a conversation that fits is not changed", n3 == 0 and o3 == small["msgs"])
# switched off
app_off = A.App(A.Config(context=4096, max_prompt=4000, max_output=4096, trim=False), vocab())
o4, n4, _ = app_off.fit_messages(fields(raw)); check("switched off: nothing is shortened", n4 == 0)
finish("context safety net")

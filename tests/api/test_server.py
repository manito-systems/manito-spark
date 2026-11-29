#!/usr/bin/env python3
"""The API server (server/manito_api.py) against the CPU mock of the engine (tests/api/mock_engine.py).
Everything runs in this process on 127.0.0.1 ports 8813/8814 (one section also starts the server as a child
process on 8816 and stops it through its own Popen object). No GPU, no loom-serve, no llama-server.

  python3 -I tests/api/test_server.py [section ...]     sections: basics chat stream stop limits turns tools errors queue gone completions cli
"""
import json, os, socket, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I does not add the script's folder
from apitest import HERE, ROOT, Stack, assemble, check, eq, finish, http, sse, vocab
import manito_api, manito_template as T, mock_engine

v = vocab()
END = mock_engine.END_TOKENS[0]
CHAT = "/v1/chat/completions"
cases = {c["name"]: c for c in json.load(open(f"{HERE}/fixtures/template_cases.json"))["cases"]}
refs = {c["name"]: c for c in json.load(open(f"{HERE}/fixtures/template_refs.json"))["cases"]}
TOOLS = cases["tools_system_user"]["body"]["tools"]
U = lambda t: {"role": "user", "content": t}  # noqa: E731
LONG = ("먼저 차근차근 생각해 보자. 🙂\n</think>\n\n" + "안녕하세요! 마니또 코더입니다 👨‍👩‍👧. 아래는 예시 코드입니다:\n```python\ndef add(a, b):\n    return a + b  # 더하기 ✈️\n```\n" + "가나다라 abc 123, " * 30 + "끝.")

def coder_reply(result):
    """The assistant message the coder appends after a reply (aios/coder/engine.py: reasoning is not kept, plain text is stripped)."""
    if result["tool_calls"]:
        return {"role": "assistant", "content": result["content"] or "", "tool_calls": [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in result["tool_calls"]]}
    return {"role": "assistant", "content": result["content"].strip()}

def from_message(m, finish_reason=None):
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content", ""), "finish_reason": finish_reason,
            "tool_calls": [{"id": c["id"], "name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in m.get("tool_calls", [])]}

def rows(s, kind=None):
    return [e for e in s.mock.log if not e["rejected"] and (kind is None or e["kind"] == kind)]


def basics():
    print("== health, models, helper endpoints")
    with Stack() as s:
        st, _, r = http("GET", s.url + "/health"); eq("GET /health", (st, r.get("status")), (200, "ok"))
        st, _, r = http("GET", s.url + "/v1/models"); check("GET /v1/models lists one model with its limits", st == 200 and r["data"][0]["id"] == "manito-qwen3.8-27b" and r["data"][0]["meta"]["n_ctx"] == 4096 and r["data"][0]["meta"]["max_prompt"] == 3584, str(r))
        st, _, r = http("GET", s.url + "/props"); check("GET /props", st == 200 and r["n_ctx"] == 4096 and r["total_slots"] == 1 and r["engine_caps"]["sampling"] is False and "tool_call" in r["chat_template"])
        st, _, r = http("POST", s.url + "/tokenize", {"content": "안녕 <|im_end|>"}); eq("POST /tokenize", (st, r.get("tokens")), (200, v.tokenize("안녕 <|im_end|>")))
        st, _, r = http("POST", s.url + "/detokenize", {"tokens": v.tokenize("코드 🙂")}); eq("POST /detokenize", (st, r.get("content")), (200, "코드 🙂"))
        st, _, r = http("POST", s.url + "/apply-template", cases["tool_round"]["body"]); eq("POST /apply-template = llama.cpp's prompt", (st, r.get("prompt")), (200, refs["tool_round"]["prompt"]))
        eq("GET / lists the endpoints", http("GET", s.url + "/")[0], 200)
        eq("no engine request was made for any of this", len(s.mock.log), 0)


def chat():
    print("== chat, not streaming")
    with Stack() as s:
        s.script("인사를 해야겠다.\n</think>\n\n안녕하세요! 🙂 반갑습니다.")
        body = {"messages": [{"role": "system", "content": "쉬운 한국어로 답하라"}, U("안녕")], "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 12000, "chat_template_kwargs": {"enable_thinking": True}}
        st, h, r = http("POST", s.url + CHAT, body)
        m = r["choices"][0]["message"]
        eq("status and object", (st, r["object"], r["choices"][0]["finish_reason"]), (200, "chat.completion", "stop"))
        eq("text", m["content"], "안녕하세요! 🙂 반갑습니다."); eq("reasoning", m.get("reasoning_content"), "인사를 해야겠다."); check("no tool_calls key", "tool_calls" not in m)
        e = rows(s)[0]; want = v.tokenize(T.render(T.normalize_messages(body["messages"])))
        eq("the engine row is [budget, flags, 0, 0] + the prompt's token ids; flags 8 = start at token 0, because this server does not know yet what the engine holds", (e["max_new"], e["flags"], e["ids"]), (256, 8, want))
        eq("usage", r["usage"], {"prompt_tokens": len(want), "completion_tokens": e["emitted"], "total_tokens": len(want) + e["emitted"], "prompt_tokens_details": {"cached_tokens": 0}})
        check("timings in llama-server's names", r["timings"]["predicted_n"] == e["emitted"] and r["timings"]["prompt_n"] == len(want) and r["timings"]["predicted_ms"] > 0 and r["timings"]["cache_n"] == 0)
        eq("sampling was asked for, the engine is greedy: said in header and body", (h.get("x-manito-sampling"), r.get("x-manito-sampling")), ("greedy-fallback", "greedy-fallback"))
        s.script("\n</think>\n\n네.")
        st, h, r = http("POST", s.url + CHAT, {"messages": [U("예/아니오")], "temperature": 0})
        eq("temperature 0: plain greedy", (h.get("x-manito-sampling"), r["choices"][0]["message"]["content"], "reasoning_content" in r["choices"][0]["message"]), ("greedy", "네.", False))
        s.script("\n</think>\n\n네.")
        st, h, r = http("POST", s.url + CHAT, {"messages": [U("예/아니오")]})
        eq("no temperature: plain greedy", h.get("x-manito-sampling"), "greedy")
        s.script("\n</think>\n\n네.")
        st, h, r = http("POST", s.url + CHAT, {"messages": [U("q")], "temperature": 0, "repeat_penalty": 1.1})
        eq("a repetition penalty also counts as sampling", h.get("x-manito-sampling"), "greedy-fallback")
        s.script("바로 답합니다.")
        st, h, r = http("POST", s.url + CHAT, {"messages": [U("q")], "chat_template_kwargs": {"enable_thinking": False}})
        eq("thinking off: everything is text", (r["choices"][0]["message"]["content"], "reasoning_content" in r["choices"][0]["message"]), ("바로 답합니다.", False))
        eq("thinking off: the prompt ends with the closed think block", v.detokenize(rows(s)[-1]["ids"])[-41:], "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        print("== the token row sent to the engine = llama.cpp's own tokenization of the same request")
        for name in ("user_only", "system_user", "thinking_off", "effort_low", "effort_none_top_level", "tools_system_user", "tool_round", "tool_two_calls", "tool_args_types", "multi_turn_reasoning", "content_parts", "long_history", "emoji_and_code"):
            s.script("\n</think>\n\n네.")
            st, _, r = http("POST", s.url + CHAT, cases[name]["body"])
            eq(f"{name}: row ids ({len(refs[name]['tokens'])})", (st, rows(s)[-1]["ids"]), (200, refs[name]["tokens"]))
    with Stack(sampling="refuse") as s:
        st, _, r = http("POST", s.url + CHAT, {"messages": [U("q")], "temperature": 0.6})
        check("refuse mode: a sampling request is rejected with 400", st == 400 and "greedily" in r["error"]["message"] and not s.mock.log, str(r))
        s.script("\n</think>\n\n네.")
        eq("refuse mode: temperature 0 is served", http("POST", s.url + CHAT, {"messages": [U("q")], "temperature": 0})[0], 200)


def stream():
    print("== streaming: pieces, budgets, continue requests")
    with Stack() as s:
        ids = s.script(LONG)
        st, h, ev = sse(s.url + CHAT, {"messages": [U("길게")], "stream": True, "temperature": 0.6})
        a = assemble(ev)
        reasoning, _, text = LONG.partition("\n</think>\n\n")
        eq("status and content type", (st, h["content-type"].split(";")[0]), (200, "text/event-stream"))
        eq("text assembled from the deltas", a["content"], text); eq("reasoning assembled", a["reasoning"], reasoning); eq("finish reason", a["finish_reason"], "stop")
        eq("first event announces the assistant role, last is [DONE]", (ev[0]["choices"][0]["delta"], ev[-1]), ({"role": "assistant", "content": None}, "[DONE]"))
        check("every event is a chat.completion.chunk with the same id", len({e["id"] for e in ev[:-1]}) == 1 and all(e["object"] == "chat.completion.chunk" for e in ev[:-1]))
        deltas = [d for e in ev[:-1] for c in e["choices"] for d in (c["delta"].get("content"), c["delta"].get("reasoning_content")) if d]
        check("no delta holds a broken character", not any("�" in d for d in deltas), str([d for d in deltas if "�" in d]))
        r = rows(s); n = len(ids) + 1
        eq("budgets: 16, then 32, then 64 repeating", [e["max_new"] for e in r][:5], [16, 32, 64, 64, 64][:len(r)])
        eq("first request carries the prompt (flags 8 while the engine's content is unknown, else 0), the others are continue requests (flags 2)", [(e["kind"], e["flags"] & ~8) for e in r], [("new", 0)] + [("continue", 2)] * (len(r) - 1))
        eq("the engine was asked until the end token, not further", (r[-1]["reason"], r[-1]["emitted"]), (2, n))
        check("several pieces were needed", len(r) >= 4, str(len(r)))
        final = ev[-2]
        check("the last chunk carries usage and timings (the coder reads timings.predicted_n / predicted_ms)", final["usage"]["completion_tokens"] == n and final["timings"]["predicted_n"] == n and final["timings"]["predicted_ms"] > 0 and final["timings"]["engine_requests"] == len(r))
        eq("sampling mode in header and last chunk", (h.get("x-manito-sampling"), final.get("x-manito-sampling")), ("greedy-fallback", "greedy-fallback"))
        s.script("\n</think>\n\n짧게.")
        st, h, ev = sse(s.url + CHAT, {"messages": [U("q")], "stream": True, "stream_options": {"include_usage": True}})
        check("include_usage: an extra chunk with empty choices and the usage", ev[-2]["choices"] == [] and ev[-2]["usage"]["completion_tokens"] > 0 and ev[-1] == "[DONE]")
    print("== streaming one token per engine request: characters that span tokens are never cut")
    with Stack(chunk_tokens=(1,)) as s:
        text = "🙂👨‍👩‍👧‍👦🇰🇷 한글 ✈️ “따옴표” ∑√ 끝"
        ids = s.script("\n</think>\n\n" + text)
        st, h, ev = sse(s.url + CHAT, {"messages": [U("이모지")], "stream": True})
        a = assemble(ev)
        deltas = [c["delta"]["content"] for e in ev[:-1] for c in e["choices"] if c["delta"].get("content")]
        split = sum(1 for t in ids if "�" in v.piece(t).decode("utf-8", "replace"))
        eq("text", a["content"], text)
        check(f"{len(ids) + 1} engine requests, {split} tokens end inside a character, no delta is broken", len(rows(s)) == len(ids) + 1 and split > 5 and not any("�" in d for d in deltas))
    with Stack(chunk_tokens=(5, 7)) as s:
        s.script(LONG)
        a = assemble(sse(s.url + CHAT, {"messages": [U("q")], "stream": True})[2])
        eq("other budgets (5,7): same text", a["content"], LONG.partition("\n</think>\n\n")[2])
        eq("budgets 5, 7, 7, ...", [e["max_new"] for e in rows(s)][:4], [5, 7, 7, 7])
    with Stack() as s:
        s.script(LONG)
        st, _, r = http("POST", s.url + CHAT, {"messages": [U("q")]})
        eq("not streaming: same text, fewer and larger engine requests (256 each)", (r["choices"][0]["message"]["content"], [e["max_new"] for e in rows(s)]), (LONG.partition("\n</think>\n\n")[2], [256] * len(rows(s))))


def stop():
    print("== stop strings")
    answer = "\n</think>\n\n첫 줄입니다.\n둘째 줄 STOP 셋째 줄은 보이면 안 됩니다. " + "더 긴 글 " * 60
    for mode in ("plain", "stream"):
        with Stack() as s:
            s.script(answer)
            body = {"messages": [U("q")], "stop": ["STOP", "안나옴"], "stream": mode == "stream"}
            if mode == "stream": a = assemble(sse(s.url + CHAT, body)[2])
            else: r = http("POST", s.url + CHAT, body)[2]; a = from_message(r["choices"][0]["message"], r["choices"][0]["finish_reason"])
            eq(f"{mode}: text ends before the stop string", (a["content"], a["finish_reason"]), ("첫 줄입니다.\n둘째 줄 ", "stop"))
            check(f"{mode}: the engine was not asked for more after the stop string (small pieces are used whenever stop strings are given)", rows(s)[-1]["reason"] == 1 and rows(s)[-1]["emitted"] < 100 and rows(s)[0]["max_new"] == 16, str([(e["kind"], e["emitted"]) for e in rows(s)]))
    with Stack(chunk_tokens=(1,)) as s:
        s.script("\n</think>\n\n하나 둘 셋 넷 END 다섯")
        ev = sse(s.url + CHAT, {"messages": [U("q")], "stop": "셋 넷 END", "stream": True})[2]; a = assemble(ev)
        deltas = [c["delta"]["content"] for e in ev[:-1] for c in e["choices"] if c["delta"].get("content")]
        eq("a stop string arriving in several pieces: its beginning is never shown", (a["content"], a["finish_reason"]), ("하나 둘 ", "stop"))
        check("no delta contains a part of the stop string", not any("셋" in d for d in deltas), str(deltas))
        s.script("\n</think>\n\n하나 둘 셋 다섯")
        a = assemble(sse(s.url + CHAT, {"messages": [U("q")], "stop": ["셋 넷 END"], "stream": True})[2])
        eq("text that only begins like the stop string is shown once it is clear", (a["content"], a["finish_reason"]), ("하나 둘 셋 다섯", "stop"))
    with Stack() as s:
        s.script("생각 속의 STOP 글자\n</think>\n\n답")
        r = http("POST", s.url + CHAT, {"messages": [U("q")], "stop": ["STOP"]})[2]
        eq("a stop string inside the reasoning also ends the answer (as in llama-server: it applies to the raw text)", (r["choices"][0]["message"].get("reasoning_content"), r["choices"][0]["message"]["content"], r["choices"][0]["finish_reason"]), ("생각 속의 ", "", "stop"))


def limits():
    print("== max_tokens")
    with Stack() as s:
        for mt, stream_mode in ((1, False), (5, True), (16, True), (17, True), (40, False), (300, False), (100, True)):
            s.mock.outputs.clear(); s.script(LONG, end=False); before = len(rows(s))
            body = {"messages": [U("q")], "max_tokens": mt, "stream": stream_mode}
            if stream_mode: ev = sse(s.url + CHAT, body)[2]; fr, usage = assemble(ev)["finish_reason"], assemble(ev)["usage"]
            else: r = http("POST", s.url + CHAT, body)[2]; fr, usage = r["choices"][0]["finish_reason"], r["usage"]
            new = rows(s)[before:]
            eq(f"max_tokens {mt} ({'stream' if stream_mode else 'plain'}): exactly {mt} tokens, finish 'length'", (usage["completion_tokens"], fr, new[-1]["emitted"], sum(e["max_new"] for e in new)), (mt, "length", mt, mt))
        s.mock.outputs.clear()
        st, _, r = http("POST", s.url + CHAT, {"messages": [U("q")], "max_tokens": 0}); n = len(rows(s))
        eq("max_tokens 0: empty answer, the engine is not asked", (st, r["choices"][0]["message"]["content"], r["usage"]["completion_tokens"], r["choices"][0]["finish_reason"]), (200, "", 0, "length"))
        st, _, r = http("POST", s.url + CHAT, {"messages": [U("q")], "max_completion_tokens": 3}); eq("max_completion_tokens is understood", r["usage"]["completion_tokens"], 3)
        st, _, r = http("POST", s.url + CHAT, {"messages": [U("q")], "n_predict": 4}); eq("n_predict is understood", r["usage"]["completion_tokens"], 4)
    print("== context limits (small mock package: context 256, at most 200 tokens per request, at most 256 generated)")
    with Stack(capacity=256, max_prompt=200, max_output=256) as s:
        p = len(v.tokenize(T.render(T.normalize_messages([U("q")]))))
        st, _, r = http("POST", s.url + CHAT, {"messages": [U("q")], "max_tokens": 12000})
        e = rows(s)[-1]
        eq("generation runs to the context limit and ends with finish 'length'", (st, r["choices"][0]["finish_reason"], r["usage"]["completion_tokens"]), (200, "length", 256 - p - 7))
        s.api.app.cfg.context = 300   # the server believes in more room than the engine has: the engine's own stop (reason 3) ends it
        st, _, r = http("POST", s.url + CHAT, {"messages": [U("q")], "max_tokens": 12000}); e = rows(s)[-1]
        eq("the engine reports its context limit (stop reason 3): finish 'length' (the server's own estimate is one token more careful)", (st, r["choices"][0]["finish_reason"], e["reason"], r["usage"]["completion_tokens"]), (200, "length", 3, 256 - p - 6))
        s.api.app.cfg.context = 256
        check("prompt + generated stays inside the context", p + r["usage"]["completion_tokens"] <= 256 - 3)
        a = assemble(sse(s.url + CHAT, {"messages": [U("q")], "stream": True})[2])
        eq("the same when streaming without max_tokens", (a["finish_reason"], a["usage"]["completion_tokens"]), ("length", 256 - p - 7))
        big = "긴 글 " * 150
        st, _, r = http("POST", s.url + CHAT, {"messages": [U(big)]})
        check("a prompt longer than the package allows: HTTP 400 exceed_context_size_error with the numbers", st == 400 and r["error"]["type"] == "exceed_context_size_error" and r["error"]["max_prompt"] == 200 and r["error"]["n_prompt_tokens"] > 200 and r["error"]["n_ctx"] == 256, str(r))
        st, _, ev = sse(s.url + CHAT, {"messages": [U(big)], "stream": True})
        check("the same when streaming: an HTTP error, not a broken stream", st == 400 and ev[0]["error"]["type"] == "exceed_context_size_error")
        check("too-long prompts never reach the engine", not any(e["rejected"] for e in s.mock.log) and all(len(e["ids"]) <= 200 for e in rows(s, "new")))
    with Stack(capacity=64, max_prompt=64, max_output=64) as s:
        count = lambda k: len(v.tokenize(T.render(T.normalize_messages([U("가 " * k)]))))  # noqa: E731
        k = next(k for k in range(1, 40) if count(k) >= 58); fill = U("가 " * k); n = count(k)
        st, _, r = http("POST", s.url + CHAT, {"messages": [fill]})
        check(f"a prompt ({n} tokens) that leaves no room in a 64-token context: HTTP 400", 58 <= n <= 64 and st == 400 and "no room" in r["error"]["message"], f"{n} {st} {r}")


def turns():
    print("== multi-turn: the next request starts with exactly the tokens the engine holds")
    system = {"role": "system", "content": "당신은 코딩 도우미입니다."}
    with Stack() as s:
        msgs = [system, U("첫 질문입니다")]
        s.script("첫 생각입니다.\n</think>\n\n첫 답입니다. ")
        a1 = assemble(sse(s.url + CHAT, {"messages": msgs, "tools": TOOLS, "stream": True, "temperature": 0.6})[2])
        e1 = rows(s, "new")[-1]; held1 = e1["ids"] + s.mock.req["out"]
        eq("after turn 1 the mock holds prompt + generated", s.mock.context, held1)
        msgs += [coder_reply(a1), U("둘째 질문입니다")]
        s.script("둘째 생각.\n</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>")
        st, h, ev = sse(s.url + CHAT, {"messages": msgs, "tools": TOOLS, "stream": True, "temperature": 0.6}); a2 = assemble(ev)
        e2 = rows(s, "new")[-1]
        eq("start at token 0 is asked only while the engine's content is unknown: turn 1 flags 8, turn 2 flags 0", (e1["flags"], e2["flags"]), (8, 0))
        eq("turn 2: the row starts with turn 1's prompt + generated tokens", e2["ids"][:len(held1)], held1)
        eq("turn 2: what follows is exactly the new user turn and the generation prompt", v.detokenize(e2["ids"][len(held1):]), "\n<|im_start|>user\n둘째 질문입니다<|im_end|>\n<|im_start|>assistant\n<think>\n")
        eq("turn 2: the engine continued from its kept state (cache hit) and processed only the new tokens", (e2["cache_hit"], e2["reused"], e2["processed"]), (True, len(held1) - 1, len(e2["ids"]) - len(held1) + 1))
        eq("turn 2: usage reports the reused tokens", (a2["usage"]["prompt_tokens"], a2["usage"]["prompt_tokens_details"]["cached_tokens"], a2["timings"]["cache_n"], a2["timings"]["prompt_n"]), (len(e2["ids"]), len(held1) - 1, len(held1) - 1, len(e2["ids"]) - len(held1) + 1))
        eq("turn 2: headers", (h.get("x-manito-prompt"), h.get("x-manito-cached-tokens")), ("kept", str(len(held1) - 1)))
        eq("turn 2: tool call returned", [(c["name"], c["arguments"]) for c in a2["tool_calls"]], [("read_file", '{"path":"a.py"}')])
        held2 = e2["ids"] + s.mock.req["out"]
        msgs += [coder_reply(a2), {"role": "tool", "tool_call_id": a2["tool_calls"][0]["id"], "content": "1\tprint('hi')"}]
        s.script("결과를 봤다.\n</think>\n\n다 읽었습니다.")
        st, h, r = http("POST", s.url + CHAT, {"messages": msgs, "tools": TOOLS, "temperature": 0.6}); e3 = rows(s, "new")[-1]
        eq("turn 3 (after a tool call, not streaming): row starts with everything so far", e3["ids"][:len(held2)], held2)
        eq("turn 3: the tool result follows as a user turn", v.detokenize(e3["ids"][len(held2):]), "\n<|im_start|>user\n<tool_response>\n1\tprint('hi')\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n")
        eq("turn 3: cache hit", (e3["cache_hit"], r["usage"]["prompt_tokens_details"]["cached_tokens"]), (True, len(held2) - 1))
        held3 = e3["ids"] + s.mock.req["out"]
        msgs += [coder_reply(from_message(r["choices"][0]["message"])), U("넷째")]
        s.script("\n</think>\n\n네.")
        http("POST", s.url + CHAT, {"messages": msgs, "tools": TOOLS}); e4 = rows(s, "new")[-1]
        eq("turn 4: still the same prefix (three turns kept)", (e4["ids"][:len(held3)], e4["cache_hit"]), (held3, True))
        print("== when the conversation does NOT continue the kept one, the prompt is rendered from the messages")
        edited = [system, U("첫 질문을 고쳤습니다")] + msgs[2:]
        s.script("\n</think>\n\n네.")
        st, h, r = http("POST", s.url + CHAT, {"messages": edited, "tools": TOOLS}); e = rows(s, "new")[-1]
        eq("an edited earlier message: rendered, no cache hit, nothing reported as reused", (h.get("x-manito-prompt"), e["cache_hit"], r["usage"]["prompt_tokens_details"]["cached_tokens"]), ("rendered", False, 0))
        eq("... and the row is the plain rendering", e["ids"], v.tokenize(T.render(T.normalize_messages(edited), TOOLS)))
        s.script("\n</think>\n\n네."); http("POST", s.url + CHAT, {"messages": [U("가")]})
        s.script("\n</think>\n\n네."); st, h, r = http("POST", s.url + CHAT, {"messages": [U("가"), {"role": "assistant", "content": "네."}, U("나")], "tools": TOOLS})
        eq("same messages but different tools: rendered", h.get("x-manito-prompt"), "rendered")
        s.script("\n</think>\n\n네."); http("POST", s.url + CHAT, {"messages": [U("가")]})
        s.script("\n</think>\n\n네."); st, h, r = http("POST", s.url + CHAT, {"messages": [U("가"), {"role": "assistant", "content": "아니오."}, U("나")]})
        eq("the client changed the assistant's answer: rendered", h.get("x-manito-prompt"), "rendered")
        s.script("\n</think>\n\n네."); http("POST", s.url + CHAT, {"messages": [U("가")]})
        s.script("\n</think>\n\n네."); st, h, r = http("POST", s.url + CHAT, {"messages": [U("가"), {"role": "assistant", "content": "네."}, U("나")], "chat_template_kwargs": {"preserve_thinking": False}})
        eq("preserve_thinking false asks for the reasoning to be dropped: rendered", h.get("x-manito-prompt"), "rendered")
    print("== an answer cut by max_tokens, then the coder's nudge")
    with Stack() as s:
        s.script("아주 긴 생각 " * 40, end=False)
        r = http("POST", s.url + CHAT, {"messages": [U("질문")], "max_tokens": 30})[2]
        eq("cut inside the reasoning: empty text, finish 'length'", (r["choices"][0]["message"]["content"], r["choices"][0]["finish_reason"]), ("", "length"))
        held = list(s.mock.context)
        s.script("\n</think>\n\n네.")
        st, h, r = http("POST", s.url + CHAT, {"messages": [U("질문"), {"role": "assistant", "content": ""}, U("(답이 비었습니다. 계속하세요.)")]}); e = rows(s, "new")[-1]
        eq("the next row = kept tokens + the closed think block + end of turn + the nudge", (e["ids"][:len(held)], v.detokenize(e["ids"][len(held):])), (held, "\n</think>\n\n<|im_end|>\n<|im_start|>user\n(답이 비었습니다. 계속하세요.)<|im_end|>\n<|im_start|>assistant\n<think>\n"))
        eq("... and the engine continues from its kept state", (e["cache_hit"], h.get("x-manito-prompt")), (True, "kept"))
        s.script("\n</think>\n\n본문이 길게 이어집니다 " * 20, end=False)
        r = http("POST", s.url + CHAT, {"messages": [U("둘째")], "max_tokens": 20})[2]; held = list(s.mock.context); part = r["choices"][0]["message"]["content"]
        s.script("\n</think>\n\n네.")
        http("POST", s.url + CHAT, {"messages": [U("둘째"), {"role": "assistant", "content": part.strip()}, U("계속")]}); e = rows(s, "new")[-1]
        eq("cut inside the text: kept tokens + end of turn + next user turn", (e["ids"][:len(held)], v.detokenize(e["ids"][len(held):]), e["cache_hit"]), (held, "<|im_end|>\n<|im_start|>user\n계속<|im_end|>\n<|im_start|>assistant\n<think>\n", True))
    print("== after a stop string the engine holds tokens the client never saw: nothing is continued")
    with Stack() as s:
        s.script("\n</think>\n\n하나 STOP 둘 셋 넷 다섯")
        r = http("POST", s.url + CHAT, {"messages": [U("q")], "stop": ["STOP"]})[2]
        s.script("\n</think>\n\n네.")
        m2 = [U("q"), {"role": "assistant", "content": r["choices"][0]["message"]["content"].strip()}, U("다음")]
        st, h, r = http("POST", s.url + CHAT, {"messages": m2}); e = rows(s, "new")[-1]
        eq("rendered from the messages, no cache hit claimed", (h.get("x-manito-prompt"), e["cache_hit"], r["usage"]["prompt_tokens_details"]["cached_tokens"], e["ids"]), ("rendered", False, 0, v.tokenize(T.render(T.normalize_messages(m2)))))
    print("== --reuse render: always the plain rendering (what llama-server would send)")
    with Stack(reuse="render") as s:
        s.script("생각.\n</think>\n\n답.")
        r = http("POST", s.url + CHAT, {"messages": [U("q")]})[2]
        m2 = [U("q"), {"role": "assistant", "content": "답."}, U("다음")]
        s.script("\n</think>\n\n네.")
        st, h, r = http("POST", s.url + CHAT, {"messages": m2}); e = rows(s, "new")[-1]
        eq("the reasoning is not re-sent, so the kept state cannot be continued", (h.get("x-manito-prompt"), e["ids"], e["cache_hit"]), ("rendered", v.tokenize(T.render(T.normalize_messages(m2))), False))
        s.script("답.")
        http("POST", s.url + CHAT, {"messages": [U("q")], "chat_template_kwargs": {"enable_thinking": False}})
        s.script("네.")
        st, h, r = http("POST", s.url + CHAT, {"messages": m2, "chat_template_kwargs": {"enable_thinking": False}}); e = rows(s, "new")[-1]
        eq("with thinking off the plain rendering is token-identical to the kept context: cache hit even so", (e["cache_hit"], r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0), (True, True))
    print("== the kept conversation grows past what one request may carry: fall back to the plain rendering")
    with Stack(capacity=512, max_prompt=120, max_output=512) as s:
        s.script("생각을 아주 길게 한다 " * 12 + "\n</think>\n\n답.")
        r = http("POST", s.url + CHAT, {"messages": [U("q")]})[2]
        m2 = [U("q"), {"role": "assistant", "content": "답."}, U("다음")]
        s.script("\n</think>\n\n네.")
        st, h, r = http("POST", s.url + CHAT, {"messages": m2}); e = rows(s, "new")[-1]
        check("kept tokens would not fit in a row, the rendering (without the old reasoning) does: served, rendered", st == 200 and h.get("x-manito-prompt") == "rendered" and len(e["ids"]) <= 120 and len(s.mock.log[0]["ids"]) + 100 > 120, f"{st} {h.get('x-manito-prompt')} {len(e['ids'])}")


def tools():
    print("== tool calls through the API")
    with Stack() as s:
        out = cases["tools_system_user"]["outputs"]
        body = {"messages": cases["tools_system_user"]["body"]["messages"], "tools": TOOLS}
        for mode in ("plain", "stream"):
            for i in (0, 1, 2, 3, 4, 5, 7):
                s.script(out[i]); want = refs["tools_system_user"]["parsed"][i]["message"]
                if mode == "stream": a = assemble(sse(s.url + CHAT, {**body, "stream": True})[2])
                else: r = http("POST", s.url + CHAT, body)[2]; a = from_message(r["choices"][0]["message"], r["choices"][0]["finish_reason"])
                eq(f"{mode} #{i}: tool calls = llama.cpp's", [(c["name"], c["arguments"]) for c in a["tool_calls"]], [(c["function"]["name"], c["function"]["arguments"]) for c in want["tool_calls"]])
                eq(f"{mode} #{i}: text, reasoning, finish", (a["content"], a["reasoning"], a["finish_reason"]), (want["content"], want.get("reasoning_content", ""), "tool_calls"))
                check(f"{mode} #{i}: every call has its own id and valid JSON arguments", len({c["id"] for c in a["tool_calls"]}) == len(a["tool_calls"]) and all(len(c["id"]) >= 8 and isinstance(json.loads(c["arguments"]), dict) for c in a["tool_calls"]))
        s.script(out[2]); ev = sse(s.url + CHAT, {**body, "stream": True})[2]
        tc = [c["delta"]["tool_calls"] for e in ev[:-1] for c in e["choices"] if c["delta"].get("tool_calls")]
        check("streaming: a tool call is sent whole, once it is complete (index, id, type, name, arguments)", len(tc) == 1 and tc[0][0]["index"] == 0 and tc[0][0]["type"] == "function" and tc[0][0]["function"]["name"] == "write_file" and "def greet" in json.loads(tc[0][0]["function"]["arguments"])["content"], str(tc)[:300])
        check("streaming: no piece of the call's raw text leaks into the content", "".join(c["delta"].get("content") or "" for e in ev[:-1] for c in e["choices"]) == "")
        s.script(out[5]); r = http("POST", s.url + CHAT, {**body, "parallel_tool_calls": False})[2]
        eq("parallel_tool_calls false: only the first call", [c["function"]["name"] for c in r["choices"][0]["message"]["tool_calls"]], ["list_files"])
        s.script(out[0]); r = http("POST", s.url + CHAT, {**body, "tool_choice": "none"})[2]
        check("tool_choice none: the text is not parsed into calls", "tool_calls" not in r["choices"][0]["message"] and "<function=read_file>" in r["choices"][0]["message"]["content"])
        s.script(out[0]); st, h, r = http("POST", s.url + CHAT, {**body, "tool_choice": "required"})
        eq("tool_choice required cannot be enforced (no grammar): served, with a warning header", (st, h.get("x-manito-warnings")), (200, "tool_choice-not-enforced"))
        s.script(out[0]); r = http("POST", s.url + CHAT, {"messages": body["messages"]})[2]
        check("without tools in the request nothing is parsed as a call", "tool_calls" not in r["choices"][0]["message"])
        cut = "생각\n</think>\n\n쓰겠습니다.\n\n<tool_call>\n<function=write_file>\n<parameter=path>\nx.py\n</parameter>\n<parameter=content>\nprint(1)\nprint(2)\n" + "print(3)\n" * 50
        s.script(cut, end=False); n = len(v.tokenize(cut)) - 20
        for mode in ("plain", "stream"):
            s.mock.outputs.clear(); s.script(cut, end=False)
            if mode == "stream": a = assemble(sse(s.url + CHAT, {**body, "stream": True, "max_tokens": n})[2])
            else: r = http("POST", s.url + CHAT, {**body, "max_tokens": n})[2]; a = from_message(r["choices"][0]["message"], r["choices"][0]["finish_reason"])
            eq(f"{mode}: a call cut off by max_tokens is withheld (half a file is never written): finish 'length'", (a["tool_calls"], a["content"], a["finish_reason"]), ([], "쓰겠습니다.", "length"))
        s.mock.outputs.clear()
        s.script(out[12]); r = http("POST", s.url + CHAT, body)[2]
        eq("a call to a tool that does not exist is passed on (the caller answers with its own error)", [c["function"]["name"] for c in r["choices"][0]["message"]["tool_calls"]], ["no_such_tool"])
        s.script("<tool_call>\n<function=finish>\n<parameter=summary>\n끝\n</parameter>\n</function>\n</tool_call>")
        r = http("POST", s.url + CHAT, {**body, "chat_template_kwargs": {"enable_thinking": False}})[2]
        eq("thinking off + tool call", (r["choices"][0]["message"]["tool_calls"][0]["function"], r["choices"][0]["finish_reason"]), ({"name": "finish", "arguments": '{"summary":"끝"}'}, "tool_calls"))


def errors():
    print("== bad requests: clear JSON errors, the server keeps running")
    with Stack() as s:
        def bad(name, body, status, needle, path=CHAT, raw=None, headers=None):
            st, _, r = http("POST", s.url + path, raw if raw is not None else body, headers=headers)
            check(f"{name}: HTTP {status}", st == status and isinstance(r, dict) and needle.lower() in r["error"]["message"].lower() and r["error"]["code"] == status and r["error"]["type"], f"{st} {str(r)[:300]}")
        ok = [U("q")]
        bad("body is not JSON", None, 400, "not valid JSON", raw=b"{not json")
        bad("body is a list", [1, 2], 400, "JSON object")
        bad("empty body", None, 400, "not valid JSON", raw=b"")
        bad("invalid UTF-8", None, 400, "not valid JSON", raw=b'{"messages": "\xff\xfe"}')
        bad("no messages", {}, 400, "'messages' is required")
        bad("messages is a string", {"messages": "hi"}, 400, "array")
        bad("messages is empty", {"messages": []}, 500, "No messages")
        bad("a message is not an object", {"messages": ["hi"]}, 400, "object")
        bad("a message without role", {"messages": [{"content": "x"}]}, 400, "role")
        bad("a user message without content", {"messages": [{"role": "user"}]}, 400, "content")
        bad("content is a number", {"messages": [{"role": "user", "content": 5}]}, 400, "content")
        bad("an image part", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, 400, "text only")
        bad("unknown role", {"messages": [U("q"), {"role": "robot", "content": "x"}]}, 500, "Unexpected message role")
        bad("no user message", {"messages": [{"role": "system", "content": "x"}]}, 500, "No user query")
        bad("system message not first", {"messages": [U("q"), {"role": "system", "content": "x"}]}, 500, "System message must be at the beginning")
        bad("tool call arguments are not JSON (the coder retries on 500 + 'parse')", {"messages": [U("q"), {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{broken"}}]}]}, 500, "Failed to parse tool call arguments")
        bad("tools is not a list", {"messages": ok, "tools": {"a": 1}}, 400, "'tools' must be an array")
        bad("a tool without a name", {"messages": ok, "tools": [{"type": "function", "function": {}}]}, 400, "every tool needs")
        bad("max_tokens is text", {"messages": ok, "max_tokens": "many"}, 400, "'max_tokens' must be an integer")
        bad("temperature is text", {"messages": ok, "temperature": "hot"}, 400, "'temperature' must be a number")
        bad("stop is a number", {"messages": ok, "stop": 5}, 400, "'stop' must be")
        bad("stream is text", {"messages": ok, "stream": "yes"}, 400, "'stream' must be")
        bad("n = 2", {"messages": ok, "n": 2}, 400, "n = 1")
        bad("response_format json_schema", {"messages": ok, "response_format": {"type": "json_schema", "json_schema": {"schema": {}}}}, 400, "response_format")
        bad("grammar", {"messages": ok, "grammar": "root ::= \"a\""}, 400, "not supported")
        bad("enable_thinking as text", {"messages": ok, "chat_template_kwargs": {"enable_thinking": "false"}}, 400, "enable_thinking")
        bad("reasoning_effort the template rejects", {"messages": ok, "reasoning_effort": "high"}, 400, "not supported by the chat template")
        bad("tool_choice nonsense", {"messages": ok, "tool_choice": 7}, 400, "tool_choice")
        bad("unknown endpoint", {}, 404, "no such endpoint", path="/v1/embeddings")
        bad("completions without prompt", {}, 400, "'prompt' must be", path="/v1/completions")
        bad("completions with a bad token id", {"prompt": [1, 999999999]}, 400, "'prompt' must be", path="/v1/completions")
        bad("tokenize without content", {}, 400, "'content' must be", path="/tokenize")
        bad("detokenize with text", {"tokens": "abc"}, 400, "'tokens' must be", path="/detokenize")
        st, _, r = http("GET", s.url + "/nothing"); eq("GET unknown path: 404 JSON", (st, r["error"]["type"]), (404, "not_found_error"))
        st, _, r = http("PUT", s.url + CHAT, {"messages": ok}); eq("PUT: 405 JSON", (st, r["error"]["code"]), (405, 405))
        for name, payload in (("no Content-Length", b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n"), ("a huge Content-Length", b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 99999999999\r\n\r\n"),
                              ("a negative Content-Length", b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: -5\r\n\r\n"), ("not HTTP at all", b"\x00\x01\x02 garbage\r\n\r\n"),
                              ("a body shorter than announced, then closed", b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 500\r\n\r\n{\"mess")):
            c = socket.create_connection(("127.0.0.1", s.api_port), timeout=5); c.sendall(payload)
            if "shorter" in name: c.shutdown(socket.SHUT_WR)
            try: answer = c.recv(4096).decode("utf-8", "replace")
            except OSError: answer = ""
            c.close()
            check(f"raw socket, {name}: answered with a 4xx, not a hang or a crash", answer.startswith("HTTP/1.") and answer.split()[1][0] == "4", answer[:80])
        eq("none of the bad requests reached the engine", len(s.mock.log), 0)
        s.script("\n</think>\n\n네.")
        eq("after all that a good request is served", http("POST", s.url + CHAT, {"messages": ok})[2]["choices"][0]["message"]["content"], "네.")
        print("== the engine fails")
        s.mock.fail_next = 1
        st, _, r = http("POST", s.url + CHAT, {"messages": ok}); check("engine answers HTTP 500: our 502 with its message", st == 502 and "rejected" in r["error"]["message"] and "mock failure" in r["error"]["message"], str(r))
        s.mock.garbage_next = 1
        st, _, r = http("POST", s.url + CHAT, {"messages": ok}); check("engine answers nonsense: 502", st == 502 and "could not be read" in r["error"]["message"], str(r))
        s.mock.fail_next = 1
        st, _, ev = sse(s.url + CHAT, {"messages": ok, "stream": True}); check("failure on the first piece of a stream: a proper HTTP error", st == 502 and "error" in ev[0])
        s.mock.outputs.clear(); s.script(LONG)
        seen = []
        def fail_later(e):
            seen.append(e)
            if len(seen) == 2: s.mock.fail_next = 1
        st, _, ev = sse(s.url + CHAT, {"messages": ok, "stream": True}, on_event=fail_later)
        check("failure in the middle of a stream: an error event inside the stream (the coder turns it into a ServerError)", st == 200 and isinstance(ev[-1], dict) and ev[-1].get("error", {}).get("code") == 502, str(ev[-1])[:200])
        s.mock.outputs.clear(); s.script("\n</think>\n\n네.")
        eq("afterwards a good request is served again", http("POST", s.url + CHAT, {"messages": ok})[2]["choices"][0]["message"]["content"], "네.")
    print("== the engine is not running")
    with Stack(start_engine=False) as s:
        st, _, r = http("GET", s.url + "/health"); check("GET /health: 503 (a supervisor's health check must not see 'ready')", st == 503 and r["error"]["type"] == "unavailable_error", str(r))
        eq("GET /v1/models: 503 too (the coder's health check also tries it)", http("GET", s.url + "/v1/models")[0], 503)
        st, _, r = http("POST", s.url + CHAT, {"messages": [U("q")]}); check("chat: 503 with a message that names the engine", st == 503 and "does not answer" in r["error"]["message"], str(r))
        st, _, ev = sse(s.url + CHAT, {"messages": [U("q")], "stream": True}); eq("chat stream: 503", (st, ev[0]["error"]["code"]), (503, 503))
        eq("GET /props still answers (for diagnosis)", (http("GET", s.url + "/props")[0], http("GET", s.url + "/props")[2]["engine_ready"]), (200, False))
        s.mock.start()
        try:
            time.sleep(2.2); s.script("\n</think>\n\n네.")
            eq("once the engine is up the same server serves", (http("GET", s.url + "/health")[0], http("POST", s.url + CHAT, {"messages": [U("q")]})[2]["choices"][0]["message"]["content"]), (200, "네."))
        finally: s.mock.stop()


def queue():
    print("== several requests at once: one after another, never two in the engine")
    with Stack() as s:
        s.mock.token_seconds = 0.002
        results = {}
        def one(i):
            body = {"messages": [U(f"요청 {i} " + "가" * i)], "max_tokens": 20 + 7 * i, "stream": i % 2 == 0}
            if body["stream"]: a = assemble(sse(s.url + CHAT, body, timeout=120)[2]); results[i] = (a["usage"]["completion_tokens"], a["usage"]["prompt_tokens"], a["finish_reason"])
            else: st, _, r = http("POST", s.url + CHAT, body, timeout=120); results[i] = (r["usage"]["completion_tokens"], r["usage"]["prompt_tokens"], r["choices"][0]["finish_reason"])
        threads = [threading.Thread(target=one, args=(i,)) for i in range(8)]
        for t in threads: t.start()
        seen_busy = False
        for _ in range(50):
            st, _, r = http("GET", s.url + "/health"); seen_busy |= st == 200 and r.get("busy") is True; time.sleep(0.01)
        for t in threads: t.join(120)
        want = {i: (20 + 7 * i, len(v.tokenize(T.render(T.normalize_messages([U(f"요청 {i} " + "가" * i)])))), "length") for i in range(8)}
        eq("all 8 requests answered, each with its own token count and prompt", results, want)
        eq("the engine never saw two requests at the same time", s.mock.overlaps, 0)
        seq = rows(s); groups = []
        for e in seq:
            if e["kind"] == "new": groups.append([e])
            else: groups[-1].append(e)
        check("each request's pieces are contiguous (new, continue, continue ... never interleaved)", len(groups) == 8 and sorted(g[-1]["emitted"] for g in groups) == sorted(w[0] for w in want.values()) and all(g[-1]["emitted"] == sum(e["new_tokens"] for e in g) for g in groups), str([(len(g), g[-1]["emitted"]) for g in groups]))
        check("GET /health answers 'busy' while a request runs (without asking the engine)", seen_busy)
    with Stack(queue_timeout=0.3) as s:
        s.mock.token_seconds = 0.02
        t = threading.Thread(target=lambda: http("POST", s.url + CHAT, {"messages": [U("긴 요청")], "max_tokens": 100}, timeout=60)); t.start(); time.sleep(0.2)
        st, _, r = http("POST", s.url + CHAT, {"messages": [U("기다리는 요청")], "max_tokens": 5})
        check("a request that waits longer than --queue-timeout: 503 'busy'", st == 503 and "busy" in r["error"]["message"], f"{st} {r}")
        t.join(60)
        eq("the first request was not disturbed", rows(s)[-1]["emitted"], 100)


def gone():
    print("== the client goes away in the middle (the coder's stop button closes the connection)")
    with Stack() as s:
        s.mock.token_seconds = 0.003
        body = json.dumps({"messages": [U("아주 긴 답")], "stream": True, "max_tokens": 3000}).encode()
        c = socket.create_connection(("127.0.0.1", s.api_port), timeout=30)
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        got = b""
        while got.count(b"data: ") < 3: got += c.recv(65536)
        c.close(); at_close = len(rows(s))
        t0 = time.time()
        while s.api.app.slot.locked() and time.time() - t0 < 30: time.sleep(0.02)
        freed = time.time() - t0; total = rows(s)
        check(f"the loop ends by itself: at most 2 more engine requests after the close (had {at_close}, ended with {len(total)})", len(total) - at_close <= 2 and total[-1]["emitted"] < 600, str([(e["kind"], e["emitted"]) for e in total]))
        check(f"the slot is free again ({freed:.2f} s after the close)", not s.api.app.slot.locked())
        s.mock.token_seconds = 0; s.script("\n</think>\n\n네.")
        st, h, r = http("POST", s.url + CHAT, {"messages": [U("다음 요청")]})
        eq("the next request is served normally and claims no reuse", (st, r["choices"][0]["message"]["content"], r["usage"]["prompt_tokens_details"]["cached_tokens"]), (200, "네.", 0))
        s.mock.token_seconds = 0.003
        body = json.dumps({"messages": [U("스트림 아님")], "max_tokens": 3000}).encode()
        c = socket.create_connection(("127.0.0.1", s.api_port), timeout=30)
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        time.sleep(0.3); c.close(); t0 = time.time()
        while s.api.app.slot.locked() and time.time() - t0 < 30: time.sleep(0.02)
        check("also for a request that is not streaming: stops after the piece that was running", not s.api.app.slot.locked() and rows(s)[-1]["emitted"] <= 1024, str(rows(s)[-1]["emitted"]))


def completions():
    print("== POST /v1/completions (raw prompt, no chat template)")
    with Stack() as s:
        prompt = "def fib(n):\n    "
        s.script("return n if n < 2 else fib(n - 1) + fib(n - 2)\n")
        st, h, r = http("POST", s.url + "/v1/completions", {"prompt": prompt, "max_tokens": 64, "temperature": 0})
        eq("text", (st, r["object"], r["choices"][0]["text"], r["choices"][0]["finish_reason"]), (200, "text_completion", "return n if n < 2 else fib(n - 1) + fib(n - 2)\n", "stop"))
        eq("the row is the prompt's tokens, nothing added", rows(s)[-1]["ids"], v.tokenize(prompt))
        eq("usage", (r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]), (len(v.tokenize(prompt)), rows(s)[-1]["emitted"]))
        s.script("한글 🙂 스트림 " * 20)
        st, h, ev = sse(s.url + "/v1/completions", {"prompt": prompt, "stream": True})
        text = "".join(c["text"] for e in ev[:-1] for c in e["choices"])
        eq("streaming", (text, ev[-2]["choices"][0]["finish_reason"], ev[-1], ev[0]["object"]), ("한글 🙂 스트림 " * 20, "stop", "[DONE]", "text_completion"))
        s.script("abc STOP def")
        r = http("POST", s.url + "/v1/completions", {"prompt": [prompt], "stop": "STOP"})[2]; eq("stop string and a one-element prompt list", (r["choices"][0]["text"], r["choices"][0]["finish_reason"]), ("abc ", "stop"))
        ids = v.tokenize("토큰으로 준 프롬프트")
        s.mock.outputs.clear(); r = http("POST", s.url + "/v1/completions", {"prompt": ids, "max_tokens": 9})[2]
        eq("a prompt given as token ids; max_tokens", (rows(s)[-1]["ids"], r["usage"]["completion_tokens"], r["choices"][0]["finish_reason"]), (ids, 9, "length"))
        s.script("<think>생각</think><|im_start|>답"); r = http("POST", s.url + "/completions", {"prompt": "x"})[2]
        eq("control tokens other than think/tool_call are left out of the text; the path without /v1 works", r["choices"][0]["text"], "<think>생각</think>답")
        r1 = http("POST", s.url + "/v1/completions", {"prompt": "이어 쓰기 시험", "max_tokens": 6})[2]
        ctx = list(s.mock.context)
        r2 = http("POST", s.url + "/v1/completions", {"prompt": ctx + v.tokenize(" 그리고"), "max_tokens": 4})[2]
        eq("a prompt that starts with the kept context is a cache hit here too", (rows(s, "new")[-1]["cache_hit"], r2["usage"]["prompt_tokens_details"]["cached_tokens"]), (True, len(ctx) - 1))


def cli():
    print("== the server as its own process (started and stopped by this test through its Popen object)")
    m = mock_engine.MockEngine(8817).start()
    env = {k: val for k, val in os.environ.items() if not k.startswith("MANITO_")}
    cmd = [sys.executable, "-I", f"{ROOT}/server/manito_api.py", "--package", "build/serve/best_c16k", "--engine-url", "http://127.0.0.1:8817", "--port", "8816", "--chunk-tokens", "8,16"]
    has_pkg = os.path.exists(f"{ROOT}/build/serve/best_c16k/src/manifest.json")
    if not has_pkg: cmd[3:5] = ["--context", "16384", "--max-prompt", "3584"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, env=env, cwd=ROOT)
    try:
        url = "http://127.0.0.1:8816"; up = False
        for _ in range(100):
            if p.poll() is not None: break
            try:
                if http("GET", url + "/health", timeout=2)[0] == 200: up = True; break
            except Exception: time.sleep(0.1)  # noqa: BLE001
        check("started and healthy", up, f"exit {p.poll()}")
        if up:
            st, _, r = http("GET", url + "/v1/models"); eq("limits read from the package manifest", (r["data"][0]["meta"]["n_ctx"], r["data"][0]["meta"]["max_prompt"]), (16384, 3584))
            m.outputs.append(v.tokenize("\n</think>\n\n프로세스로도 됩니다.") + [END])
            a = assemble(sse(url + CHAT, {"messages": [U("q")], "stream": True})[2])
            eq("chat through the child process; --chunk-tokens 8,16 used", (a["content"], [e["max_new"] for e in m.log][:2]), ("프로세스로도 됩니다.", [8, 16][:len(m.log)]))
            maps = open(f"/proc/{p.pid}/maps").read().lower()
            check("the server process has no Vulkan / GPU library loaded", not any(k in maps for k in ("libvulkan", "ggml-vulkan", "radeonsi", "/dev/dri")))
            rss = int(next(line for line in open(f"/proc/{p.pid}/status") if line.startswith("VmRSS")).split()[1]) // 1024
            check(f"the server process uses little memory ({rss} MiB)", rss < 600)
    finally:
        p.terminate()
        try: out, err = p.communicate(timeout=20)
        except subprocess.TimeoutExpired: out, err = b"", b"(did not stop in 20 s)"
        m.stop()
    check("stopped by terminate()", p.returncode is not None, str(p.returncode))
    check("start-up banner names address, engine and limits", b"http://127.0.0.1:8816/v1" in out and b"16384" in out and b"3584" in out, out.decode()[:400])
    for name, args, needle in (("port 80 (below 1024)", ["--context", "4096", "--max-prompt", "3584", "--port", "80"], "not allowed"),
                               ("no package and no sizes", ["--port", "8816"], "--package"), ("a package that does not exist", ["--package", "build/serve/does_not_exist", "--port", "8816"], "cannot read"),
                               ("bad --chunk-tokens", ["--context", "4096", "--max-prompt", "3584", "--port", "8816", "--chunk-tokens", "0,x"], "--chunk-tokens"),
                               ("a model file that does not exist", ["--context", "4096", "--max-prompt", "3584", "--port", "8816", "--gguf", "/nonexistent.gguf"], "not found"),
                               ("a host other than this machine", ["--context", "4096", "--max-prompt", "3584", "--port", "8816", "--host", "0.0.0.0"], "local machine")):
        r = subprocess.run([sys.executable, "-I", f"{ROOT}/server/manito_api.py"] + args, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, env=env, cwd=ROOT)
        check(f"refuses to start with {name}", r.returncode != 0 and needle in (r.stderr + r.stdout), f"exit {r.returncode}: {(r.stderr + r.stdout)[-300:]}")


SECTIONS = dict(basics=basics, chat=chat, stream=stream, stop=stop, limits=limits, turns=turns, tools=tools, errors=errors, queue=queue, gone=gone, completions=completions, cli=cli)
if __name__ == "__main__":
    for name in (sys.argv[1:] or list(SECTIONS)):
        SECTIONS[name]()
    finish("API server")

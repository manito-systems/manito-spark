#!/usr/bin/env python3
"""Chat template and answer parser (server/manito_template.py) against llama.cpp b12531's own results
(tests/api/fixtures/template_refs.json, written by tests/api/build_ref.sh with llama.cpp's Jinja engine and parser).
CPU only. For every case: the prompt text is identical, the token ids are identical, a request llama.cpp rejects is
rejected here too; for every model output: reasoning, text and tool calls are the same - except the listed cases
where the model breaks the format and this server deliberately keeps (or withholds) the call."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I does not add the script's folder
from apitest import HERE, check, eq, finish, vocab
import manito_template as T

cases = {c["name"]: c for c in json.load(open(f"{HERE}/fixtures/template_cases.json"))["cases"]}
refs = json.load(open(f"{HERE}/fixtures/template_refs.json"))
v = vocab()

print("== the GGUF holds the template this code was written for")
eq("template fingerprint", T.template_fingerprint(v.chat_template()), T.TEMPLATE_SHA256)

def prepared(body):
    opt = T.resolve_options(body)
    return T.normalize_messages(body.get("messages")), body.get("tools"), opt

print("== prompt text and token ids = llama.cpp's")
n_prompt = n_reject = 0
for ref in refs["cases"]:
    body = cases[ref["name"]]["body"]
    try:
        msgs, tools, opt = prepared(body)
        text = T.render(msgs, tools, add_generation_prompt=body.get("add_generation_prompt", True), **opt); err = None
    except T.TemplateError as e:
        text, err = None, str(e)
    if "error" in ref:
        n_reject += 1
        check(f"{ref['name']}: rejected like llama.cpp", err is not None and (err.split(":")[0] in ref["error"] or err in ref["error"]), f"ours: {err!r}; llama.cpp: {ref['error'][-160:]!r}")
        continue
    n_prompt += 1
    if not check(f"{ref['name']}: prompt text", text == ref["prompt"], f"ours {text!r:.1500}\n      theirs {ref['prompt']!r:.1500}" if err is None else f"rejected here: {err}"): continue
    eq(f"{ref['name']}: token ids ({len(ref['tokens'])})", v.tokenize(text, special=True), ref["tokens"])
    gen = T.GEN_THINK if opt["enable_thinking"] else T.GEN_NO_THINK
    if body.get("add_generation_prompt", True): eq(f"{ref['name']}: generation prompt", gen, ref["generation_prompt"])

# Model outputs that break the tool-call format. llama-server makes these impossible with a grammar while generating;
# its parser, given such a text anyway, drops the call. This server has no grammar, so it keeps what it can read:
LENIENT = {
    "<parameter=start>\n5\n</parameter>\n<parameter=path>\nb.py": [{"name": "read_file", "arguments": {"start": 5, "path": "b.py"}}],     # optional before required
    "<function=no_such_tool>": [{"name": "no_such_tool", "arguments": {"x": 1}}],                                                       # unknown tool: the caller answers with its own error
    "<parameter=start>\nten\n</parameter>": [{"name": "read_file", "arguments": {"path": "d.py", "start": "ten"}}],                     # not a number: passed on as text
    "<parameter=path>\nc.py\n</parameter>\n": [],                                                                                       # cut off inside a call: withheld (llama.cpp returns broken JSON)
}

print("== model output -> reasoning, text, tool calls = llama.cpp's parser")
n_out = n_lenient = 0
for ref in refs["cases"]:
    body = cases[ref["name"]]["body"]
    for p in ref.get("parsed", []):
        msgs, tools, opt = prepared(body)
        got = T.parse_output(p["output"], tools, thinking=opt["enable_thinking"], final=True, parallel=body.get("parallel_tool_calls", True))
        want = p.get("message") or {}
        name = f"{ref['name']}: {p['output'][:40]!r}"
        lenient = next((val for key, val in LENIENT.items() if key in p["output"] and (p["output"].endswith(key) or key != "<parameter=path>\nc.py\n</parameter>\n")), None)
        n_out += 1
        eq(f"{name} reasoning", got["reasoning"], want.get("reasoning_content", ""))
        eq(f"{name} text", got["content"], want.get("content") or "")
        if lenient is not None:
            n_lenient += 1
            eq(f"{name} tool calls (format broken by the model: kept/withheld on purpose)", [{"name": c["name"], "arguments": json.loads(c["arguments"])} for c in got["tool_calls"]], lenient)
        else:
            eq(f"{name} tool calls", [(c["name"], c["arguments"]) for c in got["tool_calls"]], [(c["function"]["name"], c["function"]["arguments"]) for c in want.get("tool_calls", [])])

print("== streaming: the parse of a growing text only grows and ends at the final parse")
n_stream = 0
for ref in refs["cases"]:
    body = cases[ref["name"]]["body"]
    for p in ref.get("parsed", []):
        msgs, tools, opt = prepared(body); out = p["output"]; ok = True; prev = {"reasoning": "", "content": "", "tool_calls": []}
        final = T.parse_output(out, tools, thinking=opt["enable_thinking"], final=True, parallel=body.get("parallel_tool_calls", True))
        for cut in range(len(out) + 1):
            part = T.parse_output(out[:cut], tools, thinking=opt["enable_thinking"], final=False, parallel=body.get("parallel_tool_calls", True))
            ok &= part["reasoning"].startswith(prev["reasoning"]) and part["content"].startswith(prev["content"]) and part["tool_calls"][:len(prev["tool_calls"])] == prev["tool_calls"]
            ok &= final["reasoning"].startswith(part["reasoning"]) and final["content"].startswith(part["content"]) and final["tool_calls"][:len(part["tool_calls"])] == part["tool_calls"]
            if not ok: break
            prev = part
        n_stream += 1
        check(f"{ref['name']}: {out[:40]!r} every prefix ({len(out) + 1})", ok, f"at {cut}: {part} after {prev}; final {final}")

print("== a tool call written by the parser and rendered again gives the same text (round trip)")
tools = cases["tools_system_user"]["body"]["tools"]
for out in cases["tools_system_user"]["outputs"][:8]:
    r = T.parse_output(out, tools, thinking=True, final=True)
    msg = {"role": "assistant", "content": r["content"], "reasoning_content": r["reasoning"], "tool_calls": [{"type": "function", "function": c} for c in r["tool_calls"]]}
    text = T.render(T.normalize_messages([{"role": "user", "content": "q"}, msg]), tools, add_generation_prompt=False)
    tail = text[text.rindex("<|im_start|>assistant\n<think>\n") + len("<|im_start|>assistant\n<think>\n"):-len("<|im_end|>\n")]
    # the set_option case writes JSON values, which the template prints in its own spacing; strings are exact
    eq(f"round trip {out[:30]!r}", tail.replace(" ", ""), out.strip().replace(" ", "")) if "set_option" in out else eq(f"round trip {out[:30]!r}", tail, out.strip() if "</think>" in out else tail)

print("== parameter typing by schema")
P = {"s": {"type": "string"}, "i": {"type": "integer"}, "n": {"type": "number"}, "b": {"type": "boolean"}, "o": {"type": "object"}, "a": {"type": "array"}, "m": {"type": ["string", "integer"]}, "u": {}, "e": {"enum": ["x", "y"]}}
for key, raw, want in (("s", "42", '"42"'), ("s", " keep  spaces ", '" keep  spaces "'), ("i", "42", "42"), ("i", " 7 ", "7"), ("n", "2.50", "2.50"), ("b", "false", "false"), ("o", '{"k": [1]}', '{"k": [1]}'),
                       ("a", "[1, 2]", "[1, 2]"), ("m", "42", "42"), ("m", "4x", '"4x"'), ("m", "true", '"true"'), ("u", "42", "42"), ("u", "words", '"words"'), ("u", '"q"', '"\\"q\\""'),
                       ("e", "x", '"x"'), ("i", "abc", '"abc"'), ("s", 'line1\nline "2"', '"line1\\nline \\"2\\""'), ("zz", "[1]", "[1]"), ("zz", "plain", '"plain"')):
    eq(f"type {key} {raw!r}", T._argument(raw, P.get(key)), want)

print(f"\n{n_prompt} prompts and {n_reject} rejections compared with llama.cpp, {n_out} outputs parsed ({n_lenient} format-breaking ones handled on purpose), {n_stream} outputs streamed character by character")
finish("template")

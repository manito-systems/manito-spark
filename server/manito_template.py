#!/usr/bin/env python3
"""The chat template of Qwen3.8-27B (the Jinja text stored in the GGUF, tokenizer.chat_template) written out in
Python, and the parser for what the model answers (reasoning, text, tool calls).

Third-party text: the prompt format and the instruction strings in this file (the reasoning-effort texts and the
tool-calling instructions) come from Qwen's chat template for Qwen3.8-27B (Qwen/Qwen3.8-27B, chat_template.jinja;
Copyright 2026 Alibaba Cloud), licensed under the Apache License 2.0 - see licenses/Qwen-Apache-2.0.txt.
Modified by the MANITO Spark Authors: the Jinja template was rewritten in Python; the instruction strings are kept
as in the template.

There is no Jinja engine on this machine, so this file implements THIS template only. It is checked against
llama.cpp b12531's own rendering and parsing: tests/api/llama_ref.cpp runs llama.cpp's template engine and its
parser for this template (common/parsers/qwen3-coder.cpp) on the cases of tests/api/fixtures/template_cases.json;
tests/api/test_template.py compares this file with the stored results (prompt text, token ids, parsed messages).
`template_fingerprint()` lets the server check at start that the GGUF still holds the template this was written for.

Prompt (render):
  system block   reasoning instruction (thinking on: effort xhigh/low), tool definitions as JSON lines, system text
  user           <|im_start|>user\\n...<|im_end|>\\n
  assistant      <|im_start|>assistant\\n<think>\\n{reasoning}\\n</think>\\n\\n{text}{tool calls}<|im_end|>\\n
  tool results   grouped into one user turn as <tool_response>\\n...\\n</tool_response>
  generation     <|im_start|>assistant\\n<think>\\n          (thinking off: <think>\\n\\n</think>\\n\\n)
Answer (parse_output), the model's text after the generation prompt:
  {reasoning}\\n</think>\\n\\n{text}\\n\\n<tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nVALUE\\n</parameter>\\n</function>\\n</tool_call>
"""
import hashlib, json, re

WS = " \t\n\r\f\v"   # what the template's `trim` removes in llama.cpp (C isspace)
TEMPLATE_SHA256 = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"   # sha256 of tokenizer.chat_template in Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
EFFORT_TEXT = {
    "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
    "low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
    "medium": "",
}
EFFORT_REJECTED = ("minimal", "high", "max")   # llama.cpp's caps for this template: reasoning_effort_rejected
TOOLS_HEAD = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
TOOLS_TAIL = ("\n</tools>"
              "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
              "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
              "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n"
              "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
              "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")
GEN_THINK = "<|im_start|>assistant\n<think>\n"
GEN_NO_THINK = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class TemplateError(Exception):
    """The request cannot be rendered (the template or llama-server would reject it too). `status`: HTTP code llama-server uses."""

    def __init__(self, message, status=400):
        super().__init__(message); self.status = status


def template_fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tojson(value):
    """The template's `tojson` as llama.cpp renders it: ", " and ": " separators, no ASCII escaping, key order kept."""
    return json.dumps(value, ensure_ascii=False)


def _text(content, what):
    if content is None: return ""
    if isinstance(content, str): return content
    if isinstance(content, list):
        out = []
        for part in content:
            if not isinstance(part, dict) or "type" not in part: raise TemplateError(f"Missing content part type: {json.dumps(part, ensure_ascii=False)[:200]}")
            if part["type"] != "text": raise TemplateError(f"Unsupported content part type: {json.dumps(part['type'])} (this server handles text only)")
            if not isinstance(part.get("text"), str): raise TemplateError("A text content part needs a string 'text'")
            out.append(part["text"])
        return "".join(out)
    raise TemplateError(f"Invalid 'content' type in a {what} message: expected string or array")


def normalize_messages(messages):
    """The request's messages in one plain form: [{"role", "content": str, "reasoning": str, "tool_calls": [(name, args dict)]}].
    Follows llama-server (oaicompat_chat_params_parse, common_chat_msgs_parse_oaicompat): same checks, same errors."""
    if not isinstance(messages, list): raise TemplateError("Expected 'messages' to be an array")
    out = []
    for m in messages:
        if not isinstance(m, dict): raise TemplateError("Expected 'message' to be an object")
        if "role" not in m or not isinstance(m["role"], str): raise TemplateError("Missing 'role' in message")
        role = "system" if m["role"] == "developer" else m["role"]
        if role != "assistant" and "content" not in m: raise TemplateError("All non-assistant messages must contain 'content'")
        if role == "assistant" and "content" not in m and "tool_calls" not in m: raise TemplateError("Assistant message must contain either 'content' or 'tool_calls'!")
        calls = []
        if m.get("tool_calls") is not None:
            if not isinstance(m["tool_calls"], list): raise TemplateError("Expected 'tool_calls' to be an array")
            for c in m["tool_calls"]:
                if not isinstance(c, dict) or c.get("type", "function") != "function" or not isinstance(c.get("function"), dict): raise TemplateError("Unsupported tool call (expected type 'function' with a 'function' object)")
                f = c["function"]
                if not isinstance(f.get("name"), str): raise TemplateError("Missing tool call name")
                args = f.get("arguments", {})
                if isinstance(args, str):
                    try: args = json.loads(args)
                    except ValueError as e: raise TemplateError(f"Failed to parse tool call arguments as JSON: {e}", status=500) from None
                if not isinstance(args, dict): raise TemplateError("Failed to parse tool call arguments as JSON: expected an object", status=500)
                calls.append((f["name"], args))
        reasoning = m.get("reasoning_content")
        out.append({"role": role, "content": _text(m.get("content"), role), "reasoning": reasoning if isinstance(reasoning, str) else "", "tool_calls": calls})
    return out


def resolve_options(body):
    """Template switches of a request, the way llama-server resolves them: chat_template_kwargs, then the top-level
    reasoning_effort. Returns {"enable_thinking": bool, "reasoning_effort": str or None, "preserve_thinking": bool or None}."""
    kw = body.get("chat_template_kwargs") or {}
    if not isinstance(kw, dict): raise TemplateError("'chat_template_kwargs' must be an object")
    thinking = True
    if "enable_thinking" in kw:
        if isinstance(kw["enable_thinking"], bool): thinking = kw["enable_thinking"]
        elif isinstance(kw["enable_thinking"], str): raise TemplateError('invalid type for "enable_thinking" (expected boolean, got string)')
    effort = kw.get("reasoning_effort")
    if "reasoning_effort" in body:
        top = body["reasoning_effort"]
        if not isinstance(top, str): raise TemplateError("'reasoning_effort' must be a string")
        if top == "none": thinking, effort = False, None
        elif top:
            if top in EFFORT_REJECTED: raise TemplateError(f'reasoning_effort "{top}" is not supported by the chat template, supported levels: low, medium, xhigh')
            effort = top
    preserve = kw.get("preserve_thinking")
    return {"enable_thinking": thinking, "reasoning_effort": effort, "preserve_thinking": preserve if isinstance(preserve, bool) else None}


def render(messages, tools=None, enable_thinking=True, reasoning_effort=None, preserve_thinking=None, add_generation_prompt=True):
    """Prompt text for normalized messages (normalize_messages). Raises TemplateError where the template raises."""
    if not messages: raise TemplateError("No messages provided.", status=500)
    instructions = ""
    if enable_thinking:
        effort = "xhigh" if reasoning_effort is None else reasoning_effort
        if effort not in EFFORT_TEXT: raise TemplateError(f"Unexpected reasoning effort {effort}. Supported types are xhigh (default), medium, and low.", status=500)
        instructions = EFFORT_TEXT[effort]
    out = []
    first_system = messages[0]["content"].strip(WS) if messages[0]["role"] == "system" else None
    if isinstance(tools, list) and tools:
        out.append("<|im_start|>system\n" + (instructions + "\n\n" if instructions else "") + TOOLS_HEAD + "".join("\n" + tojson(t) for t in tools) + TOOLS_TAIL)
        if first_system: out.append("\n\n" + first_system)
        out.append("<|im_end|>\n")
    elif first_system:
        out.append("<|im_start|>system\n" + (instructions + "\n\n" if instructions else "") + first_system + "<|im_end|>\n")
    elif instructions:
        out.append("<|im_start|>system\n" + instructions + "<|im_end|>\n")
    last_query = None   # the last user message that is not a tool response
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            c = messages[i]["content"].strip(WS)
            if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")): last_query = i; break
    if last_query is None: raise TemplateError("No user query found in messages.", status=500)
    n = len(messages)
    for i, m in enumerate(messages):
        content, role = m["content"].strip(WS), m["role"]
        if role == "system":
            if i: raise TemplateError("System message must be at the beginning.", status=500)
        elif role == "user":
            out.append("<|im_start|>user\n" + content + "<|im_end|>\n")
        elif role == "assistant":
            if preserve_thinking is None or preserve_thinking or i > last_query:
                out.append("<|im_start|>assistant\n<think>\n" + m["reasoning"].strip(WS) + "\n</think>\n\n" + content)
            else:
                out.append("<|im_start|>assistant\n" + content)
            for k, (name, args) in enumerate(m["tool_calls"]):
                out.append(("\n\n" if content else "") + "<tool_call>\n<function=" + name + ">\n" if k == 0 else "\n<tool_call>\n<function=" + name + ">\n")
                for key, value in args.items():
                    out.append("<parameter=" + key + ">\n" + (value if isinstance(value, str) else tojson(value)) + "\n</parameter>\n")
                out.append("</function>\n</tool_call>")
            out.append("<|im_end|>\n")
        elif role == "tool":
            if i and messages[i - 1]["role"] != "tool": out.append("<|im_start|>user")
            out.append("\n<tool_response>\n" + content + "\n</tool_response>")
            if i == n - 1 or messages[i + 1]["role"] != "tool": out.append("<|im_end|>\n")
        else:
            raise TemplateError("Unexpected message role.", status=500)
    if add_generation_prompt: out.append(GEN_THINK if enable_thinking else GEN_NO_THINK)
    return "".join(out)


# ---------------------------------------------------------------- the model's answer -> message

THINK_ENDS = ("\n</think>", "</think>")
CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"
_FUNCTION = re.compile(r"\s*<function=([^>\n]*)>[ \t]*\n?")
_PARAMETER = re.compile(r"\s*<parameter=([^>\n]*)>[ \t]*\n?")
_FUNCTION_END = re.compile(r"\s*</function>")
_SOFT_PARAMETER_END = re.compile(r"\n?</parameter>\s*(?=<parameter=|</function>)")


def _held(text, markers):
    """Length of the longest end of `text` that is the beginning (not the whole) of one of the markers."""
    best = 0
    for m in markers:
        for k in range(min(len(m) - 1, len(text)), best, -1):
            if text.endswith(m[:k]): best = k; break
    return best


def _schema_types(schema):
    """JSON types a parameter may have: a set, or None when the schema does not say (anything goes)."""
    if not isinstance(schema, dict): return None
    t = schema.get("type")
    if isinstance(t, str): return {t}
    if isinstance(t, list) and t: return set(t)
    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        names = {str: "string", bool: "boolean", int: "integer", float: "number", dict: "object", list: "array", type(None): "null"}
        return {names[type(v)] for v in schema["enum"]}
    return None


def _json_kind(value):
    return ("boolean" if isinstance(value, bool) else "integer" if isinstance(value, int) else "number" if isinstance(value, float) else "object" if isinstance(value, dict)
            else "array" if isinstance(value, list) else "null" if value is None else "string")


def _argument(raw, schema):
    """One parameter's text -> its JSON text. llama.cpp's rule: a parameter whose schema allows only strings is taken
    as it is; one that allows no string must be JSON; otherwise JSON is tried first (object, array, number, boolean,
    null) and the text is kept as a string when that fails. Here a value that should be JSON but is not also stays
    a string (llama-server prevents that case with a grammar; this server has none)."""
    types = _schema_types(schema)
    if types == {"string"}: return json.dumps(raw, ensure_ascii=False)
    text = raw.strip(WS)
    try: value = json.loads(text)
    except ValueError: return json.dumps(raw, ensure_ascii=False)
    kind = _json_kind(value)
    if kind == "string": return json.dumps(raw, ensure_ascii=False)     # a quoted text is not a typed value: kept as written
    if types is None or "string" not in types: return text              # the model's own JSON text, as llama.cpp keeps it
    if kind in types or (kind in ("integer", "number") and types & {"integer", "number"}): return text
    return json.dumps(raw, ensure_ascii=False)


def _parse_call(text, pos, schemas):
    """A tool call starting at text[pos:] (just after <tool_call>). Returns (call or None, end position, complete)."""
    m = _FUNCTION.match(text, pos)
    if not m: return None, pos, False
    name = m.group(1).strip(WS); pos = m.end(); parts = []
    props = ((schemas.get(name) or {}).get("properties") or {}) if isinstance(schemas.get(name), dict) else {}
    while True:
        e = _FUNCTION_END.match(text, pos)
        if e: pos = e.end(); break
        p = _PARAMETER.match(text, pos)
        if not p: return None, pos, False
        key, start = p.group(1).strip(WS), p.end()
        if text.startswith("</parameter>", start):          # an empty value written without its blank line
            end = start; pos = start + len("</parameter>")
        else:
            end = text.find("\n</parameter>\n", start)
            if end >= 0: pos = end + len("\n</parameter>\n")
            else:                                             # the closing tag without the line break after it
                soft = _SOFT_PARAMETER_END.search(text, start)
                if soft is None: return None, pos, False
                end, pos = soft.start(), soft.end()
        parts.append((key, _argument(text[start:end], props.get(key))))
    seen, items = set(), []
    for key, value in reversed(parts):   # a repeated parameter: the last one counts
        if key not in seen: seen.add(key); items.append((key, value))
    arguments = "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + v for k, v in reversed(items)) + "}"
    rest = text[pos:].lstrip(WS)
    closed = rest.startswith(CALL_CLOSE)
    if closed: pos = len(text) - len(rest) + len(CALL_CLOSE)
    return {"name": name, "arguments": arguments}, pos, closed


def parse_output(text, tools=None, thinking=True, final=True, parallel=True, tool_choice="auto"):
    """What the model wrote after the generation prompt -> {"reasoning", "content", "tool_calls": [{"name", "arguments"}],
    "open_call": bool, "in_reasoning": bool}.

    With final=False (more text will come) only the part that can no longer change is returned, so the values of
    successive calls on a growing text only grow: a streaming server sends the difference. A tool call appears once
    it is complete. With final=True an unfinished tool call is NOT returned (open_call tells): half a file must not
    be written; llama-server would return its broken arguments instead.

    Same reading as llama.cpp's parser for this template; where the model breaks the format (unknown tool, wrong
    order, wrong type) llama-server relies on its grammar to make that impossible and its parser drops the call -
    here the call is kept and the caller sees it."""
    schemas = {}
    for t in tools or []:
        f = t.get("function") if isinstance(t, dict) else None
        if isinstance(f, dict) and isinstance(f.get("name"), str): schemas[f["name"]] = f.get("parameters")
    use_tools = bool(tools) and tool_choice != "none"
    reasoning, pos = "", 0
    if thinking:
        body = text.lstrip(WS); lead = len(text) - len(body)
        ends = THINK_ENDS + (CALL_OPEN,)
        hits = [(body.find(e), -len(e), e) for e in ends if body.find(e) >= 0]
        if not hits:   # still thinking; while streaming the last characters may be the start of "\n</think>"
            keep = len(body) if final else len(body) - _held(body, ends)
            return {"reasoning": body[:keep], "content": "", "tool_calls": [], "open_call": False, "in_reasoning": True}
        at, _, end = min(hits)
        reasoning = body[:at]; pos = lead + at + (0 if end == CALL_OPEN else len(end))
    rest = text[pos:].lstrip(WS)   # white space between the think block and the answer is not part of the answer
    calls, open_call = [], False
    if not use_tools:
        content = rest
    else:
        at = rest.find(CALL_OPEN)
        if at < 0:
            content = rest if final else rest[:len(rest) - _held(rest, ("\n\n" + CALL_OPEN, "\n" + CALL_OPEN, CALL_OPEN))]
        else:
            cut = at - (2 if rest[:at].endswith("\n\n") else 1 if rest[:at].endswith("\n") else 0)
            content = rest[:cut]; p = at
            while p >= 0 and rest.startswith(CALL_OPEN, p):
                call, end, closed = _parse_call(rest, p + len(CALL_OPEN), schemas)
                if call is None or (not closed and not final):
                    # not a finished call: while streaming wait for more text; at the end it is dropped (kept once </function> was reached)
                    open_call = True; break
                calls.append(call)
                if not parallel: break
                nxt = rest[end:].lstrip(WS)
                p = len(rest) - len(nxt) if nxt.startswith(CALL_OPEN) else -1
    return {"reasoning": reasoning, "content": content, "tool_calls": calls, "open_call": open_call, "in_reasoning": False}

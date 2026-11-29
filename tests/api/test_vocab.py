#!/usr/bin/env python3
"""Vocabulary binding (server/manito_vocab.py): CPU only, vocabulary only.
Round trips (Korean, code, emoji), control tokens, never half a character while streaming, little memory, no GPU library."""
import os, resource, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I does not add the script's folder
from apitest import check, eq, finish, vocab
import manito_vocab

v = vocab()
print("== loading: vocabulary only, CPU backend only")
maps = open("/proc/self/maps").read()
libs = sorted({line.split("/")[-1] for line in maps.splitlines() if ".so" in line and ("ggml" in line or "llama" in line)})
check("only the CPU backend library is loaded", any("ggml-cpu" in x for x in libs) and not any("vulkan" in x.lower() or "rpc" in x.lower() for x in libs), str(libs))
check("no Vulkan / GPU driver library in the process", not any(k in maps.lower() for k in ("libvulkan", "radeonsi", "libdrm", "/dev/dri", "renderd")), "a GPU library or device is mapped")
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
check(f"memory after loading is small ({rss} MiB)", rss < 600, f"{rss} MiB")
eq("vocabulary size", v.n_tokens, 248320)
check("chat template present", (v.chat_template() or "").startswith("{%- set image_count"))

print("== text -> ids -> text")
TEXTS = {
    "korean": "안녕하세요, 마니또 코더입니다. 오늘은 무엇을 도와드릴까요? 한글·한자(漢字)·가나(かな)도 섞어 봅니다.",
    "code": "def f(x):\n    \"\"\"doc\"\"\"\n    if x < 1 and x != 0:\n\t\treturn {'a': [1, 2.5e-3], \"b\": None}  # 주석\n    return f\"{x:>08.3f}\" + '\\n'\n",
    "emoji": "🙂 한 글자, 👨‍👩‍👧‍👦 묶음, 🇰🇷 국기, 👍🏽 피부색, ✈️ 변형 선택자",
    "whitespace": "  두 칸 들여쓰기\n\n\n세 줄 띄움\t탭\r\n윈도우 줄바꿈   끝 공백  ",
    "symbols": "<html>&amp;</html> ∑∫√ ≤≥ → ← “따옴표” ‘작은’ … — ₩1,000 ½ ①②③ \\ / | ~ ` ^",
    "empty": "",
    "one_char": "가",
    "long": "가나다라마바사 abc 123 !? " * 300,
}
for name, text in TEXTS.items():
    ids = v.tokenize(text)
    eq(f"{name}: round trip ({len(ids)} tokens)", v.detokenize(ids), text)
ids = v.tokenize("<|im_start|>user\n안녕<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
eq("control tokens become single ids", [t for t in ids if t >= 248044], [248045, 248046, 248045, 248068, 248069])
eq("control tokens as plain text when special=False", v.detokenize(v.tokenize("<|im_end|>", special=False)), "<|im_end|>")
check("special=False does not produce the control id", 248046 not in v.tokenize("<|im_end|>", special=False))
eq("end tokens", [v.is_end(248046), v.is_end(248044), v.is_end(198)], [True, True, False])
eq("token_id", [v.token_id("<|im_end|>"), v.token_id("<tool_call>"), v.token_id("</tool_call>"), v.token_id("not one token")], [248046, 248058, 248059, None])
try: v.piece(10 ** 7); bad = False
except manito_vocab.VocabError: bad = True
check("an id outside the vocabulary is refused, not crashed on", bad)

print("== streaming token by token: only whole characters, nothing lost")
for name in ("korean", "emoji", "code", "symbols"):
    ids = v.tokenize(TEXTS[name]); s = manito_vocab.Utf8Stream(); parts = [s.feed(v.piece(t)) for t in ids] + [s.flush()]
    split = sum(1 for t in ids if v.piece(t).decode("utf-8", "replace").count("\ufffd"))
    check(f"{name}: token by token = whole text, no broken character ({split} tokens end inside a character)", "".join(parts) == TEXTS[name] and not any("\ufffd" in p for p in parts))
data = TEXTS["emoji"].encode()
s = manito_vocab.Utf8Stream(); parts = [s.feed(data[i:i + 1]) for i in range(len(data))] + [s.flush()]
check("byte by byte: every piece is whole characters", "".join(parts) == TEXTS["emoji"] and not any("\ufffd" in p for p in parts))
for step in (2, 3, 5, 7):
    s = manito_vocab.Utf8Stream(); parts = [s.feed(data[i:i + step]) for i in range(0, len(data), step)] + [s.flush()]
    check(f"{step} bytes at a time", "".join(parts) == TEXTS["emoji"] and not any("\ufffd" in p for p in parts))
s = manito_vocab.Utf8Stream()
eq("an unfinished character at the very end is reported once, as the replacement character", s.feed("가".encode()[:2]) + s.flush(), "\ufffd")
s = manito_vocab.Utf8Stream()
eq("invalid bytes do not block the stream", s.feed(b"\xff\xfeabc") + s.flush(), "\ufffd\ufffdabc")
finish("vocabulary")

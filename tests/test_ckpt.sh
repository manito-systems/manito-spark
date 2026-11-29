#!/usr/bin/env bash
# Prefix checkpoints (kernels/ckpt.loom, engine/gen_serve.py --ckpt-slots): the kernels compile for gfx1201, the stage
# generator wires them in only when asked, the request flag layout and the save policy.  No GPU.
# (What a restore computes is checked on the GPU: tools/serve_test.py ckpt, tests/api/ckpt_api_check.py.)
#   usage: bash tests/test_ckpt.sh   (about 1 minute)
set -uo pipefail
cd "$(dirname "$0")/.."
B=third_party/loom-venv/bin; O=build/test_ckpt; mkdir -p $O; fail=0
for k in manito_ckpt_clear manito_ckpt_select manito_ckpt_begin manito_ckpt_plan_end manito_ckpt_plan_at manito_ckpt_store manito_ckpt_load manito_ckpt_report; do
  r=$($B/loom-compile kernels/ckpt.loom --target=amdgpu:gfx1201 --root=@$k --output=$O/k.bin 2>&1 | head -3 | cut -c1-300)
  if [ -n "$r" ]; then echo "  $k: $r"; fail=1; else echo "  $k compiles"; fi
done
COMMON="--windows-per-block 1 --cache-capacity 2048 --max-output 2048 --max-prompt 2000 --verify-attention rows --draft-vocab nf64k --cache --wide-rows 8 --sampling --prefill-rows 128 --prefill-rows2 64 --prefill-wide 2 --prefill-attention matrix"
rm -rf $O/off $O/on
python3 -I engine/gen_serve.py --out $O/off $COMMON > /dev/null && python3 -I engine/gen_serve.py --out $O/on $COMMON --ckpt-slots 2 > /dev/null || { echo "  generator failed"; fail=1; }
python3 -I - $O <<'PY' || fail=1
import json, re, sys
o = sys.argv[1]
off, on = open(f"{o}/off/mtp/manito_serve.loom").read(), open(f"{o}/on/mtp/manito_serve.loom").read()
m0, m1 = json.load(open(f"{o}/off/manifest.json")), json.load(open(f"{o}/on/manifest.json"))
assert "ckpt" not in off and "ckpt_slots" not in m0, "a package without --ckpt-slots must not mention checkpoints"
assert m1["ckpt_slots"] == 2 and m1["roots"][-1] == ["ckpt_slots", 2 * m1["ckpt_slot_bytes"]] and m1["ckpt_slot_bytes"] == 48 * 3268608 + 20480
assert m1["regions"]["ckpt"][0] == m1["ckpt_offset"] == m0["state_bytes"], "the table region must come after every existing region"
assert {k: v for k, v in m1["regions"].items() if k != "ckpt"} == m0["regions"]
stage = lambda name: re.search(r"command\.def public @" + name + r"\(\).*?\n}\n", on, re.S).group(0)   # noqa: E731
assert "manito_ckpt_clear" in stage("manito_serve_init")
assert stage("manito_serve_cache_probe").index("manito_serve_probe(") < stage("manito_serve_cache_probe").index("manito_ckpt_select(")
ext = stage("manito_serve_cache_extend"); assert ext.index("manito_ckpt_begin(") < ext.index("manito_ckpt_load[") < ext.index("manito_serve_extend_state("), "the slot must be restored before the request state is set up"
for name, group in (("manito_serve_prompt", 1), ("manito_serve_prompt4", 4), ("manito_serve_prompt64", 64), ("manito_serve_prompt128", 128)):
    st = stage(name); assert st.count("manito_ckpt_plan_end(") == 1 and st.count("manito_ckpt_plan_at(") == 1 and st.count("manito_ckpt_store[") == 4 and f"%ckpt_group = index.constant {group} : index" in st, name
assert "manito_ckpt_report" in stage("manito_serve_cache_seal")
for name in ("manito_serve_window4", "manito_serve_window8", "manito_serve_draft", "manito_serve_resume"): assert "manito_ckpt_" not in stage(name), name + " must not touch checkpoints"
print("  stage generator: checkpoint launches only with --ckpt-slots, in init / probe / extend / prompt stages / seal; windows untouched")
sys.path.insert(0, "server")
import manito_api as A
assert A.checkpoint_flags(None) == 0 and A.checkpoint_flags({"end": None, "mid": None}) == 0
assert A.checkpoint_flags({"end": 2, "mid": None}) == 16 | (2 << 5)
assert A.checkpoint_flags({"end": None, "mid": (1, 20000)}) == 256 | (1 << 9) | (20000 << 12)
assert A.checkpoint_flags({"end": 0, "mid": (1, 65535), "coarse": True}) < (1 << 29) and A.checkpoint_flags({"end": 0, "mid": (1, 0)}) == 16
assert A.checkpoint_flags({"end": 0, "mid": None, "coarse": True}) == 16 | (1 << 28) and A.checkpoint_flags({"end": None, "mid": None, "coarse": True}) == 0
row, _ = A.build_engine_row([5, 6, 7], 16, checkpoints={"end": 0, "mid": (1, 4096)}); assert row[1] == 16 | 256 | (1 << 9) | (4096 << 12) and row[4:] == [5, 6, 7]
row, _ = A.build_engine_row(None, 16, continue_previous=True, checkpoints={"end": 0, "mid": None}); assert row[1] == 2, "a continued request carries no save directive"
tok = lambda text: [ord(ch) for ch in text]   # noqa: E731   (one token per character: enough for the policy)
msg = lambda role, content: {"role": role, "content": content, "reasoning": "", "tool_calls": []}   # noqa: E731
opt = {"enable_thinking": False, "reasoning_effort": None, "preserve_thinking": None}
m1_ = [msg("system", "s"), msg("user", "u" * 500), msg("assistant", "a"), msg("user", "<tool_response>\n" + "x" * 800 + "\n</tool_response>"), msg("assistant", "b"), msg("user", "q" * 300)]
m2_ = [dict(x) for x in m1_]; m2_[3] = msg("user", "<tool_response>\n(moved)\n</tool_response>")
ids = tok(A.T.render(m2_, None, **opt))
for k in (1, 2, 3):
    d, f = A.plan_checkpoints(k, 8, ids, "kept", m2_, m1_, None, opt, tok); assert f is None and d["mid"] is None and d["end"] == (0 if k == 3 else None) and not d["coarse"], (k, d)
    d, f = A.plan_checkpoints(k, 8, ids, "rendered", m1_, None, None, opt, tok); assert f is None and d["mid"] is None and d["end"] == {1: 0, 2: 1, 3: 2}[k], (k, d)
    d, f = A.plan_checkpoints(k, 8, ids, "rendered", m2_, m1_, None, opt, tok)
    head = A.T.render(m2_[:4], None, add_generation_prompt=False, **opt)
    assert f is not None and len(head) - 3 <= f <= len(head) and ids[:f] == tok(head)[:f], (f, len(head))
    assert d["mid"] == ({1: 0, 2: 0, 3: 1}[k], f) and d["end"] == {1: None, 2: 1, 3: 2}[k] and d["coarse"], (k, d)
    # reuse=render: one slot keeps the prompt end (the next request starts there), more slots as before; kept prompts unchanged
    dr, fr = A.plan_checkpoints(k, 8, ids, "rendered", m2_, m1_, None, opt, tok, reuse="render")
    assert fr == f and dr["coarse"] and (dr == {"end": 0, "mid": None, "coarse": True} if k == 1 else dr == d), (k, dr)
    dr, fr = A.plan_checkpoints(k, 8, ids, "rendered", m1_, None, None, opt, tok, reuse="render"); assert fr is None and dr["end"] == {1: 0, 2: 1, 3: 2}[k] and dr["mid"] is None, (k, dr)
    dr, fr = A.plan_checkpoints(k, 8, ids, "kept", m2_, m1_, None, opt, tok, reuse="render"); assert fr is None and dr["mid"] is None and dr["end"] == (0 if k == 3 else None), (k, dr)
print("  request flags and save policy: ok (frontier = the position right after the last rewritten message; reuse=render keeps the end with one slot)")
PY
[ $fail = 0 ] && echo "ALL PASSED" || echo "FAILED"
exit $fail

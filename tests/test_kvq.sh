#!/usr/bin/env bash
# Coded K/V cache kernels (kernels/gen_kvq.py): every code size generates, links with AMD's attention kernels and
# compiles for gfx1201. No GPU.  (What the kernels compute is checked on the GPU: the `hidden` suite against the
# exact reference with the same coding - docs/kv-cache-2026-11-20.md.)   usage: bash tests/test_kvq.sh   (about 1 minute)
set -uo pipefail
cd "$(dirname "$0")/.."
B=third_party/loom-venv/bin; O=build/test_kvq; mkdir -p $O; fail=0
deps=$(python3 -I tools/loom_deps.py //model/Qwen/Qwen3.8-27B/program/kernel:attention)
echo "config.def @qwen38.attention.cache_capacity = 4096 : index" > $O/capacity.loom     # a package sets this value when it is prepared
for bits in 4 5 6 8; do
  python3 -I kernels/gen_kvq.py --bits $bits > /dev/null || { echo "  $bits bits: generator failed"; fail=1; continue; }
  $B/loom-link --mode=merge --to=text --output=$O/kvq$bits.loom kernels/kvq$bits.loom $O/capacity.loom $deps < /dev/null 2> $O/link.log || { echo "  $bits bits: link failed: $(head -2 $O/link.log | cut -c1-200)"; fail=1; continue; }
  for k in manito_kvq_prepare_decode manito_kvq_prepare_prefill manito_attention_decode_split_matrix_partial_kvq manito_attention_prefill_matrix_kvq; do
    r=$($B/loom-compile $O/kvq$bits.loom --target=amdgpu:gfx1201 --root=@$k --output=$O/k.bin 2>&1 | head -3 | cut -c1-300)
    if [ -n "$r" ]; then echo "  $bits bits $k: $r"; fail=1; else echo "  $bits bits $k ok"; fi
  done
done
# research variants of the 4-bit coding (docs/kv-lowbit-2026-11-21.md): rotated; + two window rows per traversal; + wide cache reads
for v in "r:--rot" "rp:--rot --pair" "rpw:--rot --pair --wide" "rpwq:--rot --pair --wide --quad" "rpwq2:--rot --pair --wide --quad --pre2"; do
  tag=${v%%:*}; opt=${v#*:}
  python3 -I kernels/gen_kvq.py --bits 4 $opt > /dev/null || { echo "  4 bits $opt: generator failed"; fail=1; continue; }
  $B/loom-link --mode=merge --to=text --output=$O/kvq4$tag.loom kernels/kvq4$tag.loom $O/capacity.loom $deps < /dev/null 2> $O/link.log || { echo "  4 bits $opt: link failed: $(head -2 $O/link.log | cut -c1-200)"; fail=1; continue; }
  for k in manito_kvq_prepare_decode manito_kvq_prepare_prefill manito_attention_decode_split_matrix_partial_kvq manito_attention_prefill_matrix_kvq manito_kvq_qprep manito_kvq_post; do
    r=$($B/loom-compile $O/kvq4$tag.loom --target=amdgpu:gfx1201 --root=@$k --output=$O/k.bin 2>&1 | head -3 | cut -c1-300)
    if [ -n "$r" ]; then echo "  4 bits $opt $k: $r"; fail=1; else echo "  4 bits $opt $k ok"; fi
  done
done
python3 -I kernels/gen_kvq.py --bits 4 > /dev/null     # leave kernels/kvq4.loom as the plain generator writes it
python3 -I - <<'PY' || fail=1
# the record sizes the generators agree on
import sys; sys.path.insert(0, "kernels"); sys.path.insert(0, "engine")
import gen_kvq, gen_model
for b in (4, 5, 6, 8):
    assert gen_kvq.words(b) == gen_model.KV_WORDS[b], b
    gen_model.kv_mode(b); assert gen_model.CACHE_TOKEN_BYTES == gen_kvq.words(b) * 4
gen_model.kv_mode(0); assert gen_model.CACHE_TOKEN_BYTES == 2048 and gen_model.cache_view(8) == "view<8192xf16>"
print("  record sizes: generator and engine agree (576 / 704 / 832 / 1,088 bytes; F16 2,048)")
PY
[ $fail = 0 ] && echo "ALL PASSED" || echo "FAILED"
exit $fail

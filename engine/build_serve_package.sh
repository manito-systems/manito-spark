#!/usr/bin/env bash
# Build the repeated-execution MTP package (engine/gen_serve.py + engine/serve/gen_service.py). No GPU.
# usage: engine/build_serve_package.sh <out dir> [gen_serve.py arguments]
#   pass --cache (a gen_serve.py argument) for the prompt cache: a request that starts with the kept context only processes its new tokens
#   PROMPT4=1        process the prompt four tokens per execution (4-row pass); without it one token at a time
#   PREFILL_WIDE=1|2    with PREFILL_ROWS=16|32 (2 = the faster 256-channel structure): F16 matrix-instruction linear kernels in the wide pass (kernels/gen_wide.py)
#   PREFILL_ROWS2=n  a second, smaller wide pass for the leftover (e.g. PREFILL_ROWS=128 PREFILL_ROWS2=32)
#   PREFILL_ROWS=8|16   also process the prompt in groups of that many tokens (wide pass), before the groups of four
#   EPOCH_BLOCKS=n   blocks per epoch when a request does not say (default 2)
#   pass --wide-rows 8 (with --cache) for wide windows: copy drafts extend a window to 8 rows (kernels/window.loom)
#   DEBUG_COPY=root:bytes:float_offset   verification only: requests with flags 4 also return that root's first bytes
set -euo pipefail
cd "$(dirname "$0")/.."
D=$1; shift
B=third_party/loom-venv/bin; L=third_party/src/hrx-loom-library
MODEL=${MANITO_GGUF:-"$HOME/models/qwen3.8-27b/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"}
mkdir -p $D/src
python3 -I engine/gen_serve.py --out $D/src ${PREFILL_ROWS:+--prefill-rows $PREFILL_ROWS} ${PREFILL_ROWS2:+--prefill-rows2 $PREFILL_ROWS2} ${PREFILL_SKIP:+--prefill-skip $PREFILL_SKIP} ${PREFILL_WIDE:+--prefill-wide $PREFILL_WIDE} ${PREFILL_ATTENTION:+--prefill-attention $PREFILL_ATTENTION} ${VERIFY_ATTENTION:+--verify-attention $VERIFY_ATTENTION} "$@" | tail -1
files="$D/src/mtp/manito_serve.loom $D/src/mtp/manito_mtp.loom $D/src/one/manito_layers.loom $D/src/one/manito_model.loom $D/src/one/manito_tables.loom $D/src/rows/manito_layers.loom $D/src/rows/manito_model.loom $D/src/rows/manito_commit.loom ${PREFILL_ROWS:+$D/src/rows$PREFILL_ROWS/manito_layers.loom $D/src/rows$PREFILL_ROWS/manito_model.loom} ${PREFILL_ROWS2:+$D/src/rows$PREFILL_ROWS2/manito_layers.loom $D/src/rows$PREFILL_ROWS2/manito_model.loom} kernels/util.loom kernels/mtp.loom kernels/serve.loom kernels/commit_gated.loom kernels/linear/embedding_iq2_s.loom kernels/linear/bf16_f32.loom $L/kernel/ggml/quantize/q8_1_x4_f32.loom"
# The linear kernel files carry every row-count variant; the linked module has a size limit, so keep only what
# the generated programs launch (tools/shake_kernels.py).
linear=""
for f in $(python3 -I -c "import json;print(' '.join(json.load(open('$D/src/manifest.json'))['formats']))"); do
  linear="$linear kernels/linear/${f}_q8_1_x4.loom ${PREFILL_WIDE:+${WIDE_DIR:-kernels/wide}/${f}_f16_wide.loom}"; files="$files kernels/format/${f}.loom"
  [ $f = q4_k ] && files="$files $L/motif/format/ggml/q4_k.loom"
done
python3 -I tools/shake_kernels.py --out $D/src/linear_used.loom --roots-from $D/src/*/*.loom --kernels $linear | tail -1
files="$files $D/src/linear_used.loom"
WIDE=$(python3 -I -c "import json;print(json.load(open('$D/src/manifest.json')).get('wide_rows') or '')")
SAMPLING=$(python3 -I -c "import json;print('1' if json.load(open('$D/src/manifest.json')).get('sampling') else '')")
[ -n "$SAMPLING" ] && files="$files kernels/sample.loom"
KVB=$(python3 -I -c "import json;print(json.load(open('$D/src/manifest.json')).get('kv_bits') or '')")
KVR=$(python3 -I -c "import json;print('r' if json.load(open('$D/src/manifest.json')).get('kv_rot') else '')")
KVP=$(python3 -I -c "import json;print('p' if json.load(open('$D/src/manifest.json')).get('kv_pair') else '')")
KVW=$(python3 -I -c "import json;print('w' if json.load(open('$D/src/manifest.json')).get('kv_wide') else '')")
KVQ=$(python3 -I -c "import json;print('q' if json.load(open('$D/src/manifest.json')).get('kv_quad') else '')")
KV2=$(python3 -I -c "import json;print('2' if json.load(open('$D/src/manifest.json')).get('kv_pre2') else '')")
[ -n "$KVB" ] && { python3 -I kernels/gen_kvq.py --bits $KVB ${KVR:+--rot} ${KVP:+--pair} ${KVW:+--wide} ${KVQ:+--quad} ${KV2:+--pre2} > /dev/null; files="$files kernels/kvq$KVB$KVR$KVP$KVW$KVQ$KV2.loom"; }   # coded K/V cache: writers and the two attention kernels that read it
CKPT=$(python3 -I -c "import json;print(json.load(open('$D/src/manifest.json')).get('ckpt_slots') or '')")
[ -n "$CKPT" ] && files="$files kernels/ckpt.loom"   # prefix checkpoints: slot table, save / restore copies
WIDE2=$(python3 -I -c "import json;print(json.load(open('$D/src/manifest.json')).get('wide_rows2') or '')")
[ -n "$WIDE2" ] && files="$files $D/src/rowsv$WIDE2/manito_layers.loom $D/src/rowsv$WIDE2/manito_model.loom $D/src/rowsv$WIDE2/manito_commit.loom"
[ -n "$WIDE" ] && files="$files $D/src/rowsv$WIDE/manito_layers.loom $D/src/rowsv$WIDE/manito_model.loom $D/src/rowsv$WIDE/manito_commit.loom kernels/window.loom"
files="$files $(python3 -I tools/loom_deps.py //model/Qwen/Qwen3.8-27B/program/kernel:normalization //model/Qwen/Qwen3.8-27B/program/kernel:gdn //model/Qwen/Qwen3.8-27B/program/kernel:attention //model/Qwen/Qwen3.8-27B/program/kernel:output)"
# SHAKE_ALL=1 (always with wide windows): prune EVERY kernel file, the official ones too (they carry many kernels
# these programs never launch), so that more passes fit under the module size limit.
if [ -n "${SHAKE_ALL:-}$WIDE" ]; then
  programs=""; kernels=""; files="$files kernels/linear/bf16_f32_rows.loom kernels/util_wide.loom"
  for f in $files; do case $f in $D/src/*/*) programs="$programs $f" ;; *) kernels="$kernels $f" ;; esac; done
  rm -rf $D/src/kernels_used; python3 -I tools/shake_kernels.py --out-dir $D/src/kernels_used --roots-from $programs --kernels $kernels > $D/src/kernels_used.txt
  sed -n 1p $D/src/kernels_used.txt; files="$programs $(tail -1 $D/src/kernels_used.txt)"
fi
$B/loom-link --mode=merge --to=text --output=$D/manito_linked.loom $files < /dev/null
if [ -n "${MANITO_SPLITS:-}" ]; then   # EXPERIMENT: context partitions per attention launch (AMD's value: 10); engine/gen_model.py sizes the partial buffers from the same variable
  grep -q "config.def @qwen38.attention.decode_split_count = 10 " $D/manito_linked.loom || { echo "split count definition not found"; exit 1; }
  sed -i "s/config.def @qwen38.attention.decode_split_count = 10 /config.def @qwen38.attention.decode_split_count = $MANITO_SPLITS /" $D/manito_linked.loom
fi
read DIMS CAP STATE OFFSET MAXP MAXO K MORE <<<$(python3 -I -c "import json;m=json.load(open('$D/src/manifest.json'));print(m['dims'],m['cache_capacity'],m['state_bytes'],m['state_offset'],m['max_prompt'],m['max_output'],m['windows_per_block'],','.join(str(b) for _, b in m['roots']))")
python3 -I engine/serve/gen_service.py --out $D --name manito --stages manito_serve_init,manito_serve_prompt,$([ -n "$WIDE" ] && echo manito_serve_window4 || echo manito_serve_block),manito_serve_resume${PREFILL_ROWS:+,manito_serve_prompt$PREFILL_ROWS}${PREFILL_ROWS2:+,manito_serve_prompt$PREFILL_ROWS2}${PROMPT4:+,manito_serve_prompt4} --prompt-groups "${PREFILL_ROWS:+$PREFILL_ROWS,}${PREFILL_ROWS2:+$PREFILL_ROWS2,}${PROMPT4:+4}" $(python3 -I -c "import json;m=json.load(open('$D/src/manifest.json'));print('--cache-stages manito_serve_cache_probe,manito_serve_cache_extend,manito_serve_cache_seal --probe-offset %d' % m['probe_offset'] if m.get('cache') else '')") ${WIDE:+--wide-stages manito_serve_draft,manito_serve_window4,manito_serve_window$WIDE${WIDE2:+,manito_serve_window$WIDE2}} ${SAMPLING:+--sampling} ${CKPT:+--ckpt} --dims $DIMS \
  --state-bytes $STATE --more-roots $MORE --state-offset $OFFSET --max-prompt $MAXP --max-new $MAXO --max-blocks $(( (MAXO + K - 1) / K )) --epoch-blocks ${EPOCH_BLOCKS:-2} \
  --max-epoch-blocks 256 --min-tokens-per-block $K ${DEBUG_COPY:+--debug-copy $DEBUG_COPY} --weights "$MODEL" --source $D/manito_linked.loom --config qwen38.attention.cache_capacity=$CAP | tail -1

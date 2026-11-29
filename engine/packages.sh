#!/usr/bin/env bash
# The engine packages that matter, by name: how each is built, and which one is the default (s2c96k, the Spark 1.0 release profile).
#   engine/packages.sh list              names, what they are, whether they are built
#   engine/packages.sh build <name>      (re)build build/serve/<name>   (no GPU)
#   engine/packages.sh default           print the default package's folder
#   engine/packages.sh use <name>        make <name> the default (one line in engine/DEFAULT_PACKAGE: switching back is the same command)
# Default: s2c96k, the Spark 1.0 release profile. Earlier research default: big64. Verified fallback with token streams identical to the 4-row engine: best4.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMON="--windows-per-block 1 --cache-capacity 16384 --max-output 16384 --max-prompt 16000 --verify-attention rows --draft-vocab nf64k --cache --wide-rows 8 --sampling"
recipe() {
  case $1 in
    big64) echo "$COMMON --wide-rows2 64" ;;   # big copy windows, 64 rows, F16: rewrite 380.7 tok/s greedy; a near tie may fall differently than in the integer engine
    big16) echo "$COMMON --wide-rows2 16" ;;   # big copy windows, 16 rows, integer kernels: 192.1 tok/s, streams identical to the verified engine
    big64c24) echo "$(echo "$COMMON" | sed 's/--cache-capacity 16384 --max-output 16384 --max-prompt 16000/--cache-capacity 24576 --max-output 24576 --max-prompt 24000/') --wide-rows2 64" ;;   # the same with a 24,576-token context (F16 K/V: +0.55 GB VRAM)
    kv6c64) echo "$(echo "$COMMON" | sed 's/--cache-capacity 16384 --max-output 16384 --max-prompt 16000/--cache-capacity 65536 --max-output 65536 --max-prompt 64000/') --wide-rows2 64 --kv-bits 6" ;;   # EXPERIMENT: 6-bit K/V cache (kernels/gen_kvq.py), 65,536-token context
    kv8c48) echo "$(echo "$COMMON" | sed 's/--cache-capacity 16384 --max-output 16384 --max-prompt 16000/--cache-capacity 49152 --max-output 49152 --max-prompt 48000/') --wide-rows2 64 --kv-bits 8" ;;   # EXPERIMENT: 8-bit K/V cache (as close to the exact reference as F16), 49,152-token context
    kv8c32) echo "$(echo "$COMMON" | sed 's/--cache-capacity 16384 --max-output 16384 --max-prompt 16000/--cache-capacity 32768 --max-output 32768 --max-prompt 32000/') --wide-rows2 64 --kv-bits 8" ;;   # EXPERIMENT: 8-bit K/V cache, 32,768-token context (about 0.5 GB less VRAM than kv8c48)
    kv4c64) echo "$(echo "$COMMON" | sed 's/--cache-capacity 16384 --max-output 16384 --max-prompt 16000/--cache-capacity 65536 --max-output 65536 --max-prompt 64000/') --wide-rows2 64 --kv-bits 4" ;;   # EXPERIMENT: 4-bit K/V cache, 65,536-token context (smallest, clearly less accurate)
    kv6c24) echo "$(echo "$COMMON" | sed 's/--cache-capacity 16384 --max-output 16384 --max-prompt 16000/--cache-capacity 24576 --max-output 24576 --max-prompt 24000/') --wide-rows2 64 --kv-bits 6" ;;   # EXPERIMENT: big64c24 with the 6-bit K/V cache (same context: the cost of the cache format alone)
    ck8c32) echo "$(recipe kv8c32) --ckpt-slots 3" ;;   # kv8c32 + three prefix checkpoint slots (kernels/ckpt.loom): +512 MiB VRAM
    ck8c48) echo "$(recipe kv8c48) --ckpt-slots 1" ;;   # kv8c48 + one slot: +192 MiB VRAM (the 48K package has no room for more)
    ckf24) echo "$(recipe big64c24) --ckpt-slots 1" ;;  # big64c24 (F16 K/V, 24K) + one slot
    kv4c96) echo "$(echo "$COMMON" | sed 's/--cache-capacity 16384 --max-output 16384 --max-prompt 16000/--cache-capacity 98304 --max-output 98304 --max-prompt 98000/') --wide-rows2 64 --kv-bits 4" ;;   # RESEARCH (docs/kv-lowbit-2026-11-21.md): the 4-bit K/V coding of 2026-11-20 with a 98,304-token context
    kv4c96k) echo "$(recipe kv4c96) --ckpt-slots 1" ;;   # RESEARCH: the same with one checkpoint slot (the long-context suite restarts at the end of the document)
    kv6c64k) echo "$(recipe kv6c64) --ckpt-slots 1" ;;   # RESEARCH: 6-bit 64K with one checkpoint slot
    r4c96k) echo "$(recipe kv4c96) --kv-rot --ckpt-slots 1" ;;   # RESEARCH: ROTATED 4-bit coding (llama.cpp's q4_0 K/V format), 98,304-token context, one checkpoint slot
    r4wc128) echo "$(recipe kv4c96 | sed 's/--cache-capacity 98304 --max-output 98304 --max-prompt 98000/--cache-capacity 131072 --max-output 131072 --max-prompt 130000/') --kv-rot --kv-pair --kv-wide" ;;   # RESEARCH: 131,072-token context, no checkpoint slot (VRAM)
    r4wc128k) echo "$(recipe r4wc128) --ckpt-slots 1" ;;   # RESEARCH: 131,072-token context with one checkpoint slot (about 15.87 GB VRAM under the API: little room left)
    s2c96k) echo "$(recipe s1c96k)" ;;   # SPARK candidate 2: s1c96k + 256-row prompt passes with the new linear tile shape (build line below)
    s2c128k) echo "$(recipe r4wc128k) --kv-quad --kv-pre2" ;;   # SPARK candidate 2 with a 131,072-token context and one checkpoint slot
    s2_dbg) echo "$(recipe s1_dbg)" ;;   # SPARK: the small package for candidate 2
    s1c96k) echo "$(recipe r4qc96k) --kv-pre2" ;;   # SPARK candidate 1: + the prompt attention kernel shares one staged K/V tile between two query heads
    s1_dbg) echo "$(recipe r4q_dbg) --kv-pre2" ;;   # SPARK: the small package for it
    r4qc96k) echo "$(recipe r4wc96k) --kv-quad" ;;   # SPARK: r4wc96k whose generation kernel serves four window rows per cache traversal
    r4q_dbg) echo "$(recipe r4w_dbg) --kv-quad" ;;   # SPARK: the small package for the four-row kernel
    r4wc96k) echo "$(recipe r4c96k) --kv-pair --kv-wide" ;;   # RESEARCH: r4pc96k whose attention kernels read the cache with wide loads
    r4w_dbg) echo "$(recipe r4_dbg) --kv-pair --kv-wide" ;;   # RESEARCH: the small package for the wide-read kernels
    r4pc96k) echo "$(recipe r4c96k) --kv-pair" ;;   # RESEARCH: r4c96k whose generation kernel serves two window rows per cache traversal
    r4p_dbg) echo "$(recipe r4_dbg) --kv-pair" ;;   # RESEARCH: the small package for the pair kernel
    r4_dbg) echo "$(echo "$COMMON" | sed 's/--cache-capacity 16384 --max-output 16384 --max-prompt 16000/--cache-capacity 8192 --max-output 8192 --max-prompt 8000/') --wide-rows2 64 --kv-bits 4 --kv-rot" ;;   # RESEARCH: small rotated 4-bit package for the accuracy suites
    best4) echo "$COMMON" ;;                   # wide windows only (8 rows): 178.7 tok/s, streams identical to the verified engine (tag engine-best4-sampling-verified-2026-11-20)
    *) return 1 ;;
  esac
}
about() {
  case $1 in
    big64) echo "research test engine (the default before Spark 1.0): 4 / 8 / 64-row windows (64 rows in F16), sampling, 16K context, 16,000-token prompts" ;;
    big16) echo "4 / 8 / 16-row windows, all integer kernels (output always equal to the verified engine)" ;;
    big64c24) echo "big64 with a 24,576-token context (prompts up to 24,000 tokens)" ;;
    kv6c64) echo "EXPERIMENT: big64 with a 6-bit K/V cache and a 65,536-token context (prompts up to 64,000 tokens)" ;;
    kv8c48) echo "EXPERIMENT: big64 with an 8-bit K/V cache and a 49,152-token context (prompts up to 48,000 tokens)" ;;
    kv8c32) echo "EXPERIMENT: 8-bit K/V cache, 32,768-token context (prompts up to 32,000 tokens; more VRAM headroom)" ;;
    kv4c64) echo "EXPERIMENT: the same with a 4-bit K/V cache (smaller, clearly less accurate)" ;;
    kv6c24) echo "EXPERIMENT: big64c24 with a 6-bit K/V cache (24,576-token context)" ;;
    ck8c32) echo "EXPERIMENT: kv8c32 with 3 prefix checkpoint slots (a prompt that shares only its beginning with the kept context restarts at a slot)" ;;
    ck8c48) echo "EXPERIMENT: kv8c48 with 1 prefix checkpoint slot" ;;
    ckf24) echo "EXPERIMENT: big64c24 with 1 prefix checkpoint slot" ;;
    kv4c96) echo "RESEARCH: 4-bit K/V cache (first coding), 98,304-token context" ;;
    kv4c96k) echo "RESEARCH: kv4c96 with 1 checkpoint slot" ;;
    kv6c64k) echo "RESEARCH: kv6c64 with 1 checkpoint slot" ;;
    r4c96k) echo "RESEARCH: rotated 4-bit K/V coding, 98,304-token context, 1 checkpoint slot" ;;
    r4_dbg) echo "RESEARCH: rotated 4-bit K/V coding, 8,192-token context" ;;
    r4p_dbg) echo "RESEARCH: r4_dbg with two window rows per cache traversal" ;;
    r4w_dbg) echo "RESEARCH: r4p_dbg with wide cache reads" ;;
    r4q_dbg) echo "SPARK: r4w_dbg with four window rows per cache traversal" ;;
    r4qc96k) echo "SPARK: r4wc96k with four window rows per cache traversal" ;;
    s1_dbg) echo "SPARK: r4q_dbg + two query heads per staged tile in the prompt attention kernel" ;;
    s1c96k) echo "SPARK candidate 1: 96K, four-row generation kernel, two-head prompt attention kernel" ;;
    s2_dbg) echo "SPARK: s1_dbg + 256-row prompt passes (128x64 linear tiles)" ;;
    s2c96k) echo "Spark 1.0 release profile (96K): s1c96k + 256-row prompt passes (128x64 linear tiles)" ;;
    s2c128k) echo "Spark 1.0 128K package: 131,072-token context, one checkpoint slot" ;;
    r4wc96k) echo "RESEARCH: r4pc96k with wide cache reads and 40 cache splits (the deep-context candidate; measured 2026-11-21)" ;;
    r4wc128) echo "RESEARCH: the same kernels with a 131,072-token context and no checkpoint slot" ;;
    r4wc128k) echo "RESEARCH: 131,072-token context with one checkpoint slot" ;;
    r4pc96k) echo "RESEARCH: rotated 4-bit K/V, 98,304-token context, one checkpoint slot, two window rows per cache traversal" ;;
    best4) echo "verified fallback: 4 / 8-row windows (output always equal to the verified engine)" ;;
  esac
}
case ${1:-list} in
list) cur=$(cat engine/DEFAULT_PACKAGE 2>/dev/null || echo s2c96k)
  for n in big64 big64c24 big16 best4 kv6c24 kv6c64 kv8c48 kv8c32 kv4c64 ck8c32 ck8c48 ckf24 kv4c96 kv4c96k kv6c64k r4c96k r4pc96k r4wc96k r4wc128 r4wc128k r4_dbg r4p_dbg r4w_dbg r4q_dbg r4qc96k s1_dbg s1c96k s2_dbg s2c96k s2c128k; do printf "%s %-6s %-9s %s\n" "$([ $n = $cur ] && echo '*' || echo ' ')" $n "$([ -f build/serve/$n/manito_linked.loom ] && echo built || echo 'not built')" "$(about $n)"; done ;;
build) n=${2:?name}; args=$(recipe $n) || { echo "unknown package '$n' (big64, big64c24, big16, best4, kv6c24, kv6c64, kv8c48, kv8c32, kv4c64, ck8c32, ck8c48, ckf24, kv4c96, kv4c96k, kv6c64k, r4c96k, r4pc96k, r4wc96k, r4wc128, r4wc128k, r4_dbg, r4p_dbg, r4w_dbg, r4q_dbg, r4qc96k, s1_dbg, s1c96k, s2_dbg, s2c96k, s2c128k)"; exit 2; }
  case $n in r4wc*|r4qc*|s1c*|s2c*) export MANITO_SPLITS=${MANITO_SPLITS:-40} ;; esac     # deep contexts: 40 cache splits per K/V head (measured: 10 is better only below about 4K tokens, by 1 ms per window)
  PR=128; case $n in s2*) PR=256; export WIDE_DIR=kernels/wide128x64 ;; esac     # s2*: 256 prompt rows per pass with the 128-channel x 64-position linear tiles (kernels/gen_wide.py, WIDE_TILE=128x64)
  PREFILL_ROWS=$PR PREFILL_ROWS2=64 PREFILL_WIDE=2 PREFILL_ATTENTION=matrix PROMPT4=1 EPOCH_BLOCKS=1 tools/memrun.sh 8G engine/build_serve_package.sh build/serve/$n $args | tail -1 | cut -c1-160 ;;
default) echo build/serve/$(cat engine/DEFAULT_PACKAGE 2>/dev/null || echo s2c96k) ;;
use) n=${2:?name}; recipe $n > /dev/null || { echo "unknown package '$n'"; exit 2; }
  [ -f build/serve/$n/manito_linked.loom ] || { echo "build/serve/$n is not built: engine/packages.sh build $n"; exit 1; }
  echo $n > engine/DEFAULT_PACKAGE; echo "default package: $n" ;;
*) sed -n 2,7p "$0"; exit 2 ;;
esac

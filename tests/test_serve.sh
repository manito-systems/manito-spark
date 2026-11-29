#!/usr/bin/env bash
# Tests of the repeated-execution structure. No GPU: kernels are compiled for gfx1201 and run on the CPU device.
# usage: tests/test_serve.sh            (about 1 minute; needs ports 8091 and 8095 free)
set -uo pipefail
cd "$(dirname "$0")/.."
B=third_party/loom-venv/bin; O=build/test_serve; mkdir -p $O; fail=0
echo "== control kernels compile for gfx1201"
for k in manito_serve_init_state manito_serve_prompt_advance manito_serve_accept manito_serve_gather manito_serve_clear_commit manito_serve_resume_state manito_serve_prompt4_begin manito_serve_prompt4_end manito_serve_take_last_row; do
  r=$($B/loom-compile kernels/serve.loom --target=amdgpu:gfx1201 --root=@$k --output=$O/k.bin 2>&1 | head -3 | cut -c1-300)
  if [ -n "$r" ]; then echo "  $k: $r"; fail=1; else echo "  $k ok"; fi
done
echo "== acceptance and termination (CPU device)"; python3 -I tests/test_serve.py accept $O || fail=1
echo "== continuing a stopped request (CPU device)"; python3 -I tests/test_serve.py resume $O || fail=1
echo "== stage programs sharing one loaded checkpoint (CPU device)"; python3 -I tests/test_serve.py params $O || fail=1
echo "== service glue with a tiny program (CPU device)"; python3 -I tests/test_serve.py proto $O || fail=1
echo "== prompt-cache kernels (CPU device)"; python3 -I tests/test_serve.py cache $O || fail=1
echo "== service glue with the prompt-cache flow (CPU device)"; python3 -I tests/test_serve.py proto_cache $O || fail=1
echo "== wide-window kernels (CPU device)"; python3 -I tests/test_window.py $O/window > $O/window.log 2>&1 && tail -1 $O/window.log || { grep -E "WRONG|NO RESULT|FAILED" $O/window.log | head -20; fail=1; }
[ $fail = 0 ] && echo "ALL PASSED" || { echo "SOME TESTS FAILED"; exit 1; }

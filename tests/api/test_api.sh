#!/usr/bin/env bash
# Tests of the local API layer (server/manito_api.py). CPU only: the engine is replaced by tests/api/mock_engine.py.
# Internal suite: test_template.py and test_server.py read tests/api/fixtures/, which is not part of the public
# repository. In the public repository use tests/api/release_smoke.py.
# Never starts loom-serve or llama-server, never touches the GPU, stops only what it started itself (in-process
# servers and one child process, through their own handles). Uses 127.0.0.1 ports 8813, 8814, 8816, 8817.
#   tests/api/test_api.sh            all tests (about 20 seconds)
#   tests/api/test_api.sh --refs     first rebuild the llama.cpp reference file (needs g++ and ~/src/llama.cpp, about 1 minute)
# Needs: python3 + numpy, the installed llama.cpp b12531 libraries and the model file (only its vocabulary is read).
set -uo pipefail
cd "$(dirname "$0")/../.."
fail=0
if [ "${1:-}" = "--refs" ]; then
  echo "== llama.cpp references"; python3 -I tests/api/make_cases.py && tests/api/build_ref.sh || { echo "could not rebuild the references"; exit 1; }
fi
for port in 8813 8814 8816 8817; do
  if python3 -I -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); sys.exit(0 if s.connect_ex(('127.0.0.1', $port)) == 0 else 1)"; then
    echo "port $port is in use (is a manito_api or mock engine still running?): not starting the tests"; exit 1; fi
done
run() { echo; echo "===== $1"; shift; tools/memrun.sh 6G timeout 600 "$@" | grep -v '^  \[ok\]'; [ "${PIPESTATUS[0]}" = 0 ] || fail=1; }
echo "===== the server files compile"
python3 -I -c "import ast,sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print('  ok')" server/manito_api.py server/manito_template.py server/manito_vocab.py tests/api/mock_engine.py || fail=1
run "vocabulary: round trips, whole characters, CPU only" python3 -I tests/api/test_vocab.py
run "chat template and answer parser vs llama.cpp b12531" python3 -I tests/api/test_template.py
run "API server vs the mock engine" python3 -I tests/api/test_server.py
run "context safety net" python3 -I tests/api/test_fit.py
echo
[ $fail = 0 ] && echo "ALL PASSED" || { echo "SOME TESTS FAILED"; exit 1; }

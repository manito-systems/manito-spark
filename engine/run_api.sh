#!/usr/bin/env bash
# The engine (loom-serve, GPU) plus the local API server (server/manito_api.py) as two NAMED jobs (tools/job.sh),
# for tests with real clients.  HEAVY GPU USE while the engine job runs.  Nothing is installed or auto-started.
#   engine/run_api.sh start [package]                     start both and wait until they answer (default: engine/packages.sh default)
#   engine/run_api.sh check                               kernel log / RAM / VRAM / temperature since the start (stops both on a GPU error)
#   engine/run_api.sh stop                                stop both (by job name only)
# API: http://127.0.0.1:8813/v1   engine: http://127.0.0.1:8092   logs: build/api/
set -uo pipefail
cd "$(dirname "$0")/.."
B=third_party/loom-venv/bin; O=build/api; PORT=8092; API=8813; mkdir -p $O
vram() { cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1; }
stop_all() { tools/job.sh stop manito-api > /dev/null 2>&1; tools/job.sh stop manito-engine > /dev/null 2>&1; rm -f $O/started; }
check() {
  local START; START=$(cat $O/started 2>/dev/null || date '+%Y-%m-%d %H:%M:%S')
  local e; e=$(journalctl -k --since "$START" --no-pager | grep -iE 'ring gfx.*timeout|page fault' || true)
  if [ -n "$e" ]; then echo "GPU ERROR, stopping:"; echo "$e" | head -3; stop_all; touch build/GPU_STOP; exit 3; fi
  local h i now crit; for h in /sys/class/drm/card*/device/hwmon/hwmon*; do for i in 1 2 3; do [ -f $h/temp${i}_input ] || continue
    now=$(cat $h/temp${i}_input); crit=$(cat $h/temp${i}_crit 2>/dev/null || echo 110000)
    if [ $now -gt $((crit - 10000)) ]; then echo "GPU TEMPERATURE within 10C of the driver limit, stopping"; stop_all; touch build/GPU_STOP; exit 3; fi; done; done
  local used vr; used=$(awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{print int((t-a)/1048576)}' /proc/meminfo); vr=$(( $(vram) / 1048576 ))
  if [ $used -ge ${MEM_STOP_GIB:-26} ] || [ $vr -ge ${VRAM_STOP_MIB:-15500} ]; then echo "RAM $used GiB / VRAM $vr MiB over the limit: stopping"; stop_all; exit 4; fi
  echo "ok: no GPU errors since $START; RAM in use $used GiB, VRAM $vr MiB"
}
case ${1:-} in
start)
  D=${2:-$(engine/packages.sh default)}      # the default package (engine/DEFAULT_PACKAGE; switch with engine/packages.sh use <name>)
  [ -f build/GPU_STOP ] && { echo "build/GPU_STOP exists (a GPU problem was seen earlier): no GPU work"; exit 1; }
  if ps -u "$(id -un)" -o comm= | grep -qxE 'loom-serve|llama-server'; then echo "a loom-serve or llama-server is already running; not starting"; exit 1; fi
  date '+%Y-%m-%d %H:%M:%S' > $O/started; : > $O/engine.log; : > $O/api.log
  tools/job.sh start manito-engine ${SERVE_RAM_LIMIT:-18G} $O/engine.log $B/loom-serve --model=$D '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=${LOOM_MEMORY_BYTES:-15000000000} \
    --state_slab_bytes=${LOOM_STATE_SLAB:-64mib} --weight_slab_bytes=64mib --parameter_mode=preload --listen=127.0.0.1:$PORT || exit 1
  for i in $(seq 1 240); do
    curl -sf -m 2 localhost:$PORT/v1/models 2>/dev/null | grep -q '"manito"' && break
    [ "$(tools/job.sh status manito-engine)" = active ] || { echo "engine job ended"; tail -3 $O/engine.log | cut -c1-300; stop_all; exit 1; }
    check > /dev/null; sleep 0.5
  done
  curl -sf -m 2 localhost:$PORT/v1/models 2>/dev/null | grep -q '"manito"' || { echo "engine not ready"; stop_all; exit 1; }
  tools/job.sh start manito-api 1G $O/api.log python3 -I server/manito_api.py --package $D --engine-url http://127.0.0.1:$PORT --port $API ${API_ARGS:-} || { stop_all; exit 1; }
  for i in $(seq 1 60); do curl -sf -m 2 localhost:$API/health > /dev/null 2>&1 && break; sleep 0.5; done
  curl -sf -m 2 localhost:$API/health > /dev/null 2>&1 || { echo "API server not ready"; tail -5 $O/api.log | cut -c1-300; stop_all; exit 1; }
  echo "ready: engine $D on :$PORT, API on http://127.0.0.1:$API/v1; VRAM $(( $(vram) / 1048576 )) MiB" ;;
check) check ;;
stop) check; stop_all; sleep 1; echo "stopped; VRAM $(( $(vram) / 1048576 )) MiB"; tools/job.sh status ;;
*) sed -n 2,8p "$0" ;;
esac

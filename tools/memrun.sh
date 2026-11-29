#!/usr/bin/env bash
# Run a command with a hard RAM limit of its own, so that a runaway process is killed inside its own cgroup long
# before the system's OOM killer has to act (2026-11-20: a CPU-device loom-serve grew to 30 GB and took the session
# down). No sudo: a transient user scope (systemd-run --user) with MemoryMax and no swap.
#   tools/memrun.sh <limit, e.g. 6G> <command> [args...]
# Also refuses to start anything while the system already uses MEM_STOP_GIB (default 26) GiB or more of RAM.
# Exit status 137 = the command hit its limit (or was killed); 75 = not started because the system is short of RAM.
LIMIT=$1; shift
used_kib() { awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{print t-a}' /proc/meminfo; }
STOP=$(( ${MEM_STOP_GIB:-26} * 1048576 ))
if [ "$(used_kib)" -ge $STOP ]; then
  echo "memrun: system RAM in use $(( $(used_kib) / 1048576 )) GiB >= ${MEM_STOP_GIB:-26} GiB: not starting '$1'" >&2; exit 75
fi
# Inside a named job (tools/job.sh) the job's own RAM limit applies, and the command must stay inside the job's
# control group so that `tools/job.sh stop` reaches it: no scope of its own.
if grep -q 'manito-job-' /proc/self/cgroup 2>/dev/null; then exec "$@"; fi
exec systemd-run --user --scope -q -p MemoryMax=$LIMIT -p MemorySwapMax=0 -- "$@"

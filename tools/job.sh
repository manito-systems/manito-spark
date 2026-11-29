#!/usr/bin/env bash
# Background jobs of this project as NAMED units of their own, so that a job is always found and stopped by its
# name - never by searching process lists, never by a PID worked out by hand (see tools/safe_kill.sh for why).
#
#   tools/job.sh start <name> <RAM limit, e.g. 20G> <log file> <command> [args...]
#   tools/job.sh stop <name>          stops that job and everything it started (its control group only)
#   tools/job.sh status [<name>]      state of one job, or the list of all jobs of this project
#   tools/job.sh wait <name> [seconds]   wait until it ends (default: at most 600 s); exit 0 ended, 1 still running
#
# A job runs as the transient user service manito-job-<name>.service (systemd-run --user, no sudo) with its own
# RAM limit and no swap, in this project's directory, with the caller's PATH and HOME.  The unit name always
# carries the prefix "manito-job-": `stop` cannot address anything else on the system.  Like tools/memrun.sh it
# refuses to start while the system already uses MEM_STOP_GIB (default 26) GiB of RAM.
set -u
PROJECT=$(cd "$(dirname "$0")/.." && pwd -P)
unit() { case $1 in ''|*[!A-Za-z0-9_.-]*) echo "job: bad name '$1' (letters, digits, _ . - only)" >&2; exit 2 ;; esac; echo "manito-job-$1.service"; }
case ${1:-} in
start)
  [ $# -ge 5 ] || { echo "usage: tools/job.sh start <name> <RAM limit> <log file> <command> [args...]" >&2; exit 2; }
  U=$(unit "$2") || exit 2; LIMIT=$3; LOG=$(realpath -m "$4"); shift 4
  mkdir -p "$(dirname "$LOG")" || exit 2     # without the folder the unit fails at once (status 209) and only the journal says why
  used=$(awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{print int((t-a)/1048576)}' /proc/meminfo)
  [ "$used" -ge ${MEM_STOP_GIB:-26} ] && { echo "job: system RAM in use $used GiB >= ${MEM_STOP_GIB:-26} GiB: not starting" >&2; exit 75; }
  systemctl --user is-active -q "$U" && { echo "job: $U is already running" >&2; exit 1; }
  systemctl --user reset-failed "$U" 2>/dev/null
  systemd-run --user -q --unit="$U" --collect -p MemoryMax=$LIMIT -p MemorySwapMax=0 -p WorkingDirectory="$PROJECT" \
    -p StandardOutput=append:"$LOG" -p StandardError=append:"$LOG" --setenv=PATH="$PATH" --setenv=HOME="$HOME" -- "$@" \
    && echo "job: started $U (RAM limit $LIMIT, log $LOG)" ;;
stop)
  U=$(unit "${2:-}") || exit 2
  if systemctl --user is-active -q "$U"; then systemctl --user stop "$U" && echo "job: stopped $U"; else echo "job: $U is not running"; fi ;;
status)
  if [ -n "${2:-}" ]; then U=$(unit "$2") || exit 2; systemctl --user is-active "$U"
  else systemctl --user list-units --all --no-legend 'manito-job-*' 2>/dev/null | awk '{print $1, $3, $4}'; fi ;;
wait)
  U=$(unit "${2:-}") || exit 2
  for _ in $(seq 1 ${3:-600}); do systemctl --user is-active -q "$U" || exit 0; sleep 1; done; exit 1 ;;
*) sed -n 2,13p "$0"; exit 2 ;;
esac

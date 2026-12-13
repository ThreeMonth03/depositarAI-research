#!/usr/bin/env bash
# Run this on the research machine. The caller retains stderr as its run ledger.
set -euo pipefail
umask 077
job=$1
seconds=$2
shift 2
lock="$HOME/.depositarai-research-gpu.lock"
info="$lock.info"
exec 9>>"$lock"
if ! flock -n 9; then
    printf 'RR13_BUSY\n' >&2
    exit 75
fi
printf 'Issue #13\nJob %s\nStart %s\n' "$job" "$(date -u +%FT%TZ)" >"$info"
trap 'rm -f -- "$info"' EXIT
printf 'RR13_START %s %s\n' "$job" "$(date -u +%s)" >&2
status=0
timeout --signal=TERM --kill-after=15s "${seconds}s" "$@" || status=$?
printf 'RR13_END %s %s %s\n' "$job" "$(date -u +%s)" "$status" >&2
exit "$status"

#!/usr/bin/env bash
# Periodically copy finished run files from the VM disk to Drive (run it on the VM with nohup).
#
#   nohup bash scripts/sync_loop.sh > /dev/null 2>&1 &
#
# Every SYNC_INTERVAL seconds: `rclone copy <src> <dest> --min-age 2m` (files younger than
# 2 minutes may still be written, they are picked up by the next round). It stops when the file
# STOP_FILE exists or when it receives SIGTERM (scripts/queue_finalize.sh does both before its
# final, complete copy).
#
# Environment (all optional):
#   SYNC_SRC        default /content/work/runs
#   SYNC_DEST       default gdrive:CaoHoc2026/WORKSPACE/runs/btl_nlp
#   SYNC_INTERVAL   seconds between rounds, default 900
#   SYNC_MIN_AGE    default 2m
#   SYNC_PIDFILE    default /content/work/sync.pid
#   SYNC_STOP_FILE  default /content/work/STOP_SYNC
#   SYNC_LOG        default /content/logs/sync.log
set -uo pipefail

SRC="${SYNC_SRC:-/content/work/runs}"
DEST="${SYNC_DEST:-gdrive:CaoHoc2026/WORKSPACE/runs/btl_nlp}"
INTERVAL="${SYNC_INTERVAL:-900}"
MIN_AGE="${SYNC_MIN_AGE:-2m}"
PIDFILE="${SYNC_PIDFILE:-/content/work/sync.pid}"
STOP_FILE="${SYNC_STOP_FILE:-/content/work/STOP_SYNC}"
LOG="${SYNC_LOG:-/content/logs/sync.log}"

mkdir -p "$(dirname "$PIDFILE")" "$(dirname "$STOP_FILE")" "$(dirname "$LOG")"
export RCLONE_STATS=0
echo "$$" > "$PIDFILE"
rm -f "$STOP_FILE"   # a leftover from an earlier queue must not stop a fresh loop

child=""
cleanup() {
    if [ -n "$child" ]; then kill "$child" 2>/dev/null; fi
    rm -f "$PIDFILE"
    echo "$(date '+%F %T') sync loop stopped" >> "$LOG"
    exit 0
}
trap cleanup TERM INT

while [ ! -f "$STOP_FILE" ]; do
    echo "$(date '+%F %T') sync start" >> "$LOG"
    rclone copy "$SRC" "$DEST" --min-age "$MIN_AGE" --transfers 4 \
        --exclude '*.copying' --exclude '*.tmp' -q >> "$LOG" 2>&1 &
    child=$!
    wait "$child"
    rc=$?
    child=""
    echo "$(date '+%F %T') sync done rc=$rc" >> "$LOG"
    [ -f "$STOP_FILE" ] && break
    sleep "$INTERVAL" &
    child=$!
    wait "$child"
    child=""
done
cleanup

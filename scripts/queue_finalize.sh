#!/usr/bin/env bash
# End-of-queue cleanup that runs ON THE VM and needs no colab CLI (its OAuth login expires
# after about 16 h, so the CLI may be locked out when the queue ends).
#
# run_queue.sh --finalize calls this from an EXIT trap (success, failure, SIGTERM/SIGINT or a
# `set -u` abort alike). It can also be run by hand:  bash scripts/queue_finalize.sh
#
# Steps, always in this order, each one runs even when an earlier one failed:
#   a. stop the periodic sync loop (scripts/sync_loop.sh)
#   b. final `rclone copy <runs root> <Drive runs path>` with NO --min-age (retried)
#   c. `rclone check --one-way` -> status file, uploaded to Drive as finalize_status_<UTC date-time>.txt
#      (a new name per queue: an earlier status file on Drive is never overwritten)
#   d. delete the rclone config and the Hugging Face token (shred -u, else rm)
#   e. release the runtime: write the sentinel $WORK_DIR/QUEUE_DONE (the watcher thread in the
#      kernel, scripts/colab_autostop.py, calls google.colab.runtime.unassign() when it sees it).
#      As a second path this script POSTs to http://$TBE_RUNTIME_ADDR/unassign itself, after a delay,
#      when the VM is still alive.
#
# The VM is NOT released when the copy or the check failed (the run folders on the VM disk would
# be lost); the secrets are deleted anyway. Set FINALIZE_SHUTDOWN_ON_FAILED_SYNC=1 to release anyway.
#
# Environment (all optional):
#   FINALIZE_RUNS_ROOT      VM folder with the runs   (default $EXTQA_RUNS_ROOT, else /content/work/runs)
#   FINALIZE_REMOTE         Drive runs path           (default gdrive:CaoHoc2026/WORKSPACE/runs/btl_nlp)
#   FINALIZE_WORK_DIR       default /content/work (sync.pid, STOP_SYNC, sentinel, status file live here)
#   FINALIZE_QUEUE_RC       exit code of the queue, only recorded in the status file
#   FINALIZE_NO_SHUTDOWN=1  clean up but do not release the VM (debugging): QUEUE_DONE is not written
#   FINALIZE_RCLONE_CONF    default $RCLONE_CONFIG, else /root/.config/rclone/rclone.conf
#   FINALIZE_SECRET_FILES   extra files to delete, colon separated
#   FINALIZE_COPY_ATTEMPTS  copy+check attempts (default 3), FINALIZE_RETRY_SLEEP seconds between them (20)
#   FINALIZE_DIRECT_UNASSIGN_DELAY  seconds to wait for the watcher before the direct POST (default 300, 0 = never)
#   FINALIZE_SHUTDOWN_ON_FAILED_SYNC  1 = release the VM even if the Drive copy is not verified
set -uo pipefail
# No `set -e`: a failing step must never prevent the later steps (above all deleting secrets).

WORK_DIR="${FINALIZE_WORK_DIR:-/content/work}"
RUNS_ROOT="${FINALIZE_RUNS_ROOT:-${EXTQA_RUNS_ROOT:-$WORK_DIR/runs}}"
REMOTE="${FINALIZE_REMOTE:-gdrive:CaoHoc2026/WORKSPACE/runs/btl_nlp}"
QUEUE_RC="${FINALIZE_QUEUE_RC:-unknown}"
SYNC_PIDFILE="${FINALIZE_SYNC_PIDFILE:-$WORK_DIR/sync.pid}"
STOP_FILE="${FINALIZE_STOP_FILE:-$WORK_DIR/STOP_SYNC}"
STATUS_FILE="${FINALIZE_STATUS_FILE:-$WORK_DIR/finalize_status.txt}"
REMOTE_STATUS_NAME="${FINALIZE_REMOTE_STATUS_NAME:-finalize_status_$(date -u +%Y%m%d-%H%M%S).txt}"
LOG_FILE="${FINALIZE_LOG_FILE:-$WORK_DIR/finalize.log}"
SENTINEL="${FINALIZE_SENTINEL:-$WORK_DIR/QUEUE_DONE}"
CLEANED_MARKER="${FINALIZE_CLEANED_MARKER:-$WORK_DIR/QUEUE_CLEANED}"
RCLONE_CONF="${FINALIZE_RCLONE_CONF:-${RCLONE_CONFIG:-/root/.config/rclone/rclone.conf}}"
NO_SHUTDOWN="${FINALIZE_NO_SHUTDOWN:-0}"
ATTEMPTS="${FINALIZE_COPY_ATTEMPTS:-3}"
RETRY_SLEEP="${FINALIZE_RETRY_SLEEP:-20}"
DIRECT_DELAY="${FINALIZE_DIRECT_UNASSIGN_DELAY:-300}"
SHUTDOWN_ON_FAILED_SYNC="${FINALIZE_SHUTDOWN_ON_FAILED_SYNC:-0}"
HF_DIR="${HF_HOME:-${HOME:-/root}/.cache/huggingface}"

mkdir -p "$WORK_DIR" 2>/dev/null || true
export RCLONE_STATS=0

log() {
    local line
    line="$(date '+%F %T') finalize: $*"
    echo "$line"
    echo "$line" >> "$LOG_FILE" 2>/dev/null || true
}

# --------------------------------------------------------------------------- #
# a. stop the sync loop
# --------------------------------------------------------------------------- #
SYNC_STATE="no sync loop found"
# A zombie (exited, not yet reaped by its parent) answers `kill -0` but is not running.
is_running() {
    local state
    state="$(ps -o stat= -p "$1" 2>/dev/null | tr -d '[:space:]')"
    [ -n "$state" ] && [ "${state:0:1}" != "Z" ]
}

stop_sync_loop() {
    mkdir -p "$(dirname "$STOP_FILE")" 2>/dev/null || true
    : > "$STOP_FILE" 2>/dev/null || true
    local pid
    pid="$(cat "$SYNC_PIDFILE" 2>/dev/null || true)"
    if [ -z "$pid" ] || ! is_running "$pid"; then
        return 0
    fi
    # Guard against a recycled pid: only stop something that really is the sync loop.
    if ! ps -p "$pid" -o args= 2>/dev/null | grep -q 'sync_loop'; then
        SYNC_STATE="pid $pid is not a sync loop, left alone"
        return 0
    fi
    kill -TERM "$pid" 2>/dev/null || true
    local waited=0
    while is_running "$pid" && [ "$waited" -lt 120 ]; do
        sleep 0.5
        waited=$((waited + 1))
    done
    if is_running "$pid"; then
        pkill -KILL -P "$pid" 2>/dev/null || true
        kill -KILL "$pid" 2>/dev/null || true
        SYNC_STATE="pid $pid killed (did not stop within 60 s)"
    else
        SYNC_STATE="pid $pid stopped"
    fi
}

log "start: queue exit code $QUEUE_RC, runs root $RUNS_ROOT -> $REMOTE"
stop_sync_loop
log "a. sync loop: $SYNC_STATE"

# --------------------------------------------------------------------------- #
# b + c. final copy (no --min-age) and one-way check, retried as a pair
# --------------------------------------------------------------------------- #
COPY_RC="skipped"
CHECK_RC="skipped"
USED_ATTEMPTS=0
CHECK_TAIL=""
SYNC_OK=0

if [ ! -d "$RUNS_ROOT" ]; then
    log "b. runs root $RUNS_ROOT does not exist: nothing to copy"
    COPY_RC="no runs dir"
    CHECK_RC="no runs dir"
    SYNC_OK=1
else
    EXCLUDES=(--exclude '*.copying' --exclude '*.tmp')
    for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
        USED_ATTEMPTS=$attempt
        log "b. rclone copy (attempt $attempt/$ATTEMPTS)"
        rclone copy "$RUNS_ROOT" "$REMOTE" --transfers 4 "${EXCLUDES[@]}" -q
        COPY_RC=$?
        log "b. copy rc=$COPY_RC"

        log "c. rclone check --one-way (attempt $attempt/$ATTEMPTS)"
        CHECK_OUT="$(mktemp 2>/dev/null || echo "$WORK_DIR/check.out")"
        rclone check --one-way "$RUNS_ROOT" "$REMOTE" --checkers 8 "${EXCLUDES[@]}" > "$CHECK_OUT" 2>&1
        CHECK_RC=$?
        CHECK_TAIL="$(tail -n 15 "$CHECK_OUT" 2>/dev/null)"
        rm -f "$CHECK_OUT"
        log "c. check rc=$CHECK_RC"

        if [ "$COPY_RC" -eq 0 ] && [ "$CHECK_RC" -eq 0 ]; then
            SYNC_OK=1
            break
        fi
        [ "$attempt" -lt "$ATTEMPTS" ] && sleep "$RETRY_SLEEP"
    done
fi

if [ "$SYNC_OK" -eq 1 ]; then VERDICT="SYNC_OK"; else VERDICT="SYNC_INCOMPLETE"; fi

mkdir -p "$(dirname "$STATUS_FILE")" 2>/dev/null || true
{
    echo "verdict: $VERDICT"
    echo "finished: $(date '+%F %T %z')"
    echo "queue_exit_code: $QUEUE_RC"
    echo "runs_root: $RUNS_ROOT"
    echo "remote: $REMOTE"
    echo "sync_loop: $SYNC_STATE"
    echo "copy_rc: $COPY_RC"
    echo "check_rc: $CHECK_RC (rclone check --one-way, exit 0 = every local file is on Drive)"
    echo "attempts: $USED_ATTEMPTS/$ATTEMPTS"
    echo "self_shutdown: $([ "$NO_SHUTDOWN" = "1" ] && echo "skipped (FINALIZE_NO_SHUTDOWN=1)" || echo "requested")"
    echo "next: delete rclone config and HF token, then write the sentinel"
    echo "--- rclone check output (last lines)"
    echo "$CHECK_TAIL"
} > "$STATUS_FILE" 2>/dev/null || true

rclone copyto "$STATUS_FILE" "$REMOTE/$REMOTE_STATUS_NAME" -q
log "c. status file uploaded: rc=$?"

# --------------------------------------------------------------------------- #
# d. delete secrets
# --------------------------------------------------------------------------- #
SECRETS_OK=1
wipe() {
    local file="$1"
    [ -e "$file" ] || [ -L "$file" ] || return 0
    command -v shred >/dev/null 2>&1 && shred -u "$file" 2>/dev/null
    rm -f "$file" 2>/dev/null
    if [ -e "$file" ] || [ -L "$file" ]; then
        log "d. FAILED to delete $file"
        SECRETS_OK=0
    else
        log "d. deleted $file"
    fi
}

wipe "$RCLONE_CONF"
for file in "$HF_DIR/token" "$HF_DIR/stored_tokens" "${HOME:-/root}/.huggingface/token"; do
    wipe "$file"
done
if [ -n "${FINALIZE_SECRET_FILES:-}" ]; then
    IFS=':' read -r -a extra <<< "$FINALIZE_SECRET_FILES"
    for file in "${extra[@]}"; do
        [ -n "$file" ] && wipe "$file"
    done
fi
{
    echo "--- after the upload"
    echo "secrets_deleted: $([ "$SECRETS_OK" -eq 1 ] && echo yes || echo NO)"
    echo "rclone_conf_present: $([ -e "$RCLONE_CONF" ] && echo YES || echo no)"
} >> "$STATUS_FILE" 2>/dev/null || true

# --------------------------------------------------------------------------- #
# e. release the runtime
# --------------------------------------------------------------------------- #
write_marker() {
    local target="$1"
    {
        echo "finished: $(date '+%F %T %z')"
        echo "verdict: $VERDICT"
        echo "queue_exit_code: $QUEUE_RC"
    } > "$target.tmp" 2>/dev/null && mv -f "$target.tmp" "$target" 2>/dev/null
}

write_marker "$CLEANED_MARKER"
RELEASE="no"
if [ "$NO_SHUTDOWN" = "1" ]; then
    log "e. self-shutdown skipped (FINALIZE_NO_SHUTDOWN=1); VM stays up"
elif [ "$SYNC_OK" -ne 1 ] && [ "$SHUTDOWN_ON_FAILED_SYNC" != "1" ]; then
    log "e. NOT releasing the VM: the Drive copy is not verified (verdict $VERDICT), results exist only on the VM disk"
else
    write_marker "$SENTINEL"
    RELEASE="yes"
    log "e. sentinel written: $SENTINEL (the kernel watcher should call runtime.unassign())"
fi

if [ "$RELEASE" = "yes" ] && [ "$DIRECT_DELAY" -gt 0 ] 2>/dev/null; then
    sleep "$DIRECT_DELAY"
    # Still running => the watcher did not release the VM. Same call runtime.unassign() makes.
    if [ -n "${TBE_RUNTIME_ADDR:-}" ]; then
        log "e. VM still alive $DIRECT_DELAY s after the sentinel: POST to the runtime manager"
        curl -sS -m 30 -X POST "http://$TBE_RUNTIME_ADDR/unassign" >> "$LOG_FILE" 2>&1
        log "e. direct unassign: curl rc=$?"
    else
        log "e. VM still alive $DIRECT_DELAY s after the sentinel and TBE_RUNTIME_ADDR is not set: leaving it idle"
    fi
fi

log "done: verdict $VERDICT, secrets_deleted=$([ "$SECRETS_OK" -eq 1 ] && echo yes || echo NO)"
[ "$SYNC_OK" -eq 1 ] && [ "$SECRETS_OK" -eq 1 ]

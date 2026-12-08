#!/usr/bin/env bash
# Run several jobs one after another (nohup-friendly), recording progress on Drive.
#
#   nohup bash scripts/run_queue.sh \
#       configs/train/b_viquad_xlmr_base.yaml \
#       configs/train/b_viquad_mbert.yaml \
#       "train --config configs/train/d_viquad2_xlmr_base_noans.yaml --set run.seed=123" \
#       > /content/work/queue.out 2>&1 &
#
# An item is either
#   * a path starting with configs/   -> python scripts/train.py --config <path>
#   * "<script> <arguments>"          -> python scripts/<script>.py <arguments>
#     (script: train, evaluate, eda, build_viquad_long, export_model, summarize_runs)
#
# Behaviour:
#   * runs the items sequentially and continues with the next one when an item fails
#   * stdout + stderr of every item are kept locally (--log-dir) and copied into the run
#     folder(s) the item created as stdout_stderr.log when the item ends
#   * a status table is rewritten after every change: <output root>/queue_status.txt
#   * exit code 0 if every item succeeded, 1 otherwise
#
# Options:
#   --file FILE         read more items from FILE (one per line, '#' starts a comment)
#   --output-root DIR   default $EXTQA_RUNS_ROOT or /content/drive/MyDrive/CaoHoc2026/WORKSPACE/runs/btl_nlp
#   --status-file FILE  default <output root>/queue_status.txt
#   --log-dir DIR       default /content/work/queue_logs
#   --finalize          when the queue ends for ANY reason (done, failed items, SIGTERM/SIGINT, abort),
#                       run scripts/queue_finalize.sh from an EXIT trap: stop the sync loop, final copy
#                       of the runs to Drive + rclone check, delete rclone.conf and the HF token, then
#                       release the VM (sentinel read by scripts/colab_autostop.py in the kernel).
#                       Also enabled by QUEUE_FINALIZE=1. OFF by default: it deletes credentials.
#   --no-shutdown       with --finalize: clean up but keep the VM (debugging); = FINALIZE_NO_SHUTDOWN=1
# Environment: PYTHON_BIN (default python); FINALIZE_* are described in scripts/queue_finalize.sh
set -uo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${EXTQA_RUNS_ROOT:-/content/drive/MyDrive/CaoHoc2026/WORKSPACE/runs/btl_nlp}"
STATUS_FILE=""
LOG_DIR="/content/work/queue_logs"
FINALIZE="${QUEUE_FINALIZE:-0}"
ITEMS=()

while [ "$#" -gt 0 ]; do
    case "$1" in
        --file)
            while IFS= read -r line || [ -n "$line" ]; do
                line="${line%%#*}"
                if [ -n "${line//[[:space:]]/}" ]; then ITEMS+=("$line"); fi
            done < "$2"
            shift 2 ;;
        --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
        --status-file) STATUS_FILE="$2"; shift 2 ;;
        --log-dir) LOG_DIR="$2"; shift 2 ;;
        --finalize) FINALIZE=1; shift ;;
        --no-shutdown) export FINALIZE_NO_SHUTDOWN=1; shift ;;
        -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
        *) ITEMS+=("$1"); shift ;;
    esac
done

if [ "${#ITEMS[@]}" -eq 0 ]; then
    echo "ERROR: no items given (see --help)" >&2
    exit 2
fi

STATUS_FILE="${STATUS_FILE:-$OUTPUT_ROOT/queue_status.txt}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$OUTPUT_ROOT" "$LOG_DIR" "$(dirname "$STATUS_FILE")"
export EXTQA_RUNS_ROOT="$OUTPUT_ROOT"
export PYTHONUNBUFFERED=1
cd "$REPO_ROOT"

TOTAL="${#ITEMS[@]}"
STATES=()
for ((i = 0; i < TOTAL; i++)); do STATES+=("PENDING"); done
QUEUE_STARTED="$(date '+%Y-%m-%d %H:%M:%S')"
FAILED=0
CURRENT=-1

write_status() {
    local tmp="${STATUS_FILE}.tmp" i
    {
        echo "queue started $QUEUE_STARTED | updated $(date '+%Y-%m-%d %H:%M:%S') | output root $OUTPUT_ROOT"
        for ((i = 0; i < TOTAL; i++)); do
            printf '[%d/%d] %s | %s\n' "$((i + 1))" "$TOTAL" "${STATES[$i]}" "${ITEMS[$i]}"
        done
    } > "$tmp"
    mv -f "$tmp" "$STATUS_FILE"
}

on_signal() {
    if [ "$CURRENT" -ge 0 ]; then
        STATES[$CURRENT]="INTERRUPTED at $(date '+%H:%M:%S')"
    fi
    write_status
    exit 143
}
trap on_signal TERM INT

# Runs on every way out of the script (normal end, failed items, on_signal's exit 143, a set -u
# abort). SIGKILL cannot be trapped; that is the only case it misses.
finalize_queue() {
    local rc=$?
    trap - EXIT TERM INT
    if [ "$FINALIZE" = "1" ]; then
        echo "=== finalizing the queue (exit code $rc)"
        FINALIZE_QUEUE_RC="$rc" FINALIZE_RUNS_ROOT="${FINALIZE_RUNS_ROOT:-$OUTPUT_ROOT}" \
            bash "$REPO_ROOT/scripts/queue_finalize.sh" \
            || echo "finalizer finished with a problem (rc=$?), see its status file"
    fi
    exit "$rc"
}
trap finalize_queue EXIT

format_seconds() {
    printf '%02d:%02d:%02d' "$(($1 / 3600))" "$((($1 % 3600) / 60))" "$(($1 % 60))"
}

write_status
for ((i = 0; i < TOTAL; i++)); do
    CURRENT=$i
    item="${ITEMS[$i]}"
    eval "words=($item)"            # honours quotes inside an item
    if [[ "${words[0]}" == configs/* ]]; then
        script="train"
        args=(--config "${words[@]}")
    else
        script="${words[0]}"
        args=("${words[@]:1}")
    fi

    log_file="$LOG_DIR/$(printf '%02d' "$((i + 1))")-${script}-$(date +%Y%m%d-%H%M%S).log"
    before="$(ls -1 "$OUTPUT_ROOT" 2>/dev/null | sort)"
    started_at=$SECONDS
    STATES[$i]="RUNNING since $(date '+%H:%M:%S') | local log $log_file"
    write_status

    echo "=== [$((i + 1))/$TOTAL] $PYTHON_BIN scripts/$script.py ${args[*]}"
    "$PYTHON_BIN" "scripts/$script.py" "${args[@]}" 2>&1 | tee "$log_file"
    rc="${PIPESTATUS[0]}"
    duration="$(format_seconds "$((SECONDS - started_at))")"

    # Run folders created by this item = entries that were not there before.
    after="$(ls -1 "$OUTPUT_ROOT" 2>/dev/null | sort)"
    new_runs="$(comm -13 <(echo "$before") <(echo "$after") | grep -v '^queue_status' || true)"
    run_names=""
    for run in $new_runs; do
        if [ -d "$OUTPUT_ROOT/$run" ]; then
            cp "$log_file" "$OUTPUT_ROOT/$run/stdout_stderr.log" 2>/dev/null || true
            run_names="$run_names $run"
        fi
    done

    if [ "$rc" -eq 0 ]; then
        STATES[$i]="DONE rc=0 $duration run=${run_names:- -}"
    else
        STATES[$i]="FAILED rc=$rc $duration run=${run_names:- -} | log $log_file"
        FAILED=$((FAILED + 1))
    fi
    CURRENT=-1
    write_status
done

echo "queue finished: $((TOTAL - FAILED)) ok, $FAILED failed" | tee -a "$STATUS_FILE"
[ "$FAILED" -eq 0 ]

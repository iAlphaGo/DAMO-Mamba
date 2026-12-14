#!/bin/bash
# DAGMamba training auto-restart wrapper.
# Usage: bash train_auto.sh [UIEB|LSUI]   (default: LSUI)
#
# Behavior:
#   - Runs train.py in an infinite loop.
#   - train.py itself auto-resumes from the latest netG_*.pt checkpoint
#     (see train.py: checkpoint_g['epoch'] + 1).
#   - If train.py crashes (NaN/OOM/uncaught exception), this loop restarts it
#     within WAIT_BEFORE_RESTART seconds.
#   - Append-only log keeps the full history of all runs.

set -u

# --- Config ---
PYTHON=/root/miniconda3/envs/WalMaFa/bin/python
TRAIN_SCRIPT=/root/autodl-tmp/DAGMamba/train.py
DATASET_NAME=${1:-LSUI}
export PYTHONUNBUFFERED=1
# 数据路径（train/val/test）由 options.py 根据 DATASET_NAME 推导：
#   /root/autodl-tmp/DAGMamba/datasets/<DATASET_NAME>/{train,val,test}/{raw,gt}

# Single-instance guard: prevent duplicated watchdogs from double-launching train.py.
LOCK_FILE=/tmp/dagmamba_watchdog_${DATASET_NAME}.lock
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Another ${DATASET_NAME} watchdog is already running; exiting." >&2
    exit 1
fi

# Same timestamp dir used by the current active run (per-dataset to avoid reuse).
TS_FILE=/tmp/dagmamba_ts_${DATASET_NAME}
if [ -f "$TS_FILE" ]; then
    TS=$(cat "$TS_FILE")
else
    TS=$(date +%Y%m%d_%H%M%S)
    echo "$TS" > "$TS_FILE"
fi
CKPT_DIR=/root/autodl-tmp/DAGMamba/outputs/checkpoints/$TS
LOG_DIR=/root/autodl-tmp/DAGMamba/outputs/logs/$TS
mkdir -p "$CKPT_DIR" "$LOG_DIR"

MAIN_LOG="$LOG_DIR/train.log"
WATCH_LOG="$LOG_DIR/watchdog.log"
WAIT_BEFORE_RESTART=10     # seconds to sleep after a crash

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$WATCH_LOG"
}

log "========================================"
log "Watchdog started. TS=$TS"
log "CKPT_DIR=$CKPT_DIR"
log "LOG_DIR =$LOG_DIR"
log "========================================"

RUN_COUNT=0

while true; do
    RUN_COUNT=$((RUN_COUNT + 1))

    # Safety: if there is already another train.py running (e.g. user launched
    # one manually), let it finish instead of double-running.
    # Match the exact python interpreter path + train.py to avoid picking up
    # our own bash process or the TRAE sandbox.
    EXISTING=$(pgrep -f "${PYTHON} ${TRAIN_SCRIPT}" | head -1)
    if [ -n "$EXISTING" ]; then
        log "[loop $RUN_COUNT] Another train.py already running (PID $EXISTING). Waiting..."
        # Wait until it finishes, then this outer loop continues naturally.
        while kill -0 "$EXISTING" 2>/dev/null; do
            sleep 30
        done
        log "[loop $RUN_COUNT] Existing train.py exited. Proceeding."
        continue
    fi

    log "[loop $RUN_COUNT] Launching train.py ..."
    # Guard against silent CPU fallback: CUDA init can transiently fail right
    # after another job releases the GPU. Retry instead of training on CPU.
    if ! "$PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
        log "[loop $RUN_COUNT] CUDA not available; retry in ${WAIT_BEFORE_RESTART}s..."
        sleep "$WAIT_BEFORE_RESTART"
        continue
    fi
    "$PYTHON" "$TRAIN_SCRIPT" \
        --dataset_name "$DATASET_NAME" \
        --checkpoints_dir "$CKPT_DIR" \
        --log_dir "$LOG_DIR" \
        >> "$MAIN_LOG" 2>&1 < /dev/null
    RC=$?
    log "[loop $RUN_COUNT] train.py exited, rc=$RC"

    # A clean exit (finished all epochs) should stop the loop.
    if [ "$RC" -eq 0 ]; then
        log "train.py finished successfully (rc=0). Watchdog exiting."
        break
    fi

    log "Will restart in ${WAIT_BEFORE_RESTART}s..."
    sleep "$WAIT_BEFORE_RESTART"
done

log "Watchdog stopped. Total runs: $RUN_COUNT"

#!/bin/bash
set -u

ROOT=/root/autodl-tmp/DAGMamba
PYTHON=/root/miniconda3/envs/WalMaFa/bin/python
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1

LOCK_FILE=/tmp/dagmamba_uieb_ablation_queue.lock
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "Another UIEB ablation queue is already running; exiting." >&2
    exit 1
fi

EXPERIMENTS=(A2_wo_mamba A4_fixed_4dir A5_wo_prior A6_wo_structure_fusion)
OUT_ROOT="$ROOT/ablation_experiments/outputs"
STATUS_LOG="$OUT_ROOT/queue_status.log"
mkdir -p "$OUT_ROOT"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$STATUS_LOG"
}

log "Queue started: ${EXPERIMENTS[*]}"

for EXP in "${EXPERIMENTS[@]}"; do
    EXP_DIR="$ROOT/ablation_experiments/$EXP"
    RUN_DIR="$OUT_ROOT/$EXP"
    CKPT_DIR="$RUN_DIR/checkpoints"
    LOG_DIR="$RUN_DIR/logs"
    mkdir -p "$CKPT_DIR" "$LOG_DIR"
    # 已完成（训练+测试+summary 落盘）的实验直接跳过，避免重启后重复训练/测试
    if [ -f "$RUN_DIR/finish.done" ]; then
        log "SKIP $EXP (already finished)"
        continue
    fi
    log "START $EXP"
    ATTEMPT=0

    while true; do
        ATTEMPT=$((ATTEMPT + 1))
        if ! "$PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
            log "$EXP attempt $ATTEMPT: CUDA unavailable, retrying"
            sleep 10
            continue
        fi

        "$PYTHON" "$EXP_DIR/train_copy.py" \
            --dataset_name UIEB \
            --checkpoints_dir "$CKPT_DIR" \
            --log_dir "$LOG_DIR" \
            >> "$LOG_DIR/train.log" 2>&1 < /dev/null
        RC=$?
        if [ "$RC" -eq 0 ]; then
            log "$EXP training finished"
            break
        fi
        log "$EXP attempt $ATTEMPT exited rc=$RC; restarting in 10s"
        sleep 10
    done

    if ! "$PYTHON" "$ROOT/ablation_experiments/finish_experiment.py" \
        --exp_dir "$EXP_DIR" --run_dir "$RUN_DIR" \
        >> "$RUN_DIR/finish.log" 2>&1; then
        log "FAIL $EXP during best-checkpoint selection/testing; queue stopped"
        exit 1
    fi
    log "DONE $EXP"
    touch "$RUN_DIR/finish.done"
done

log "ALL_DONE"

#!/bin/bash
# 到达 epoch 150 后判断 130/140/150 是否有 PSNR 提升；若无则停止训练
LOG=/root/autodl-tmp/DAGMamba/outputs/logs/20261119_230814/train.log
OUT=/root/autodl-tmp/DAGMamba/outputs/logs/20261119_230814/watch_ep150.log
BEST=30.032   # epoch 100 的 PSNR，当前最优

log() { echo "$(date '+%F %T') $*" >> "$OUT"; }
log "watcher started, best_psnr=$BEST"

while true; do
    if grep -aq "\[VAL ep 150\]" "$LOG"; then
        vals=$(grep -a "\[VAL ep 1[3-5][0-9]\]" "$LOG")
        log "ep150 reached; recent vals:"
        echo "$vals" >> "$OUT"
        maxp=$(echo "$vals" | sed -n 's/.*PSNR= *\([0-9.]*\).*/\1/p' | sort -g | tail -1)
        log "max_psnr_130_150=$maxp"
        improved=$(awk -v a="$maxp" -v b="$BEST" 'BEGIN{print (a>b)?1:0}')
        if [ "$improved" = "1" ]; then
            log "improved ($maxp > $BEST), let training continue"
            exit 0
        fi
        log "no improvement by ep150, stopping training"
        pkill -f "bash train_auto.sh"
        sleep 2
        pkill -f "DAGMamba/train.py"
        log "stop signals sent"
        exit 0
    fi
    sleep 60
done

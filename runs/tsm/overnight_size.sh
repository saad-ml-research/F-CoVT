#!/usr/bin/env bash
# Bigger anticipation model (TSM + teacher, with and without soft history), started when the token sweep has finished.
# Reference: 2 layers / 512 -> 10.0 and 11.2; 4 layers / 768 (seeds 0-4) -> 10.5 and 12.1.
# usage: nohup bash runs/tsm/overnight_size.sh > /workspace/outputs/overnight_size.log 2>&1 &
O=/workspace/outputs
source /workspace/envs/fl1/bin/activate; cd /workspace/F-CoVT
until grep -q "ALL DONE" $O/token_sweep.log 2>/dev/null || ! pgrep -f token_sweep.sh > /dev/null; do sleep 120; done
size() {   # size <tag> <blocks> <d> <seed0>
  echo "=== SIZE $1: $2 layers, width $3, seeds from $4 ($(date -u +%H:%M) UTC)"
  python runs/qwen3/04_probe.py none $O/tsm_bank --rows "tsm_t10_kd,tsm_t10_kd+hS" --seeds 5 --seed0 $4 --la "" --blocks $2 --d $3 \
      --recog $O/recog256v/recog.pt --tag size_$1 > $O/size_$1.log 2>&1
  grep "^oracle  \|^tsm_t10" $O/size_$1.log | grep -v " seed [0-9]" || { echo "SIZE FAILED: $1"; tail -5 $O/size_$1.log; }
}
size b4_d768_s10 4 768 10
size b4_d1024    4 1024 0
size b2_d768     2 768 0
echo SIZE ALL DONE

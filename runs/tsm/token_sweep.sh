#!/usr/bin/env bash
# How many TSM tokens should the student get? Same model (TSM only + teacher, with and without soft history), banks
# with finer time windows. Released TSM features are one vector per frame (30 fps), already pooled over space, so
# only the TIME resolution can change. Each config: build a bank, train 5 seeds, delete the bank.
#   name      recent 2 s           last 10 s          student tokens
#   ref       8 x 0.25 s           5 x 2 s            13   (run "novlm": 10.0 / 11.2)
#   r16       16 x 0.125 s         5 x 2 s            21
#   r60       60 (every frame)     5 x 2 s            65
#   h20       8 x 0.25 s           20 x 0.5 s         28
#   r16h20    16 x 0.125 s         20 x 0.5 s         36
#   r4s       16 x 0.25 s (4 s)    5 x 2 s            21
# usage: nohup bash runs/tsm/token_sweep.sh > /workspace/outputs/token_sweep.log 2>&1 &
F=/workspace/data/a101_feats/TSM_features/C10119_rgb; C=/workspace/data/a101_anticip/data/CSVs; O=/workspace/outputs
source /workspace/envs/fl1/bin/activate; cd /workspace/F-CoVT
run() {   # run <name> <rec_n> <rec_s> <hist_n>
  echo "=== CONFIG $1: recent $2 tokens over $3 s, last 10 s in $4 tokens ($(date -u +%H:%M) UTC)"
  python runs/tsm/01_bank.py $F $C $O/tsm_bank_$1 --rec_n $2 --rec_s $3 --hist_n $4 --hist_span 10 | tail -3 || { echo "BANK FAILED: $1"; return; }
  python runs/qwen3/04_probe.py none $O/tsm_bank_$1 --rows "tsm_t10_kd,tsm_t10_kd+hS" --seeds ${SEEDS:-5} --la "" --hist_keep 0 \
      --recog $O/recog256v/recog.pt --tag tok_$1 || echo "PROBE FAILED: $1"
  rm -rf $O/tsm_bank_$1
}
for c in ${CONFIGS:-"r16 16 2 5" "h20 8 2 20" "r16h20 16 2 20" "r4s 16 4 5" "r60 60 2 5"}; do run $c; done
grep "=== CONFIG\|^oracle  \|^tsm_t10\|FAILED" $O/token_sweep.log | grep -v " seed [0-9]" > $O/token_sweep_summary.txt
echo ALL DONE; cat $O/token_sweep_summary.txt

#!/bin/bash
# Long frame memory: the 12 detailed frames of the last minute + one token per frame for a much longer past.
#   s300 = 32 frames over the previous 5 minutes | w64 = 64 frames over the whole recording so far
# Step 1 builds the two memories from the frame bank; step 2 is a 1-seed, 1-epoch test of every row; step 3 (only if the
# test passed) trains two jobs side by side, 5 seeds each: with action history, and without.
# Summary: /workspace/outputs/mem_summary.txt
cd /workspace/F-CoVT; source /workspace/envs/fl1/bin/activate
O=/workspace/outputs; V=/workspace/data/a101_vlm; F=$O/siglip2_both_lr/vit.pt; S=$O/mem_summary.txt; : > $S
[ -f $O/mem_s300.pt ] || python runs/qwen3/25_frame_memory.py $V $O/siglip2_framebank $O/mem_s300.pt --n 32 --span 300 >> $S 2>&1
[ -f $O/mem_w64.pt ]  || python runs/qwen3/25_frame_memory.py $V $O/siglip2_framebank $O/mem_w64.pt --n 64 --span 0 >> $S 2>&1
[ -f $O/mem_s300.pt ] && [ -f $O/mem_w64.pt ] || { echo "BUILD FAILED" >> $S; exit 1; }
M="s300=$O/mem_s300.pt,w64=$O/mem_w64.pt"
RH="fr_both_kd+hS,frm_s300_kd+hS,frm_w64_kd+hS,fm_w64_kd+hS"; RN="fr_both_kd,frm_s300_kd,frm_w64_kd,fm_w64_kd"
python runs/qwen3/04_probe.py none $O/tsm_bank --la "" --dino $F --mem $M --recog $O/recog_ctx16/recog.pt --tag mem_smoke --seeds 1 --epochs 1 \
  --rows "$RH,fm_w64_kd" > $O/mem_smoke_probe.log 2>&1
n=$(grep "^fr_\|^frm_\|^fm_" $O/mem_smoke_probe.log | grep -vc " seed ")
grep "^frame memory" $O/mem_smoke_probe.log >> $S
[ "$n" = 5 ] && echo "SMOKE OK ($n rows)" >> $S || { echo "SMOKE FAILED ($n of 5 rows): $(grep -v Warning $O/mem_smoke_probe.log | tail -3 | cut -c1-300)" >> $S; exit 1; }
probe() { tag=$1; shift; python runs/qwen3/04_probe.py none $O/tsm_bank --la "" --dino $F --mem $M --seeds 5 --tag $tag "$@" > $O/${tag}_probe.log 2>&1
          { echo "== $tag"; grep "^oracle  \|^fr_\|^frm_\|^fm_" $O/${tag}_probe.log | grep -v " seed " || tail -2 $O/${tag}_probe.log | cut -c1-300; } >> $S; }
( probe mem_hist --recog $O/recog_ctx16/recog.pt --rows "$RH" ) &
( probe mem_nohist --rows "$RN" ) &
wait
echo "mem finished" >> $S; cat $S

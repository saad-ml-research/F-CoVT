#!/bin/bash
# Assembly101 (fixed camera, full set): the two sweeps for the side-by-side figures. Single models, 5 seeds, no logit
# adjustment; every row = video (TSM, last 10 s + last 2 s) + teacher + what the row adds.
#   A. number of past actions: soft history of the last N actions (context recognizer), N = 0, 1, 2, 4, 8, 16; no frame tokens
#   B. how far back the frames reach, one SigLIP 2 token per frame: none | last 1.5 s (4 frames) | last 60 s (12) |
#      last 5 min (32) | whole recording so far (64); without action history, and with it (last 8 actions)
# A 1-seed, 1-epoch test of every row runs first. Summary: /workspace/outputs/a101_sweeps_summary.txt
cd /workspace/F-CoVT; source /workspace/envs/fl1/bin/activate
O=/workspace/outputs; V=/workspace/data/a101_vlm; S=$O/a101_sweeps_summary.txt; : > $S
mem() { [ -f $O/mem_$1.pt ] || python runs/qwen3/25_frame_memory.py $V $O/siglip2_framebank $O/mem_$1.pt --n $2 --span $3 2>&1 | grep "validation\|saved" >> $S; }
mem rec4 4 1.5; mem m60 12 60; mem s300 32 300; mem w64 64 0
M="rec4=$O/mem_rec4.pt,m60=$O/mem_m60.pt,s300=$O/mem_s300.pt,w64=$O/mem_w64.pt"; R=$O/recog_ctx16/recog.pt
RA="tsm_t10_kd,tsm_t10_kd+hS1,tsm_t10_kd+hS2,tsm_t10_kd+hS4,tsm_t10_kd+hS8,tsm_t10_kd+hS16"
RB="tsm_t10_kd,fm_rec4_kd,fm_m60_kd,fm_s300_kd,fm_w64_kd"
RC="tsm_t10_kd+hS,fm_rec4_kd+hS,fm_m60_kd+hS,fm_s300_kd+hS,fm_w64_kd+hS"
python runs/qwen3/04_probe.py none $O/tsm_bank --la "" --mem $M --recog $R --tag a101_sw_smoke --seeds 1 --epochs 1 --rows "$RA,fm_rec4_kd,fm_m60_kd+hS" > $O/a101_sw_smoke_probe.log 2>&1
n=$(grep "^tsm_t10\|^fm_" $O/a101_sw_smoke_probe.log | grep -vc " seed ")
[ "$n" = 8 ] && echo "SMOKE OK ($n rows)" >> $S || { echo "SMOKE FAILED ($n of 8 rows): $(grep -v Warning $O/a101_sw_smoke_probe.log | tail -3 | cut -c1-300)" >> $S; exit 1; }
probe() { tag=$1; shift; python runs/qwen3/04_probe.py none $O/tsm_bank --la "" --seeds 5 --tag $tag "$@" > $O/${tag}_probe.log 2>&1
          { echo "== $tag"; grep "^oracle  \|^tsm_t10\|^fm_" $O/${tag}_probe.log | grep -v " seed " || tail -2 $O/${tag}_probe.log | cut -c1-300; } >> $S; }
( probe a101_sw_actions --recog $R --rows "$RA" ) &
( probe a101_sw_frames --mem $M --rows "$RB" ) &
( probe a101_sw_frames_hist --mem $M --recog $R --rows "$RC" ) &
wait
echo "a101 sweeps finished" >> $S; cat $S

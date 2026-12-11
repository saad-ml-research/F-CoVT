#!/bin/bash
# Ego-Exo4D keysteps, fixed camera (each take's best_exo), the subset of runs/egoexo/00_pick.py: the same two sweeps as
# runs/final/a101_sweeps.sh, same rows, same code. Video features: the released Omnivore features (last 10 s + recent).
# Steps: bank -> recognizer (past-step labels, out-of-fold by take) -> SigLIP 2 frame bank (2 frames per second) ->
# memories -> 1-epoch test -> three jobs side by side (5 seeds). Summary: /workspace/outputs/egoexo_sweeps_summary.txt
cd /workspace/F-CoVT; source /workspace/envs/fl1/bin/activate
R=/workspace/data/egoexo; O=/workspace/outputs; B=$O/egoexo_sub_exo; FB=$O/egoexo_framebank; S=$O/egoexo_sweeps_summary.txt; : > $S
[ -f $B/validation.pt ] || python runs/egoexo/01_bank.py $R $B --view exo --uid_file $R/subset_uids.txt 2>&1 | grep "view exo\|saved\|never occur" >> $S
[ -f $B/validation.pt ] || { echo "BANK FAILED" >> $S; exit 1; }
[ -f $B/recog.pt ] || python runs/egoexo/02_recog.py $R $B 2>&1 | grep "top-1\|past steps\|saved\|Error" | cut -c1-300 >> $S
[ -f $B/recog.pt ] || { echo "RECOGNIZER FAILED" >> $S; exit 1; }
python runs/egoexo/03_frame_bank.py $R $B $FB > $O/egoexo_framebank.log 2>&1; tail -1 $O/egoexo_framebank.log | cut -c1-300 >> $S
mem() { [ -f $O/egoexo_mem_$1.pt ] || python runs/egoexo/04_memory.py $B $FB $O/egoexo_mem_$1.pt --n $2 --span $3 2>&1 | grep "validation\|saved" >> $S; }
mem rec4 4 1.5; mem m60 12 60; mem s300 32 300; mem w64 64 0
[ -f $O/egoexo_mem_w64.pt ] || { echo "MEMORY FAILED" >> $S; exit 1; }
M="rec4=$O/egoexo_mem_rec4.pt,m60=$O/egoexo_mem_m60.pt,s300=$O/egoexo_mem_s300.pt,w64=$O/egoexo_mem_w64.pt"; RG=$B/recog.pt
RA="tsm_t10_kd,tsm_t10_kd+hS1,tsm_t10_kd+hS2,tsm_t10_kd+hS4,tsm_t10_kd+hS8,tsm_t10_kd+hS16"
RB="tsm_t10_kd,fm_rec4_kd,fm_m60_kd,fm_s300_kd,fm_w64_kd"
RC="tsm_t10_kd+hS,fm_rec4_kd+hS,fm_m60_kd+hS,fm_s300_kd+hS,fm_w64_kd+hS"
python runs/qwen3/04_probe.py none $B --la "" --mem $M --recog $RG --tag egoexo_sw_smoke --seeds 1 --epochs 1 --rows "$RA,fm_rec4_kd,fm_m60_kd+hS" > $O/egoexo_sw_smoke_probe.log 2>&1
n=$(grep "^tsm_t10\|^fm_" $O/egoexo_sw_smoke_probe.log | grep -vc " seed ")
[ "$n" = 8 ] && echo "SMOKE OK ($n rows)" >> $S || { echo "SMOKE FAILED ($n of 8 rows): $(grep -v Warning $O/egoexo_sw_smoke_probe.log | tail -3 | cut -c1-300)" >> $S; exit 1; }
probe() { tag=$1; shift; python runs/qwen3/04_probe.py none $B --la "" --seeds 5 --tag $tag "$@" > $O/${tag}_probe.log 2>&1
          { echo "== $tag"; grep "^oracle  \|^tsm_t10\|^fm_" $O/${tag}_probe.log | grep -v " seed " || tail -2 $O/${tag}_probe.log | cut -c1-300; } >> $S; }
( probe egoexo_sw_actions --recog $RG --rows "$RA" ) &
( probe egoexo_sw_frames --mem $M --rows "$RB" ) &
( probe egoexo_sw_frames_hist --mem $M --recog $RG --rows "$RC" ) &
wait
echo "egoexo sweeps finished" >> $S; cat $S

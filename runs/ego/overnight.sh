#!/bin/bash
# Head-mounted camera, anticipation runs on the frame features of extract.sh (video-only model + teacher, single models,
# 5 seeds, no logit adjustment). Three jobs side by side: SigLIP 2 variants, the experts (both without action history), and the
# video-only model with action history from each camera's own recognizer.
# Summary: /workspace/outputs/ego_overnight_summary.txt
cd /workspace/F-CoVT; source /workspace/envs/fl1/bin/activate
O=/workspace/outputs; B=$O/tsm_bank_ego; S=$O/ego_overnight_summary.txt; : > $S
probe() { tag=$1; shift; python runs/qwen3/04_probe.py none $B --seeds 5 --la "" --tag $tag "$@" > $O/${tag}_probe.log 2>&1
          { echo "== $tag"; grep "^oracle  \|^dino\|^tx_\|^tsm_t10" $O/${tag}_probe.log | grep -v " seed " || tail -2 $O/${tag}_probe.log | cut -c1-300; } >> $S; }
( for t in p576 p1024 motion g6; do
    [ -f $O/ego_siglip2_$t/vit.pt ] && probe ego_sig_$t --rows "dino_t10_kd" --dino $O/ego_siglip2_$t/vit.pt
  done ) &
( ex=""; rows=""; all=""
  for e in dino depth sam hands; do
    [ -f $O/ego_experts/$e.pt ] || continue
    k=9; [ $e = hands ] && k=2
    ex="$ex,$e=$O/ego_experts/$e.pt"; rows="$rows,tx_${e}${k}_kd"; all="${all}_${e}${k}"
  done
  [ -n "$ex" ] && probe ego_experts --rows "${rows#,},tx${all}_kd" --experts "${ex#,}" ) &
( # action history from each camera's own recognizer (16 actions of context), head-mounted and fixed camera on the same clips
  probe ego_hist --rows "tsm_t10_kd+hS" --recog $O/recog_ego_ctx16/recog.pt
  B=$O/tsm_bank_exo_matched; probe exom_hist --rows "tsm_t10_kd+hS" --recog $O/recog_exom_ctx16/recog.pt ) &
wait
echo "overnight finished" >> $S; cat $S

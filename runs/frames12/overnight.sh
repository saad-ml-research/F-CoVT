#!/bin/bash
# Frame-interaction tests on the 12 SigLIP 2 frames (8 older + 4 recent), fixed camera, full set.
# All rows: video-only model + teacher + a variant of the frame tokens, NO action history, single models, 5 seeds, no logit adjustment.
# Step 1: the 12 frames from ONE source (the 448 x 252 frames), so differences between frames are clean.
# Step 2: three jobs side by side. Summary: /workspace/outputs/f12_summary.txt
cd /workspace/F-CoVT; source /workspace/envs/fl1/bin/activate
O=/workspace/outputs; F=$O/siglip2_both_lr/vit.pt; S=$O/f12_summary.txt
[ -f $F ] || python runs/qwen3/22_siglip_grid.py /workspace/data/a101_vlm $O/siglip2_both_lr --frames_dir frames --patches 576 --which both > $O/siglip2_both_lr_extract.log 2>&1
[ -f $F ] || { echo "extraction failed: $(tail -1 $O/siglip2_both_lr_extract.log | cut -c1-300)" > $S; exit 1; }
: > $S
probe() { tag=$1; shift; python runs/qwen3/04_probe.py none $O/tsm_bank --la "" --dino $F --tag $tag "$@" > $O/${tag}_probe.log 2>&1
          { echo "== $tag ($*)"; grep "^oracle  \|^fr_\|^tsm_t10" $O/${tag}_probe.log | grep -v " seed " || tail -2 $O/${tag}_probe.log | cut -c1-300; } >> $S; }
( probe f12_a --seeds 5 --rows "tsm_t10_kd,fr_both_kd,fr_old_kd,fr_rec_kd,fr_mis_kd,fr_shuf_kd" ) &
( probe f12_b --seeds 5 --rows "fr_cls_kd,fr_diff_kd,fr_diffrec_kd,fr_near_kd,fr_far_kd" ) &
( probe f12_deep --seeds 5 --blocks 4 --rows "fr_both_kd"
  probe f12_rep --seeds 5 --seed0 5 --rows "tsm_t10_kd,fr_rec_kd,fr_old_kd,fr_both_kd" ) &
wait
echo "f12 finished" >> $S; cat $S

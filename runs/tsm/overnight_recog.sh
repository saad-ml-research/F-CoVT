#!/usr/bin/env bash
# Bigger / multi-scale recognizers, then the reference anticipation model (2 layers, width 512, TSM + teacher) with each
# recognizer's soft history. Reference recognizer: flat, 1 layer, width 512, 8 windows -> validation top-1 35.7 and
# anticipation 11.2 +- 0.4 with soft history (run "novlm").
# usage: nohup bash runs/tsm/overnight_recog.sh > /workspace/outputs/overnight_recog.log 2>&1 &
F=/workspace/data/a101_feats/TSM_features/C10119_rgb; C=/workspace/data/a101_anticip/data/CSVs; O=/workspace/outputs
source /workspace/envs/fl1/bin/activate; cd /workspace/F-CoVT
rec() {   # rec <name> <win> <arch> <layers> <d>
  echo "=== RECOGNIZER $1: $3, $4 layers, width $5, $2 windows ($(date -u +%H:%M) UTC)"
  python runs/qwen3/06_recog.py $F $C $O/recog_$1 --K 256 --win $2 --arch $3 --layers $4 --d $5 --cache $O/recog_feats_w$2.npz > $O/rec_$1.log 2>&1
  grep "recognizer (" $O/rec_$1.log || { echo "RECOGNIZER FAILED: $1"; tail -5 $O/rec_$1.log; return; }
  python runs/qwen3/04_probe.py none $O/tsm_bank --rows "tsm_t10_kd+hS" --seeds ${SEEDS:-5} --la "" --recog $O/recog_$1/recog.pt --tag rec_$1 > $O/rec_$1_probe.log 2>&1
  grep "^oracle  \|^tsm_t10" $O/rec_$1_probe.log | grep -v " seed [0-9]" || { echo "PROBE FAILED: $1"; tail -5 $O/rec_$1_probe.log; }
}
echo "=== smoke test of the U-Net (1 epoch, 2 folds)"
python runs/qwen3/06_recog.py $F $C $O/recog_smoke --K 8 --win 32 --arch unet --layers 1 --epochs 1 --folds 2 --cache $O/recog_feats_w32.npz 2>&1 | tail -4
rm -rf $O/recog_smoke
rec unet     32 unet 2 512
rec unet768  32 unet 2 768
rec flat4w   8  flat 4 768
rec flat4w32 32 flat 4 768
rec flat2    8  flat 2 512
echo RECOG ALL DONE

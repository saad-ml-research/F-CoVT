#!/bin/bash
# Head-mounted camera: frame features for the clips of tsm_bank_ego (frames from 23_view_frames.py).
# SigLIP 2 in four forms, then the four single-frame experts on the last frame. Each part is skipped if its file exists,
# and a part that fails does not stop the others. Log: /workspace/outputs/ego_extract.log
cd /workspace/F-CoVT; source /workspace/envs/fl1/bin/activate
V=/workspace/data/a101_vlm_ego; O=/workspace/outputs
sig() { n=$1; shift; [ -f $O/ego_siglip2_$n/vit.pt ] && { echo "[siglip $n] exists"; return; }
        python runs/qwen3/22_siglip_grid.py $V $O/ego_siglip2_$n --frames_dir frames "$@" 2>&1 | grep -v "Warning\|UNEXPECTED\|Notes" | tail -2 || echo "[siglip $n] FAILED"; }
sig p576 --patches 576
sig p1024 --patches 1024
sig motion --patches 1024 --motion 0.4
sig g6 --patches 1024 --grid 6
python -c "import mediapipe" 2>/dev/null || python -m pip install -q mediapipe 2>&1 | tail -1 || uv pip install --python "$(which python)" mediapipe 2>&1 | tail -1
for e in dino depth sam hands; do
  python runs/qwen3/17_frame_experts.py $V $O/ego_experts --experts $e --hw 336,448 > $O/ego_expert_$e.log 2>&1 \
    && echo "[$e] ok: $(grep saved $O/ego_expert_$e.log | tail -1)" || echo "[$e] FAILED: $(tail -1 $O/ego_expert_$e.log | cut -c1-300)"
done
echo "extraction finished"

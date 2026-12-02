#!/usr/bin/env bash
# Ego-Exo4D: the full set of ideas on both views (head-mounted first, then the best fixed camera). Each group is its own
# training run with the plain model (tsm_t10_kd) repeated inside it as the same-run reference; a failing group does not
# stop the others. Summary tables: /workspace/outputs/egoexo_all_summary.txt
# usage: nohup bash runs/egoexo/run_all.sh > /workspace/outputs/egoexo_all.log 2>&1 &
R=/workspace/data/egoexo; O=/workspace/outputs; SEEDS=${SEEDS:-5}; VIEWS=${VIEWS:-"ego exo"}
source /workspace/envs/fl1/bin/activate; cd /workspace/F-CoVT
group() {   # group <view> <name> <rows> [extra args]
  local v=$1 g=$2 rows=$3; shift 3
  echo "=== VIEW $v GROUP $g  ($(date -u +%H:%M) UTC)"
  python runs/qwen3/04_probe.py none $O/egoexo_bank_$v --rows "$rows" --seeds $SEEDS --la "" --recog $O/egoexo_bank_$v/recog.pt \
      --save_val $O/val_preds_egoexo_${v}_$g --tag egoexo_${v}_$g "$@" || echo "GROUP FAILED: $v $g"
}
for v in $VIEWS; do
  echo "=== VIEW $v: recognizer"
  python runs/egoexo/02_recog.py $R $O/egoexo_bank_$v || { echo "RECOGNIZER FAILED: $v"; continue; }
  echo "=== VIEW $v: text history features"
  python runs/qwen3/11_text_feats.py unused $O/egoexo_bank_$v/recog.pt $O/egoexo_text_$v --names $O/egoexo_bank_$v/names.json || echo "TEXT FAILED: $v"
  group $v hist  "tsm_t10,tsm_t10_kd,tsm_t10_kd+hS,tsm_t10_kd+hS3,tsm_t10_kd+hS15,tsm_t10_kd+hP,hlab+hS"
  group $v ceil  "tsm_t10_kd,hlab+hT,tsm_t10_kd+hT"
  group $v train "tsm_t10_kd,tsm_t10_kd+hSc,tsm_t10_kd+hAS,tsm_t10_kd+hTS"
  [ -f $O/egoexo_text_$v/text.pt ] && group $v text "tsm_t10_kd,tsm_t10_kd+hXP,tsm_t10_kd+hX" --text $O/egoexo_text_$v/text.pt
  group $v rl    "tsm_t10_kd,tsm_t10_kd#hit,tsm_t10_kd#bal"
done
grep "=== VIEW\|recognizer top-1\|past steps per segment\|^oracle  \|^tsm_t10\|^hlab\|FAILED\|kept RL epoch" $O/egoexo_all.log | grep -v " seed [0-9]" > $O/egoexo_all_summary.txt
echo ALL DONE; cat $O/egoexo_all_summary.txt

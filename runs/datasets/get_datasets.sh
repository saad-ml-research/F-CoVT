#!/usr/bin/env bash
# Downloads three datasets in parallel (one lane per download server), each job under its own size cap, all resumable:
#   lane 1  EPIC-KITCHENS-100 annotations + RULSTM pre-extracted features, then MECCANO (videos + annotations)
#   lane 2  IKEA ASM (shared Google Drive folder; depth / point-cloud files skipped)
#   lane 3  EPIC-KITCHENS-100 videos (official downloader)
# No GPU needed. Run again to resume. Logs: $LOG/<job>.log, summary: $LOG/summary.txt
# usage: nohup bash runs/datasets/get_datasets.sh > /workspace/outputs/datasets_main.log 2>&1 &
ROOT=${ROOT:-/workspace/data}; LOG=${LOG:-/workspace/outputs/datasets}; PY=${PY:-/workspace/envs/fl1/bin/python}
CAP_RULSTM=${CAP_RULSTM:-160}; CAP_MECCANO=${CAP_MECCANO:-40}; CAP_IKEA=${CAP_IKEA:-110}; CAP_EKVID=${CAP_EKVID:-180}   # GB
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0"); HERE=$(dirname "$SELF")
export ROOT LOG PY
mkdir -p "$ROOT" "$LOG"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
gb() { du -s --block-size=1G "$1" 2>/dev/null | cut -f1; }

fetch() {                                   # fetch <url> <dir>: resumable download, prints the size first
  local url=$1 dir=$2; mkdir -p "$dir"
  say "size of $(basename "$url"): $(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{s=$2} END{printf "%.1f GB", s/1e9}')"
  if command -v wget >/dev/null; then wget -c -nv --tries=30 --timeout=60 -P "$dir" "$url"
  else (cd "$dir" && curl -L -C - --retry 30 --retry-delay 10 -O "$url"); fi
}
unpack() {                                  # unpack <zip> <dir>, once
  local z=$1 d=$2; [ -f "$z" ] || return 1; [ -f "$z.unpacked" ] && return 0
  mkdir -p "$d"; { unzip -q -o "$z" -d "$d" 2>/dev/null || "$PY" -m zipfile -e "$z" "$d"; } && touch "$z.unpacked"
}
capped() {                                  # capped <job> <dir> <cap GB>: run the job; stop it if <dir> grows past the cap
  local job=$1 dir=$2 cap=$3; mkdir -p "$dir"
  setsid bash "$SELF" __job "$job" > "$LOG/$job.log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep "${POLL:-60}"
    if [ "$(gb "$dir")" -ge "$cap" ]; then
      kill -TERM -- -$pid 2>/dev/null; sleep 3; kill -KILL -- -$pid 2>/dev/null
      echo "STOPPED: $dir reached the cap of $cap GB" >> "$LOG/$job.log"; break
    fi
  done
  wait $pid 2>/dev/null; local rc=$?
  echo "$job: exit $rc, $(du -sh "$dir" 2>/dev/null | cut -f1) in $dir" >> "$LOG/status.txt"
}

ek_feats() {                                # EPIC-KITCHENS-100: annotations + RULSTM per-frame features (lmdb; rgb 83 GB, flow 83 GB, obj 42 GB)
  local d=$ROOT/ek100 B=https://iplab.dmi.unict.it/sharing/rulstm/features/ek100; mkdir -p "$d/rulstm_data"; cd "$d"
  [ -d annotations ] || git clone -q https://github.com/epic-kitchens/epic-kitchens-100-annotations annotations
  [ -d rulstm ] || git clone -q https://github.com/antoninofurnari/rulstm rulstm
  say "annotations: $(ls annotations | tr '\n' ' ')"; say "RULSTM csv files: $(ls rulstm/RULSTM/data/ek100 2>/dev/null | tr '\n' ' ')"
  for m in ${FEATS:-rgb}; do                # FEATS="rgb obj flow" for more
    if fetch "$B/${m}_full/data.mdb" "$d/rulstm_data/$m"; then say "ok $m"; else say "FAILED $m"; fi
  done
  say "RULSTM features: $(du -sh rulstm_data | cut -f1)"; ls -la rulstm_data/*
}
meccano() {                                 # MECCANO: videos + annotations (RGB frame and depth frame archives are NOT downloaded)
  local d=$ROOT/meccano B=https://iplab.dmi.unict.it/sharing/MECCANO; mkdir -p "$d"; cd "$d"
  [ -d code ] || git clone -q https://github.com/fpv-iplab/MECCANO code
  for f in MECCANO_action_annotations MECCANO_verb_temporal_annotations MECCANO_NAO_bounding_box_annotations \
           MECCANO_active_object_bounding_box_annotations MECCANO_hands_bounding_box_annotations MECCANO_Gaze_data MECCANO_RGB_Videos; do
    if fetch "$B/$f.zip" "$d/zips" && unpack "$d/zips/$f.zip" "$d/$f"; then say "ok $f"; else say "FAILED $f"; fi
  done
  say "MECCANO: $(du -sh . | cut -f1)"; find . -maxdepth 2 -not -path './code/*' | head -60
}
ikea() {                                    # IKEA ASM: Google Drive folder
  local d=$ROOT/ikea_asm; mkdir -p "$d"; cd "$d"
  [ -d code ] || git clone -q https://github.com/IkeaASM/IKEA_ASM_Dataset code
  "$PY" -c "import gdown" 2>/dev/null || uv pip install -q --python "$PY" gdown || pip install -q gdown
  "$PY" "$HERE/ikea_asm_drive.py" "$d/drive"; say "drive script exit $?"
  say "IKEA ASM: $(du -sh . | cut -f1)"
}
ekvid() {                                   # EPIC-KITCHENS-100 videos (official downloader; slow server; skips finished files)
  local d=$ROOT/ek100; mkdir -p "$d"; cd "$d"
  [ -d dl ] || git clone -q https://github.com/epic-kitchens/epic-kitchens-download-scripts dl
  cd dl
  for attempt in 1 2 3 4 5 6; do
    "$PY" epic_downloader.py --videos --output-path "$d" && break
    say "downloader stopped (attempt $attempt), retrying in 60 s"; sleep 60
  done
  say "videos: $(find "$d/EPIC-KITCHENS" -iname '*.mp4' 2>/dev/null | wc -l) files, $(du -sh "$d/EPIC-KITCHENS" 2>/dev/null | cut -f1)"
}
[ -n "$JOBS_OVERRIDE" ] && source "$JOBS_OVERRIDE"            # (tests only)
if [ "$1" = __job ]; then "$2"; exit $?; fi

echo "-- run $(date -u +%F_%H:%M) lanes: ${LANES:-all}" >> "$LOG/status.txt"
say "start; caps (GB): EPIC features $CAP_RULSTM, MECCANO $CAP_MECCANO, IKEA $CAP_IKEA, EPIC videos $CAP_EKVID"
LANES=${LANES:-"ek_feats meccano ikea ekvid"}                  # e.g. LANES="meccano ikea" to run only those
on() { case " $LANES " in *" $1 "*) return 0;; esac; return 1; }
( on ek_feats && capped ek_feats "$ROOT/ek100/rulstm_data" "$CAP_RULSTM"; on meccano && capped meccano "$ROOT/meccano" "$CAP_MECCANO" ) &
on ikea  && capped ikea  "$ROOT/ikea_asm" "$CAP_IKEA" &
on ekvid && capped ekvid "$ROOT/ek100/EPIC-KITCHENS" "$CAP_EKVID" &
wait
{ echo "== status"; cat "$LOG/status.txt"; echo "== sizes"; du -sh "$ROOT"/ek100/* "$ROOT"/meccano "$ROOT"/ikea_asm 2>/dev/null
  echo "== problems"; grep -H "FAILED\|STOPPED\|rror" "$LOG"/*.log 2>/dev/null | cut -c1-300 | tail -40; } > "$LOG/summary.txt"
say "ALL DONE"; cat "$LOG/summary.txt"

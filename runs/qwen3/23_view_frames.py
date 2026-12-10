"""Frames of ANOTHER camera view (e.g. a head-mounted camera) for the clips of a video bank made with
runs/tsm/01_bank.py --view <view> --drop_missing. Writes a folder in the layout of a101_vlm, so 22_siglip_grid.py and
17_frame_experts.py run on it unchanged, with the clips in the bank's order:
  <out>/train.json, validation.json = [{id, seq, start, y, recent: 4 frames at -1.5, -1.0, -0.5, 0 s before the cut, hist: []}]
  <out>/frames/<recording>/<frame30:06d>.jpg at the video's own resolution (30-fps frame numbers, as in the labels)
Videos are streamed one recording at a time from the HF dataset and deleted. Resumable.
usage: python 23_view_frames.py /workspace/outputs/tsm_bank_ego /workspace/data/a101_vlm_ego --view HMC_84358933_mono10bit [--limit_rec 2]
"""
import argparse, json, os, shutil, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("HF_HOME", "/workspace/hf")
from concurrent.futures import ThreadPoolExecutor
import decord
import torch
from PIL import Image
from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("bank"); ap.add_argument("out")
ap.add_argument("--view", required=True)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--limit_rec", type=int, default=0)
ap.add_argument("--hist", action="store_true", help="also the 8 older frames over the last minute (-60 ... -7.5 s), as a101_vlm has for "
                "the fixed camera; frames already on disk are kept, only the missing ones are read from the video")
a = ap.parse_args()
FR, TMP = os.path.join(a.out, "frames"), os.path.join(a.out, "_tmp")
os.makedirs(FR, exist_ok=True)
REC = [-45, -30, -15, 0]
HIST = [-1800 + 225 * i for i in range(8)] if a.hist else []      # -60 s ... -7.5 s
MARK = ".done12" if a.hist else ".done"
need = {}
for s in ("train", "validation"):
    b = torch.load(os.path.join(a.bank, f"{s}.pt"))
    rows = []
    for i, (seq, st, y) in enumerate(zip(b["seq"], b["start"].tolist(), b["y"].tolist())):
        cut = st - 30
        rows.append({"id": f"{s[:2]}{i}", "seq": seq, "start": st, "y": y, "recent": [max(0, cut + o) for o in REC],
                     "hist": [cut + o for o in HIST if cut + o >= 0]})
        need.setdefault(seq, set()).update(rows[-1]["recent"] + rows[-1]["hist"])
    json.dump(rows, open(os.path.join(a.out, f"{s}.json"), "w"))
    print(f"{s}: {len(rows)} clips", flush=True)
    del b
recs = sorted(need)[: a.limit_rec or None]
print(f"{sum(len(need[r]) for r in recs)} frames in {len(recs)} recordings, view {a.view}", flush=True)


def work(rec):
    d = os.path.join(FR, rec)
    if os.path.exists(os.path.join(d, MARK)):
        return rec, 0, ""
    os.makedirs(d, exist_ok=True)
    err = ""
    for attempt in range(3):
        try:
            p = hf_hub_download("cvml-nus/assembly101", f"recordings/{rec}/{a.view}.mp4", repo_type="dataset", local_dir=os.path.join(TMP, rec))
            break
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:150]}"; time.sleep(5)
    else:
        return rec, -1, err
    vr = decord.VideoReader(p, num_threads=4)
    fps, n = vr.get_avg_fps(), len(vr)                           # labels count 30-fps frames
    fr30 = [f for f in sorted(need[rec]) if not os.path.exists(os.path.join(d, f"{f:06d}.jpg"))]
    idx = [min(n - 1, round(f * fps / 30)) for f in fr30]
    size = None
    for c in range(0, len(idx), 32):
        for f, im in zip(fr30[c:c + 32], vr.get_batch(idx[c:c + 32]).asnumpy()):
            im = Image.fromarray(im); size = im.size
            im.save(os.path.join(d, f"{f:06d}.jpg"), quality=92)
    del vr
    shutil.rmtree(os.path.join(TMP, rec), ignore_errors=True)
    open(os.path.join(d, MARK), "w").close()
    return rec, len(fr30), (f"{size[0]} x {size[1]}, " if size else "") + f"{fps:.0f} fps, {n} video frames"


t0, done, bad = time.time(), 0, []
with ThreadPoolExecutor(a.workers) as ex:
    for rec, k, info in ex.map(work, recs):
        done += 1
        if k < 0:
            bad.append(rec)
        el = time.time() - t0
        print(f"[{done}/{len(recs)}] {rec[-30:]}: {k} frames {info} | {el / 60:.1f} min, ~{el / done * (len(recs) - done) / 60:.0f} min left", flush=True)
print(f"FAILED recordings ({len(bad)}, run again):" if bad else "all recordings done", *bad[:5], flush=True)

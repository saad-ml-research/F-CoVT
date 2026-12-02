"""EPIC-KITCHENS-100 anticipation bank from the RULSTM pre-extracted RGB features (TSN, 1024-D per frame at 30 fps;
lmdb key '<video>_frame_<frame:010d>.jpg'), in the same layout as the Assembly101 TSM bank (runs/tsm/01_bank.py), so
runs/qwen3/04_probe.py reads it unchanged:  python runs/qwen3/04_probe.py none <this bank> --rows tsm_t10,tsm_t10_kd
Protocol (as RULSTM / the EK100 anticipation challenge): cut = 1 s before the action starts; only frames up to the cut.
Segments = RULSTM's training.csv / validation.csv: id, video, start frame, end frame, verb, noun, action (frames at 30 fps).
Per segment (max-pooled windows, fp16):
  recent : the last 2 s before the cut, 8 windows of 0.25 s
  hist   : the last 60 s before the cut, 30 windows of 2 s (+ mask; before the video start = 0)
  fut    : the next --fut_s seconds after the cut, windows of 0.25 s (teacher, training only)
y = [action (3,806), verb (97), noun (300)].
usage: python 01_bank.py /workspace/data/ek100/rulstm_data/rgb /workspace/data/ek100/rulstm/RULSTM/data/ek100
                         /workspace/outputs/ek100_bank [--limit 3]
"""
import argparse, collections, csv, os, time
import numpy as np
import lmdb
import torch

ap = argparse.ArgumentParser()
ap.add_argument("lmdb"); ap.add_argument("csvs"); ap.add_argument("out")
ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N videos")
ap.add_argument("--fut_s", type=int, default=2)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
FPS = 30
REC = np.linspace(-60, 0, 9).round().astype(int)
HIST = np.linspace(-1800, 0, 31).round().astype(int)
FUT = np.linspace(1, 30 * a.fut_s, 4 * a.fut_s + 1).round().astype(int)


def rows_of(name):
    with open(os.path.join(a.csvs, name)) as f:                       # id, video, start, end, verb, noun, action
        return [(r[1], int(r[2]), int(r[3]), int(r[6]), int(r[4]), int(r[5]), r[0]) for r in csv.reader(f)]


segs = {"train": rows_of("training.csv"), "validation": rows_of("validation.csv")}
by_vid = collections.defaultdict(list)
for s, rows in segs.items():
    for i, r in enumerate(rows):
        by_vid[r[0]].append((s, i))
print({s: len(r) for s, r in segs.items()}, f"segments in {len(by_vid)} videos", flush=True)

env = lmdb.open(a.lmdb, readonly=True, lock=False, readahead=True)
with env.begin() as txn:
    D = len(next(iter(txn.cursor()))[1]) // 4
store = {s: {"recent": np.zeros((len(r), 8, D), np.float16), "hist": np.zeros((len(r), 30, D), np.float16),
             "hist_mask": np.zeros((len(r), 30), bool), "fut": np.zeros((len(r), 4 * a.fut_s, D), np.float16),
             "found": np.zeros(len(r), bool)} for s, r in segs.items()}


def pool(F, edges):
    n = len(F)
    out = np.zeros((len(edges) - 1, F.shape[1]), np.float32); ok = np.zeros(len(edges) - 1, bool)
    for j in range(len(edges) - 1):
        lo, hi = max(0, edges[j]), min(n - 1, edges[j + 1])
        if hi >= lo:
            out[j] = F[lo:hi + 1].max(0); ok[j] = True
    return out, ok


def process(vid, idx, vals):
    F = np.zeros((max(idx) + 1, D), np.float32)
    F[np.array(idx)] = np.stack(vals)
    for s, i in by_vid[vid]:
        cut = segs[s][i][1] - 1 - FPS                                 # 0-based feature index 1 s before the start frame
        st = store[s]
        st["recent"][i] = pool(F, cut + REC)[0]
        h, ok = pool(F, cut + HIST); st["hist"][i] = h; st["hist_mask"][i] = ok
        st["fut"][i] = pool(F, cut + FUT)[0]
        st["found"][i] = True


t0, done, cur, idx, vals = time.time(), 0, None, [], []
with env.begin() as txn:
    for key, val in txn.cursor():
        vid, fr = key.decode().rsplit("_frame_", 1)
        if vid != cur:
            if cur in by_vid:
                process(cur, idx, vals); done += 1
                if done % 25 == 0:
                    print(f"{done}/{len(by_vid)} videos | {(time.time() - t0) / 60:.1f} min", flush=True)
                if a.limit and done >= a.limit:
                    cur = None; break
            cur, idx, vals = vid, [], []
        if vid in by_vid:
            idx.append(int(fr.split(".")[0]) - 1); vals.append(np.frombuffer(val, np.float32))
    if cur in by_vid:
        process(cur, idx, vals); done += 1

for s, rows in segs.items():
    st = store[s]
    keep = st["found"] if a.limit else np.ones(len(rows), bool)
    y = np.array([[r[3], r[4], r[5]] for r in rows])
    torch.save({"recent": torch.from_numpy(st["recent"][keep]), "hist": torch.from_numpy(st["hist"][keep]),
                "hist_mask": torch.from_numpy(st["hist_mask"][keep]), "fut": torch.from_numpy(st["fut"][keep]),
                "y": torch.from_numpy(y[keep]), "seq": [r[0] for r, k in zip(rows, keep) if k],
                "ids": [r[6] for r, k in zip(rows, keep) if k],
                "start": torch.tensor([r[1] for r, k in zip(rows, keep) if k]),
                "end": torch.tensor([r[2] for r, k in zip(rows, keep) if k]),
                "windows": {"recent_s": 0.25, "hist_s": 2.0, "fut_s": 0.25}}, os.path.join(a.out, f"{s}.pt"))
    print(f"saved {s}: {int(keep.sum())} segments, {D}-d ({int((~st['found']).sum())} without features; "
          f"recent window all-zero in {float((np.abs(st['recent'][keep]).sum((1, 2)) == 0).mean()) * 100:.1f}%)", flush=True)
print(f"done in {(time.time() - t0) / 60:.1f} min")

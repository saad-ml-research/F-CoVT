"""Ego-Exo4D keystep anticipation bank from the released Omnivore video features, for ONE viewpoint, in the layout of
the Assembly101 TSM bank (so runs/qwen3/04_probe.py reads it: python runs/qwen3/04_probe.py none <bank> --rows tsm_t10,tsm_t10_kd).
  --view exo : each take's "best_exo" fixed camera (takes.json)      --view ego : the head-mounted Aria RGB camera
Both views keep exactly the same takes and segments (takes that have both feature files, a scenario and a best_exo),
so the two banks differ in the viewpoint only.
Features: features/omnivore_video/<take_uid>_<camera>.pt = [T, 1, 1536], one vector per --stride_s seconds, each computed
from a clip of --win_s seconds starting at i * stride_s. A vector is used as "past" only if its whole clip ends before the cut.
Segments: annotations/keystep_{train,val}.json (official split; test labels are not released). cut = start - 1 s.
  recent : the last 4 past vectors (about 2.7 s)          hist : last 60 s, 30 windows of 2 s (max over vectors centred in each)
  fut    : the first 4 vectors whose clip starts at or after the cut (teacher, training only)
y = [keystep (remapped 0..C-1), scenario (Cooking / Health / Bike Repair), task (e.g. "Remove a Wheel")].
usage: python 01_bank.py /workspace/data/egoexo /workspace/outputs/egoexo_bank_exo --view exo
"""
import argparse, glob, json, math, os
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("out")
ap.add_argument("--view", default="exo", choices=["exo", "ego"])
ap.add_argument("--stride_s", type=float, default=16 / 30)
ap.add_argument("--win_s", type=float, default=32 / 30)
ap.add_argument("--uid_file", default="", help="keep only these takes (one take uid per line, e.g. from 00_pick.py)")
ap.add_argument("--scenarios", default="", help="comma list of parent tasks to keep (default: all with a name)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
FD = os.path.join(a.root, "features", "omnivore_video")
for y_ in glob.glob(os.path.join(FD, "*.yaml")):
    print("feature config:", open(y_).read().strip().replace("\n", " | ")[:600], flush=True)
takes = {t["take_uid"]: t for t in json.load(open(os.path.join(a.root, "takes.json")))}
S, W = a.stride_s, a.win_s


def files_of(uid):
    t = takes.get(uid)
    if not t or not t.get("parent_task_name") or not t.get("best_exo"):
        return None
    exo = os.path.join(FD, f"{uid}_{t['best_exo']}_0.pt")
    ego = sorted(glob.glob(os.path.join(FD, f"{uid}_aria*_rgb.pt")))
    if a.view == "exo" and a.uid_file:                              # a fixed-camera subset: the head-camera file is not needed
        return (exo, ego[0] if ego else None) if os.path.exists(exo) else None
    return (exo, ego[0]) if os.path.exists(exo) and ego else None


ann = {s: json.load(open(os.path.join(a.root, "annotations", f"keystep_{f}.json")))["annotations"] for s, f in (("train", "train"), ("validation", "val"))}
keep_sc = set(a.scenarios.split(",")) if a.scenarios else None
keep_u = set(open(a.uid_file).read().split()) if a.uid_file else None
rows = {s: [] for s in ann}; dropped = {s: 0 for s in ann}
for s, A in ann.items():
    for uid, v in A.items():
        f = files_of(uid)
        if (keep_u is not None and uid not in keep_u) or f is None or (keep_sc and takes[uid]["parent_task_name"] not in keep_sc):
            dropped[s] += 1; continue
        for g in sorted(v["segments"], key=lambda g: (g["start_time"], g["end_time"])):
            rows[s].append((uid, float(g["start_time"]), float(g["end_time"]), int(g["step_unique_id"]), f[0 if a.view == "exo" else 1]))
steps = sorted({r[3] for s in rows for r in rows[s]})
scen = sorted({takes[r[0]]["parent_task_name"] for s in rows for r in rows[s]})
task = sorted({takes[r[0]]["task_name"] for s in rows for r in rows[s]})
print(f"view {a.view}: " + ", ".join(f"{s} {len(rows[s])} segments in {len({r[0] for r in rows[s]})} takes ({dropped[s]} takes dropped)" for s in rows)
      + f" | {len(steps)} keysteps, scenarios {scen}, {len(task)} tasks", flush=True)
unseen = len({r[3] for r in rows["validation"]} - {r[3] for r in rows["train"]})
print(f"keysteps in validation that never occur in train: {unseen}", flush=True)

cache = {}
for s, rr in rows.items():
    n = len(rr); D = 1536
    rec = np.zeros((n, 4, D), np.float16); hist = np.zeros((n, 30, D), np.float16); hm = np.zeros((n, 30), bool)
    fut = np.zeros((n, 4, D), np.float16); norec = 0; lens = []
    for i, (uid, st, en, _, path) in enumerate(rr):
        if path not in cache:
            if len(cache) > 8:
                cache.clear()
            cache[path] = torch.load(path).float().reshape(-1, D).numpy()
        F = cache[path]; T = len(F)
        cut = st - 1.0
        imax = min(T - 1, math.floor((cut - W) / S + 1e-6))               # last vector whose clip ends before the cut
        if imax >= 0:
            lo = max(0, imax - 3); rec[i, 4 - (imax - lo + 1):] = F[lo:imax + 1]
            c = np.arange(imax + 1) * S + W / 2                           # clip centres of the past vectors
            for k in range(30):
                m = (c >= cut - 60 + 2 * k) & (c < cut - 60 + 2 * (k + 1))
                if m.any():
                    hist[i, k] = F[: imax + 1][m].max(0); hm[i, k] = True
        else:
            norec += 1
        imin = max(0, math.ceil(cut / S - 1e-6))                          # first vector whose clip starts at / after the cut
        f = F[imin:imin + 4]; fut[i, :len(f)] = f
        lens.append(en - st)
    y = np.array([[steps.index(r[3]), scen.index(takes[r[0]]["parent_task_name"]), task.index(takes[r[0]]["task_name"])] for r in rr])
    torch.save({"recent": torch.from_numpy(rec), "hist": torch.from_numpy(hist), "hist_mask": torch.from_numpy(hm), "fut": torch.from_numpy(fut),
                "y": torch.from_numpy(y), "seq": [r[0] for r in rr], "start_s": torch.tensor([r[1] for r in rr]), "end_s": torch.tensor([r[2] for r in rr]),
                "scenario": [takes[r[0]]["parent_task_name"] for r in rr], "camera": [os.path.basename(r[4]) for r in rr],
                "step_ids": steps, "scenarios": scen, "tasks": task, "view": a.view,
                "windows": {"recent_s": S, "hist_s": 2.0, "fut_s": S}}, os.path.join(a.out, f"{s}.pt"))
    print(f"saved {s}: {n} segments | no past video at all (step starts in the first ~2 s) {norec / n:.1%} | median step length {np.median(lens):.1f} s | "
          f"per scenario {dict(zip(*np.unique([takes[r[0]]['parent_task_name'] for r in rr], return_counts=True)))}", flush=True)

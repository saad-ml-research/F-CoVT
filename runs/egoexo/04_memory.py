"""Ego-Exo4D: a frame memory for every clip of a bank, from the frame bank of 03_frame_bank.py. Same idea and output
format as runs/qwen3/25_frame_memory.py (so 04_probe.py --mem reads it): N frames spread evenly over the last --span
seconds before the cut (0 = the whole take so far), one SigLIP 2 token per frame, only frames at or before the cut
(1 s before the step starts); nearest frame per target time, duplicates dropped, right-aligned, empty slot = -1.
usage: python 04_memory.py /workspace/outputs/egoexo_sub_exo /workspace/outputs/egoexo_framebank /workspace/outputs/egoexo_mem_w64.pt --n 64 --span 0
"""
import argparse, os
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("bank"); ap.add_argument("frames"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=64); ap.add_argument("--span", type=float, default=0)
a = ap.parse_args()
tabs, off, times, o = [], {}, {}, 0
for fn in sorted(os.listdir(a.frames)):
    if fn.endswith(".pt"):
        b = torch.load(os.path.join(a.frames, fn))
        off[fn[:-3]] = o; times[fn[:-3]] = b["t"].numpy().astype(np.float64); tabs.append(b["cls"]); o += len(b["t"])
res = {"table": torch.cat(tabs)}
for s in ("train", "validation"):
    B = torch.load(os.path.join(a.bank, f"{s}.pt"))
    n = len(B["y"]); idx = torch.full((n, a.n), -1, dtype=torch.long); ago = torch.zeros(n, a.n); nov = 0
    for i, (uid, st) in enumerate(zip(B["seq"], B["start_s"].tolist())):
        if uid not in times:
            nov += 1; continue
        cut = st - 1.0; f = times[uid]; lo = 0.0 if not a.span else max(0.0, cut - a.span)
        c0, c1 = np.searchsorted(f, lo - 1e-6, "left"), np.searchsorted(f, cut + 1e-6, "right")
        if c1 <= c0:
            continue
        cand = f[c0:c1]; t = np.linspace(lo, max(cut, 0.0), a.n)
        p = np.clip(np.searchsorted(cand, t), 1, len(cand) - 1) if len(cand) > 1 else np.zeros(a.n, int)
        p = np.where(np.abs(cand[np.maximum(p - 1, 0)] - t) <= np.abs(cand[p] - t), np.maximum(p - 1, 0), p)
        u = np.unique(p)
        assert cand[u].max() <= cut + 1e-6
        idx[i, a.n - len(u):] = torch.from_numpy(off[uid] + c0 + u); ago[i, a.n - len(u):] = torch.from_numpy(cut - cand[u]).float()
    filled = (idx >= 0).sum(1).float(); old = ago.max(1).values
    print(f"{s}: {n} clips | frames per clip mean {filled.mean():.1f}, min {int(filled.min())} | oldest frame median {old.median():.0f} s, "
          f"max {old.max():.0f} s before the cut" + (f" | clips whose take has no frames: {nov}" if nov else ""), flush=True)
    res[s] = {"idx": idx, "ago": ago, "y": B["y"]}
torch.save(res, a.out)
print(f"saved {a.out} | {a.n} slots, span {'whole take so far' if not a.span else str(a.span) + ' s'}")

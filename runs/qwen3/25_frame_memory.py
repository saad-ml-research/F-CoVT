"""A long frame memory for every clip, from the frame bank of 24_frame_bank.py: N frames spread over the clip's past
(--span seconds before the cut; 0 = the whole recording so far), one SigLIP 2 pooled token per frame.
Only frames at or before the clip's cut (1 s before the action starts) are used, so nothing of the future enters.
For each of N evenly spaced target times the nearest frame on disk is taken (duplicates dropped); slots are
right-aligned, oldest first; an empty slot has index -1.
Saves {"table": [T, D] fp16 (every frame of the bank), split: {"idx": [n, N] rows of table, "ago": [n, N] seconds
before the cut, "y": [n, 3]}} with clips in the order of a101_vlm/<split>.json (= the TSM bank's order).
usage: python 25_frame_memory.py /workspace/data/a101_vlm /workspace/outputs/siglip2_framebank /workspace/outputs/mem_w64.pt --n 64 --span 0
"""
import argparse, json, os
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("vlm"); ap.add_argument("bank"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--span", type=float, default=0, help="seconds of past covered; 0 = from the start of the recording")
a = ap.parse_args()
tabs, off, frames, o = [], {}, {}, 0
for fn in sorted(os.listdir(a.bank)):
    if fn.endswith(".pt"):
        b = torch.load(os.path.join(a.bank, fn))
        rec = fn[:-3]; off[rec] = o; frames[rec] = b["f"].numpy(); tabs.append(b["cls"]); o += len(b["f"])
res = {"table": torch.cat(tabs)}
print(f"frame bank: {len(off)} recordings, {o} frames", flush=True)
for s in ("train", "validation"):
    data = json.load(open(os.path.join(a.vlm, f"{s}.json")))
    idx = torch.full((len(data), a.n), -1, dtype=torch.long); ago = torch.zeros(len(data), a.n)
    for i, q in enumerate(data):
        cut = q["start"] - 30
        f = frames[q["seq"]]; lo = 0 if not a.span else max(0, cut - a.span * 30)
        c0, c1 = np.searchsorted(f, lo, "left"), np.searchsorted(f, cut, "right")     # candidates f[c0:c1]: lo <= frame <= cut
        if c1 <= c0:
            continue
        cand = f[c0:c1]
        t = np.linspace(lo, max(cut, 0), a.n)
        p = np.clip(np.searchsorted(cand, t), 1, len(cand) - 1) if len(cand) > 1 else np.zeros(a.n, int)
        p = np.where(np.abs(cand[np.maximum(p - 1, 0)] - t) <= np.abs(cand[p] - t), np.maximum(p - 1, 0), p)
        u = np.unique(p)
        assert cand[u].max() <= cut
        idx[i, a.n - len(u):] = torch.from_numpy(off[q["seq"]] + c0 + u)
        ago[i, a.n - len(u):] = torch.from_numpy((cut - cand[u]) / 30.0).float()
    filled = (idx >= 0).sum(1).float(); old = ago.max(1).values
    print(f"{s}: {len(data)} clips | frames per clip mean {filled.mean():.1f}, min {int(filled.min())} | oldest frame "
          f"mean {old.mean():.0f} s, median {old.median():.0f} s, max {old.max():.0f} s before the cut", flush=True)
    res[s] = {"idx": idx, "ago": ago, "y": torch.tensor([q["y"] for q in data])}
torch.save(res, a.out)
print(f"saved {a.out} | {a.n} slots, span {'whole recording so far' if not a.span else str(a.span) + ' s'}")

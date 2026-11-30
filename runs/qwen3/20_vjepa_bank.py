"""V-JEPA 2 video features for anticipation, camera C10119, in the same layout as the TSM bank (so 04_probe.py can read
either). The videos are streamed: each recording's C10119_rgb.mp4 (~700 MB) is downloaded from the HF dataset, decoded,
encoded and deleted, so the disk never holds more than a few videos.
Per segment (cut = 1 s before the action starts = the VLM bank's last recent frame), 2-second clips of 16 frames (8 fps,
resized to 256 x 256, no crop):
  5 past clips covering the last 10 s  -> "hist": mean of each clip's tokens (oldest first, right-aligned in 30 slots)
  the last past clip (last 2 s)        -> "recent": 8 time slices of 0.25 s (mean over space)
  1 future clip (next 2 s, teacher)    -> "fut": 8 time slices of 0.25 s
Frozen encoder only (no predictor). Saves <out>/{train,validation}.pt = {"hist" [n, 30, D], "hist_mask", "recent"
[n, 8, D], "fut" [n, 8, D], "y", "ids"} fp16; per-recording parts in <out>/parts (resumable).
usage: python 20_vjepa_bank.py /workspace/data/a101_vlm /workspace/outputs/vjepa_bank [--limit_rec 2]
"""
import argparse, json, os, time
os.environ.setdefault("HF_HOME", "/workspace/hf")
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("vlm"); ap.add_argument("out")
ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
ap.add_argument("--view", default="C10119_rgb")
ap.add_argument("--res", type=int, default=256)
ap.add_argument("--bs", type=int, default=24, help="clips per GPU batch")
ap.add_argument("--workers", type=int, default=3, help="recordings downloaded + decoded ahead")
ap.add_argument("--limit_rec", type=int, default=0, help="smoke test: only the first N recordings")
a = ap.parse_args()
PARTS = os.path.join(a.out, "parts"); TMP = os.path.join(a.out, "_tmp")
os.makedirs(PARTS, exist_ok=True)
STEP, NF, NPAST = 3.75, 16, 5                 # 8 fps grid in 30-fps label frames (scaled to the file's frame rate in fetch); 16 frames = 2 s; 5 past clips = 10 s

data = {s: json.load(open(os.path.join(a.vlm, f"{s}.json"))) for s in ("train", "validation")}
by_rec = {}
for s, rows in data.items():
    for i, q in enumerate(rows):
        by_rec.setdefault(q["seq"], []).append((s, i, int(q["recent"][3])))        # cut frame (30 fps)
recs = sorted(by_rec)[: a.limit_rec or None]
print(f"{sum(len(by_rec[r]) for r in recs)} segments in {len(recs)} recordings", flush=True)


seen_fps = []


def fetch(rec):
    """download + decode the 8-fps grid frames this recording needs -> (rec, frames uint8 [G, res, res, 3], first grid index)."""
    import decord
    dst = os.path.join(PARTS, f"{rec}.pt")
    if os.path.exists(dst):
        return rec, None, 0
    p = hf_hub_download("cvml-nus/assembly101", f"recordings/{rec}/{a.view}.mp4", repo_type="dataset", local_dir=TMP)
    vr = decord.VideoReader(p, width=a.res, height=a.res, num_threads=4)
    j = [int(round(c / STEP)) for _, _, c in by_rec[rec]]
    g0, g1 = max(0, min(j) - NF * NPAST), max(j) + NF                              # grid range [g0, g1)
    sc = vr.get_avg_fps() / 30                                                     # labels count 30-fps frames; the files are 60 fps
    if not seen_fps:
        seen_fps.append(sc); print(f"video frame rate {vr.get_avg_fps():.2f} fps -> label frame x {sc:.2f}", flush=True)
    idx = [min(len(vr) - 1, int(round(g * STEP * sc))) for g in range(g0, g1)]
    fr = np.concatenate([vr.get_batch(idx[k:k + 512]).asnumpy() for k in range(0, len(idx), 512)])
    del vr
    os.remove(p)
    return rec, fr, g0


from transformers import AutoModel
model = AutoModel.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 1, 3, 1, 1)
first = [True]


@torch.no_grad()
def encode(clips):
    """uint8 [B, 16, res, res, 3] -> time-slice features [B, 8, D] (mean over space)."""
    x = torch.from_numpy(clips).cuda().permute(0, 1, 4, 2, 3).float() / 255
    x = ((x - MEAN) / STD).to(torch.bfloat16)
    h = model.get_vision_features(pixel_values_videos=x).float()                   # [B, 8 * (res/16)^2, D]
    if first[0]:
        print("encoder output:", tuple(h.shape), flush=True); first[0] = False
    B, N, D = h.shape
    return h.view(B, NF // 2, N // (NF // 2), D).mean(2)


t0, done = time.time(), 0
with ThreadPoolExecutor(a.workers) as ex:
    for rec, fr, g0 in ex.map(fetch, recs):
        done += 1
        if fr is None:
            continue
        segs = by_rec[rec]
        clips, where = [], []                                    # where: (segment n, clip k) with k = 0..4 past (0 = newest), 5 = future
        for n, (_, _, c) in enumerate(segs):
            j = int(round(c / STEP))
            for k in range(NPAST + 1):
                lo = j if k == NPAST else j - NF * (k + 1)
                if lo < 0:
                    continue                                     # before the video starts -> masked
                sl = np.clip(np.arange(lo, lo + NF) - g0, 0, len(fr) - 1)
                clips.append(sl); where.append((n, k))
        feats = torch.cat([encode(fr[np.stack(clips[b:b + a.bs])]) for b in range(0, len(clips), a.bs)]).cpu()   # [C, 8, D]
        D = feats.shape[-1]
        hist = torch.zeros(len(segs), 30, D); hm = torch.zeros(len(segs), 30, dtype=torch.bool)
        rec_, fut = torch.zeros(len(segs), 8, D), torch.zeros(len(segs), 8, D)
        for (n, k), f in zip(where, feats):
            if k == NPAST:
                fut[n] = f
            else:
                hist[n, 29 - k] = f.mean(0); hm[n, 29 - k] = True
                if k == 0:
                    rec_[n] = f
        torch.save({"split": [s for s, _, _ in segs], "idx": [i for _, i, _ in segs], "hist": hist.half(), "hist_mask": hm,
                    "recent": rec_.half(), "fut": fut.half()}, os.path.join(PARTS, f"{rec}.pt"))
        el = time.time() - t0
        print(f"{done}/{len(recs)} {rec[-30:]}: {len(segs)} segments, {len(clips)} clips, {len(fr)} frames | "
              f"{el / 60:.1f} min, ~{el / done * (len(recs) - done) / 60:.0f} min left", flush=True)

if a.limit_rec:
    print("smoke test done (parts saved; run again without --limit_rec for everything)"); raise SystemExit
for s, rows in data.items():
    n = len(rows); out = None
    for rec in recs:
        p = torch.load(os.path.join(PARTS, f"{rec}.pt"))
        if out is None:
            D = p["recent"].shape[-1]
            out = {"hist": torch.zeros(n, 30, D, dtype=torch.float16), "hist_mask": torch.zeros(n, 30, dtype=torch.bool),
                   "recent": torch.zeros(n, 8, D, dtype=torch.float16), "fut": torch.zeros(n, 8, D, dtype=torch.float16)}
        sel = [m for m, sp in enumerate(p["split"]) if sp == s]
        ii = torch.tensor([p["idx"][m] for m in sel], dtype=torch.long)
        for k in out:
            out[k][ii] = p[k][sel]
    out["y"] = torch.tensor([q["y"] for q in rows]); out["ids"] = [q["id"] for q in rows]
    torch.save(out, os.path.join(a.out, f"{s}.pt"))
    print(f"saved {s}.pt: {n} segments, {D}-d | segments with a recent clip {out['hist_mask'][:, 29].float().mean():.3f}", flush=True)

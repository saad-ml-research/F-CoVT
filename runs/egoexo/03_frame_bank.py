"""Ego-Exo4D: SigLIP 2 pooled features of the fixed camera's video, --fps frames per second, for every take of a bank
(runs/egoexo/01_bank.py --view exo). One file per take: {"t": [n] seconds from the start of the take, "cls": [n, D] fp16}.
Video: <root>/<take root_dir>/frame_aligned_videos/downscaled/448/<camera>.mp4 (searched for if it is elsewhere).
Frozen SigLIP 2 So400m NaFlex, 576 patches, as for Assembly101. Resumable.
usage: python 03_frame_bank.py /workspace/data/egoexo /workspace/outputs/egoexo_sub_exo /workspace/outputs/egoexo_framebank [--limit 2]
"""
import argparse, glob, json, os, time
os.environ.setdefault("HF_HOME", "/workspace/hf")
os.environ.setdefault("OMP_NUM_THREADS", "8")
from concurrent.futures import ThreadPoolExecutor
import decord
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Siglip2VisionModel

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("bank"); ap.add_argument("out")
ap.add_argument("--model", default="google/siglip2-so400m-patch16-naflex")
ap.add_argument("--fps", type=float, default=2.0)
ap.add_argument("--patches", type=int, default=576)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
takes = {t["take_uid"]: t for t in json.load(open(os.path.join(a.root, "takes.json")))}
cam = {}
for s in ("train", "validation"):
    b = torch.load(os.path.join(a.bank, f"{s}.pt"))
    for uid, c in zip(b["seq"], b["camera"]):
        cam[uid] = c[len(uid) + 1:].rsplit("_", 1)[0]               # "<uid>_<camera>_0.pt" -> camera
    del b
uids = sorted(cam)[: a.limit or None]
proc = AutoImageProcessor.from_pretrained(a.model)
model = Siglip2VisionModel.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
pool = ThreadPoolExecutor(8)


def video_of(uid):
    t = takes[uid]
    p = os.path.join(a.root, t["root_dir"], "frame_aligned_videos", "downscaled", "448", cam[uid] + ".mp4")
    if os.path.exists(p):
        return p
    g = glob.glob(os.path.join(a.root, "**", t["take_name"], "**", cam[uid] + "*.mp4"), recursive=True)
    return g[0] if g else None


def prep(arrs):
    return proc(images=[Image.fromarray(x) for x in arrs], max_num_patches=a.patches, return_tensors="pt")


@torch.no_grad()
def encode(frames):
    out = []
    for inp in pool.map(prep, [frames[i:i + 32] for i in range(0, len(frames), 32)]):
        o = model(pixel_values=inp["pixel_values"].cuda().to(torch.bfloat16), pixel_attention_mask=inp["pixel_attention_mask"].cuda(),
                  spatial_shapes=inp["spatial_shapes"].cuda())
        out.append(o.pooler_output.float().half().cpu())
    return torch.cat(out)


t0, miss = time.time(), []
for i, uid in enumerate(uids):
    dst = os.path.join(a.out, uid + ".pt")
    if os.path.exists(dst):
        continue
    p = video_of(uid)
    if p is None:
        miss.append(uid); continue
    vr = decord.VideoReader(p, num_threads=4)
    fps, n = vr.get_avg_fps(), len(vr)
    ts = np.arange(0, n / fps, 1 / a.fps)
    idx = np.minimum(n - 1, np.round(ts * fps).astype(int))
    cls = []
    for c in range(0, len(idx), 256):
        fr = vr.get_batch(idx[c:c + 256].tolist()).asnumpy()
        cls.append(encode(list(fr)))
    torch.save({"t": torch.from_numpy(ts).float(), "cls": torch.cat(cls)}, dst + ".tmp"); os.replace(dst + ".tmp", dst)
    el = time.time() - t0
    print(f"[{i + 1}/{len(uids)}] {takes[uid]['take_name'][:28]} {cam[uid]}: {len(idx)} frames of {fr.shape[2]} x {fr.shape[1]}, {n / fps / 60:.1f} min | "
          f"{el / 60:.1f} min, ~{el / (i + 1) * (len(uids) - i - 1) / 60:.0f} min left", flush=True)
    del vr
print(f"done: {len(uids) - len(miss)} takes in {a.out}" + (f" | VIDEO NOT FOUND for {len(miss)} takes, e.g. {miss[:3]}" if miss else ""))

"""SigLIP 2 frame tokens (no language model): the frozen SigLIP 2 vision encoder (NaFlex variant: keeps the 16:9 frame,
no square crop) on the 4 recent frames of every segment (a101_vlm json: -1.5, -1.0, -0.5, 0 s before the cut).
--patches sets how many 16-px patches a frame is cut into, i.e. the resolution the encoder works at
(576 -> about 512 x 288, 1024 -> about 688 x 384); the frame is resized to fit. The patch map is average-pooled to a
G x G grid (row-major), and the encoder's pooled vector is kept as well.
--motion F (e.g. 0.4): instead of the whole frame, the encoder gets a crop of F x width by F x height placed where the
pixels changed most across the clip's 4 frames (sum of absolute differences between consecutive frames, top 10 % of the
change; --motion_at peak = the densest hand-sized spot, mass = the centre of mass, which the body pulls away from the hands). One box per clip, the same for its 4 frames; no learning. With --limit, <out>/crop_check.jpg
shows a few last frames with the box (top) and the crop (bottom).
Saves <out>/vit.pt in the format of 16_dino_grid.py, so 04_probe.py reads it with --dino (rows dino_t10_kd, ...):
  {split: {"rec": [n, 4, G*G, D] fp16, "rec_cls": [n, 4, D] fp16, "y": [n, 3], "ids"}}, segment order as the TSM bank.
usage: python 22_siglip_grid.py /workspace/data/a101_vlm /workspace/outputs/siglip2 [--frames_dir frames] [--patches 576]
       [--model google/siglip2-so400m-patch16-naflex] [--limit 64]
"""
import argparse, json, os, time
os.environ.setdefault("HF_HOME", "/workspace/hf")
os.environ.setdefault("OMP_NUM_THREADS", "8")
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, Siglip2VisionModel

ap = argparse.ArgumentParser()
ap.add_argument("vlm"); ap.add_argument("out")
ap.add_argument("--model", default="google/siglip2-so400m-patch16-naflex")
ap.add_argument("--frames_dir", default="frames", help="folder under <vlm> with the frames (frames = 448 x 252)")
ap.add_argument("--patches", type=int, default=576, help="max patches per frame (the encoder's working resolution)")
ap.add_argument("--which", default="recent", choices=["recent", "hist", "both"], help="recent = the 4 frames of the last 1.5 s; hist = the 8 older "
                "frames over the last minute (-60 ... -7.5 s before the cut; a frame before the video start = zeros); both = hist then recent")
ap.add_argument("--motion", type=float, default=0, help="0 = whole frame; F = crop of F x the frame, centred on the motion of the clip")
ap.add_argument("--motion_at", default="peak", choices=["peak", "mass"], help="where the box goes: the densest hand-sized spot of change, or the centre of mass of all change")
ap.add_argument("--grid", type=int, default=3)
ap.add_argument("--bs", type=int, default=64, help="segments per batch (4 frames each)")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
G = a.grid
proc = AutoImageProcessor.from_pretrained(a.model)
model = Siglip2VisionModel.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
D = model.config.hidden_size
pool = ThreadPoolExecutor(8)


def motion_box(ims):
    """(x0, y0, x1, y1) of the crop: a.motion x the frame, centred on where the 4 frames differ most."""
    g = [np.asarray(im.convert("L").resize((96, 54), Image.BILINEAR), np.float32) for im in ims]
    d = sum(np.abs(g[i + 1] - g[i]) for i in range(len(g) - 1))
    w = np.clip(d - np.percentile(d, 90), 0, None)
    if w.sum() < 1e-6:
        cx, cy = 0.5, 0.5                                          # nothing moved: centre of the frame
    elif a.motion_at == "mass":                                    # centre of mass of the change (pulled towards the body)
        cy = float((w.sum(1) * (np.arange(54) + 0.5)).sum() / w.sum() / 54); cx = float((w.sum(0) * (np.arange(96) + 0.5)).sum() / w.sum() / 96)
    else:                                                          # densest spot: the hand-sized window (1/6 of the frame) with most change
        m = F.avg_pool2d(torch.from_numpy(w)[None, None], (9, 15), stride=1, padding=(4, 7))[0, 0]
        i = int(m.argmax()); cy, cx = (i // 96 + 0.5) / 54, (i % 96 + 0.5) / 96
    W, H = ims[0].size
    bw, bh = int(a.motion * W) // 16 * 16, int(a.motion * H) // 16 * 16
    x0 = int(min(max(cx * W - bw / 2, 0), W - bw)); y0 = int(min(max(cy * H - bh / 2, 0), H - bh))
    return x0, y0, x0 + bw, y0 + bh


def clip_images(paths):
    """the 4 frames of one clip, whole or cut to the clip's motion box."""
    ims = [Image.open(p).convert("RGB") for p in paths]
    if a.motion:
        box = motion_box(ims); ims = [im.crop(box) for im in ims]
    return ims


def prep(clips):
    ims = [im for c in clips for im in clip_images(c)]
    return proc(images=ims, max_num_patches=a.patches, return_tensors="pt")


first = True


@torch.no_grad()
def encode(clips, chunk=8):
    """list of clips (lists of image paths) -> grid [images, G*G, D], pooled [images, D], in order."""
    global first
    parts = list(pool.map(prep, [clips[i:i + chunk] for i in range(0, len(clips), chunk)]))
    out = []
    for inp in parts:
        px = inp["pixel_values"].cuda().to(torch.bfloat16); am = inp["pixel_attention_mask"].cuda(); sh = inp["spatial_shapes"].cuda()
        o = model(pixel_values=px, pixel_attention_mask=am, spatial_shapes=sh)
        h, w = sh[0].tolist()
        assert (sh == sh[0]).all(), "frames of different sizes in one batch"
        t = o.last_hidden_state[:, :h * w].float().reshape(len(px), h, w, D).permute(0, 3, 1, 2)   # valid patches come first, row-major
        g = F.adaptive_avg_pool2d(t, G).flatten(2).transpose(1, 2)
        out.append((g.half().cpu(), o.pooler_output.float().half().cpu()))
        if first:
            print(f"frame {Image.open(clips[0][0]).size}{f', motion crop {a.motion} x the frame' if a.motion else ''} -> {h} x {w} patches of {model.config.patch_size} px ({h * w} tokens, {D}-d) "
                  f"-> pooled to {G} x {G}", flush=True); first = False
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


img = lambda q, f: os.path.join(a.vlm, a.frames_dir, q["seq"], f"{f:06d}.jpg")   # noqa: E731
res, t0 = {}, time.time()
for split in ("train", "validation"):
    data = json.load(open(os.path.join(a.vlm, f"{split}.json")))[: a.limit or None]
    n = len(data)
    NF = {"recent": 4, "hist": 8, "both": 12}[a.which]
    R = torch.zeros(n, NF, G * G, D, dtype=torch.float16); RC = torch.zeros(n, NF, D, dtype=torch.float16)
    for s in range(0, n, a.bs):
        batch = data[s:s + a.bs]
        assert all(len(q["recent"]) == 4 for q in batch)
        if a.which == "recent":
            g, c = encode([[img(q, f) for f in q["recent"]] for q in batch])
            R[s:s + len(batch)] = g.view(len(batch), 4, G * G, D); RC[s:s + len(batch)] = c.view(len(batch), 4, D)
        else:                                                      # older frames, right-aligned in 8 slots (oldest first); missing = zeros
            assert not a.motion, "--motion is for the recent frames"
            where, paths = [], []
            for i, q in enumerate(batch):
                h = q["hist"][-8:]
                fr = [None] * (8 - len(h)) + h + (q["recent"] if a.which == "both" else [])
                for j, f in enumerate(fr):
                    if f is not None:
                        where.append((s + i, j)); paths.append([img(q, f)])
            if paths:
                g, c = encode(paths, chunk=32)
                ii = torch.tensor([w[0] for w in where]); jj = torch.tensor([w[1] for w in where])
                R[ii, jj] = g; RC[ii, jj] = c
        if (s // a.bs) % 50 == 0:
            done = s + len(batch); el = time.time() - t0
            print(f"{split}: {done}/{n} segments | {el / 60:.1f} min | ~{(n - done) * el / max(done, 1) / 60:.0f} min left in {split}", flush=True)
    res[split] = {"rec": R, "rec_cls": RC, "y": torch.tensor([q["y"] for q in data]), "ids": [q["id"] for q in data]}
    t0 = time.time()
if a.motion and a.limit:                                           # a sheet to look at: last frame with the box / the crop
    pick = data[:: max(1, len(data) // 8)][:8]
    sheet = Image.new("RGB", (480 * len(pick), 544))
    for i, q in enumerate(pick):
        ims = [Image.open(img(q, f)).convert("RGB") for f in q["recent"]]
        box = motion_box(ims); full = ims[-1].resize((480, 270))
        k = 480 / ims[-1].size[0]
        ImageDraw.Draw(full).rectangle([round(v * k) for v in box], outline=(255, 0, 0), width=3)
        sheet.paste(full, (480 * i, 0)); sheet.paste(ims[-1].crop(box).resize((480, 270)), (480 * i, 274))
    sheet.save(os.path.join(a.out, "crop_check.jpg"), quality=90)
    print("saved", os.path.join(a.out, "crop_check.jpg"))
torch.save(res, os.path.join(a.out, "vit.pt"))
print(f"frames per clip: {a.which} ({NF} slots), filled {(R.abs().sum((2, 3)) > 0).float().mean():.2f} of them in validation")
print(f"saved {os.path.join(a.out, 'vit.pt')} | model {a.model}, {D}-d, {a.patches} patches per frame, grid {G} x {G}, frames from {a.frames_dir}")

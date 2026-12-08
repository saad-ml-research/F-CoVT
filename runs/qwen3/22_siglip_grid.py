"""SigLIP 2 frame tokens (no language model): the frozen SigLIP 2 vision encoder (NaFlex variant: keeps the 16:9 frame,
no square crop) on the 4 recent frames of every segment (a101_vlm json: -1.5, -1.0, -0.5, 0 s before the cut).
--patches sets how many 16-px patches a frame is cut into, i.e. the resolution the encoder works at
(576 -> about 512 x 288, 1024 -> about 688 x 384); the frame is resized to fit. The patch map is average-pooled to a
G x G grid (row-major), and the encoder's pooled vector is kept as well.
Saves <out>/vit.pt in the format of 16_dino_grid.py, so 04_probe.py reads it with --dino (rows dino_t10_kd, ...):
  {split: {"rec": [n, 4, G*G, D] fp16, "rec_cls": [n, 4, D] fp16, "y": [n, 3], "ids"}}, segment order as the TSM bank.
usage: python 22_siglip_grid.py /workspace/data/a101_vlm /workspace/outputs/siglip2 [--frames_dir frames] [--patches 576]
       [--model google/siglip2-so400m-patch16-naflex] [--limit 64]
"""
import argparse, json, os, time
os.environ.setdefault("HF_HOME", "/workspace/hf")
os.environ.setdefault("OMP_NUM_THREADS", "8")
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, Siglip2VisionModel

ap = argparse.ArgumentParser()
ap.add_argument("vlm"); ap.add_argument("out")
ap.add_argument("--model", default="google/siglip2-so400m-patch16-naflex")
ap.add_argument("--frames_dir", default="frames", help="folder under <vlm> with the frames (frames = 448 x 252)")
ap.add_argument("--patches", type=int, default=576, help="max patches per frame (the encoder's working resolution)")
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


def prep(paths):
    ims = [Image.open(p).convert("RGB") for p in paths]
    return proc(images=ims, max_num_patches=a.patches, return_tensors="pt")


first = True


@torch.no_grad()
def encode(paths):
    """list of image paths -> grid [n, G*G, D], pooled [n, D]."""
    global first
    parts = list(pool.map(prep, [paths[i:i + 32] for i in range(0, len(paths), 32)]))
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
            print(f"frame {Image.open(paths[0]).size} -> {h} x {w} patches of {model.config.patch_size} px ({h * w} tokens, {D}-d) "
                  f"-> pooled to {G} x {G}", flush=True); first = False
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


img = lambda q, f: os.path.join(a.vlm, a.frames_dir, q["seq"], f"{f:06d}.jpg")   # noqa: E731
res, t0 = {}, time.time()
for split in ("train", "validation"):
    data = json.load(open(os.path.join(a.vlm, f"{split}.json")))[: a.limit or None]
    n = len(data)
    R = torch.zeros(n, 4, G * G, D, dtype=torch.float16); RC = torch.zeros(n, 4, D, dtype=torch.float16)
    for s in range(0, n, a.bs):
        batch = data[s:s + a.bs]
        assert all(len(q["recent"]) == 4 for q in batch)
        g, c = encode([img(q, f) for q in batch for f in q["recent"]])
        R[s:s + len(batch)] = g.view(len(batch), 4, G * G, D); RC[s:s + len(batch)] = c.view(len(batch), 4, D)
        if (s // a.bs) % 50 == 0:
            done = s + len(batch); el = time.time() - t0
            print(f"{split}: {done}/{n} segments | {el / 60:.1f} min | ~{(n - done) * el / max(done, 1) / 60:.0f} min left in {split}", flush=True)
    res[split] = {"rec": R, "rec_cls": RC, "y": torch.tensor([q["y"] for q in data]), "ids": [q["id"] for q in data]}
    t0 = time.time()
torch.save(res, os.path.join(a.out, "vit.pt"))
print(f"saved {os.path.join(a.out, 'vit.pt')} | model {a.model}, {D}-d, {a.patches} patches per frame, grid {G} x {G}, frames from {a.frames_dir}")

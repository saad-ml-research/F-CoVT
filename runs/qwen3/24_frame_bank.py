"""SigLIP 2 features of EVERY frame that is on disk for the fixed camera (a101_vlm/frames: the frames all clips needed,
about 2,000 per recording, spread over the whole recording), one file per recording. With this, any clip can be given
any number of past frames, from any time before its cut, without touching the videos again.
  <out>/<recording>.pt = {"f": [n] 30-fps frame numbers (sorted), "cls": [n, D] fp16 (the encoder's pooled vector),
                          "g": [n, G*G, D] fp16 (patch map average-pooled to G x G, row-major)}
Frozen SigLIP 2 So400m NaFlex, --patches 576, as in 22_siglip_grid.py. Resumable (recordings already saved are skipped).
usage: python 24_frame_bank.py /workspace/data/a101_vlm /workspace/outputs/siglip2_framebank [--limit_rec 2]
"""
import argparse, os, time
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
ap.add_argument("--frames_dir", default="frames")
ap.add_argument("--patches", type=int, default=576)
ap.add_argument("--grid", type=int, default=3)
ap.add_argument("--limit_rec", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
G = a.grid
proc = AutoImageProcessor.from_pretrained(a.model)
model = Siglip2VisionModel.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
D = model.config.hidden_size
pool = ThreadPoolExecutor(8)
root = os.path.join(a.vlm, a.frames_dir)


def prep(paths):
    return proc(images=[Image.open(p).convert("RGB") for p in paths], max_num_patches=a.patches, return_tensors="pt")


@torch.no_grad()
def encode(paths):
    gs, cs = [], []
    for inp in pool.map(prep, [paths[i:i + 32] for i in range(0, len(paths), 32)]):
        px = inp["pixel_values"].cuda().to(torch.bfloat16); am = inp["pixel_attention_mask"].cuda(); sh = inp["spatial_shapes"].cuda()
        o = model(pixel_values=px, pixel_attention_mask=am, spatial_shapes=sh)
        h, w = sh[0].tolist()
        assert (sh == sh[0]).all()
        t = o.last_hidden_state[:, :h * w].float().reshape(len(px), h, w, D).permute(0, 3, 1, 2)
        gs.append(F.adaptive_avg_pool2d(t, G).flatten(2).transpose(1, 2).half().cpu()); cs.append(o.pooler_output.float().half().cpu())
    return torch.cat(gs), torch.cat(cs)


recs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))[: a.limit_rec or None]
t0, tot = time.time(), 0
for i, rec in enumerate(recs):
    dst = os.path.join(a.out, rec + ".pt")
    if os.path.exists(dst):
        continue
    fr = sorted(int(x[:-4]) for x in os.listdir(os.path.join(root, rec)) if x.endswith(".jpg"))
    if not fr:
        continue
    g, c = encode([os.path.join(root, rec, f"{f:06d}.jpg") for f in fr])
    torch.save({"f": torch.tensor(fr), "cls": c, "g": g}, dst + ".tmp"); os.replace(dst + ".tmp", dst)
    tot += len(fr); el = time.time() - t0
    print(f"[{i + 1}/{len(recs)}] {rec[-28:]}: {len(fr)} frames, {fr[0]}..{fr[-1]} | {el / 60:.1f} min, ~{el / (i + 1) * (len(recs) - i - 1) / 60:.0f} min left", flush=True)
print(f"done: {len(recs)} recordings in {a.out} | {D}-d, {a.patches} patches, grid {G} x {G}")

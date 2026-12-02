"""MECCANO anticipation bank (egocentric toy-motorbike assembly, 20 videos at 12 fps, 61 actions) in the layout of the
Assembly101 TSM bank, so runs/qwen3/04_probe.py reads it:  python runs/qwen3/04_probe.py none <bank> --rows tsm_t10,tsm_t10_kd
Video features: frozen DINOv2 on every frame (full frame resized to 224 x 392), [CLS, mean of the patch tokens] per frame
(AAG uses a frozen DINOv2 as well). Saved per video in <out>/feats (resumable).
Segments: MECCANO_{train,val,test}_actions.csv (video_id, action_id, action_name, start_frame, end_frame; frame files
are numbered at 12 fps from 00001.jpg). cut = 1 s before the action starts; only frames up to the cut.
  recent : last 2 s, 8 windows of 0.25 s     hist : last 60 s, 30 windows of 2 s (+ mask)     fut : next 2 s (teacher)
Splits: train.pt = official train (11 videos); validation.pt = --eval: "valtest" (official val + test, 9 videos; the
11 / 9 split AAG reports), "test" or "val". y = [action (61), verb, object] (verb = first word of the action name).
usage: python 01_bank.py /workspace/data/meccano /workspace/outputs/meccano_bank [--model facebook/dinov2-base] [--limit 1]
"""
import argparse, csv, glob, os, time
os.environ.setdefault("HF_HOME", "/workspace/hf")
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("out")
ap.add_argument("--model", default="facebook/dinov2-base")
ap.add_argument("--eval", default="valtest", choices=["valtest", "test", "val"])
ap.add_argument("--size", default="224,392", help="height,width fed to DINOv2 (multiples of 14)")
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N videos (and only 600 frames of each)")
ap.add_argument("--fut_s", type=int, default=2)
a = ap.parse_args()
FEATS = os.path.join(a.out, "feats"); os.makedirs(FEATS, exist_ok=True)
FPS = 12
H, W = [int(v) for v in a.size.split(",")]
REC = np.linspace(-2 * FPS, 0, 9).round().astype(int)
HIST = np.linspace(-60 * FPS, 0, 31).round().astype(int)
FUT = np.linspace(1, a.fut_s * FPS, 4 * a.fut_s + 1).round().astype(int)

rows = {}
for sp in ("train", "val", "test"):
    with open(os.path.join(a.root, "MECCANO_action_annotations", f"MECCANO_{sp}_actions.csv")) as f:
        rows[sp] = [(r["video_id"], int(r["start_frame"].split(".")[0]), int(r["end_frame"].split(".")[0]),
                     int(r["action_id"]), r["action_name"]) for r in csv.DictReader(f)]
    print(f"{sp}: {len(rows[sp])} segments in {len({r[0] for r in rows[sp]})} videos {sorted({r[0] for r in rows[sp]})}", flush=True)
names = {r[3]: r[4] for sp in rows for r in rows[sp]}
verbs = sorted({n.split("_")[0] for n in names.values()}); objs = sorted({n.split("_", 1)[-1] for n in names.values()})
print(f"{len(names)} actions, {len(verbs)} verbs {verbs}, {len(objs)} objects", flush=True)
vids = {p.split("/")[-1].split(".")[0]: p for p in glob.glob(os.path.join(a.root, "MECCANO_RGB_Videos", "**", "*.mp4"), recursive=True)}
need = sorted({r[0] for sp in rows for r in rows[sp]})[: a.limit or None]
assert all(v in vids for v in need), f"missing videos: {[v for v in need if v not in vids]}"

todo = [v for v in need if not os.path.exists(os.path.join(FEATS, f"{v}.pt"))]
if todo:
    import decord
    from transformers import AutoModel
    model = AutoModel.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    t0 = time.time()
    for n, v in enumerate(todo):
        vr = decord.VideoReader(vids[v], width=W, height=H, num_threads=8)
        fps, nfr = vr.get_avg_fps(), len(vr)
        last = max(r[2] for sp in rows for r in rows[sp] if r[0] == v)
        n12 = int(round(nfr / fps * FPS))                              # frames on the 12-fps label grid
        if a.limit:
            n12 = min(n12, 600)
        idx = [min(nfr - 1, int(round(k * fps / FPS))) for k in range(n12)]
        out = []
        for b in range(0, n12, a.bs):
            x = torch.from_numpy(vr.get_batch(idx[b:b + a.bs]).asnumpy()).cuda().permute(0, 3, 1, 2).float() / 255
            with torch.no_grad():
                h = model(pixel_values=((x - MEAN) / STD).to(torch.bfloat16)).last_hidden_state.float()
            out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], -1).half().cpu())
        F = torch.cat(out)
        torch.save(F, os.path.join(FEATS, f"{v}.pt"))
        print(f"[{n + 1}/{len(todo)}] video {v}: {fps:.2f} fps, {nfr} frames -> {len(F)} at 12 fps ({F.shape[1]}-d); last labelled frame {last} | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        del vr
    del model; torch.cuda.empty_cache()


def pool(F, edges):
    n = len(F)
    out = np.zeros((len(edges) - 1, F.shape[1]), np.float32); ok = np.zeros(len(edges) - 1, bool)
    for j in range(len(edges) - 1):
        lo, hi = max(0, edges[j]), min(n - 1, edges[j + 1])
        if hi >= lo:
            out[j] = F[lo:hi + 1].max(0); ok[j] = True
    return out, ok


FE = {v: torch.load(os.path.join(FEATS, f"{v}.pt")).float().numpy() for v in need}
splits = {"train": rows["train"], "validation": {"valtest": rows["val"] + rows["test"], "test": rows["test"], "val": rows["val"]}[a.eval]}
for s, rr in splits.items():
    rr = [r for r in rr if r[0] in FE]
    D = next(iter(FE.values())).shape[1]
    rec = np.zeros((len(rr), 8, D), np.float16); hist = np.zeros((len(rr), 30, D), np.float16); hm = np.zeros((len(rr), 30), bool)
    fut = np.zeros((len(rr), 4 * a.fut_s, D), np.float16)
    for i, (v, st, en, act, name) in enumerate(rr):
        cut = st - 1 - FPS                                            # frame file k = index k - 1; 1 s before the start
        rec[i] = pool(FE[v], cut + REC)[0]
        h, ok = pool(FE[v], cut + HIST); hist[i] = h; hm[i] = ok
        fut[i] = pool(FE[v], cut + FUT)[0]
    y = np.array([[r[3], verbs.index(r[4].split("_")[0]), objs.index(r[4].split("_", 1)[-1])] for r in rr])
    torch.save({"recent": torch.from_numpy(rec), "hist": torch.from_numpy(hist), "hist_mask": torch.from_numpy(hm),
                "fut": torch.from_numpy(fut), "y": torch.from_numpy(y), "seq": [r[0] for r in rr],
                "start": torch.tensor([r[1] for r in rr]), "end": torch.tensor([r[2] for r in rr]),
                "action_names": names, "verbs": verbs, "objects": objs,
                "windows": {"recent_s": 0.25, "hist_s": 2.0, "fut_s": 0.25}}, os.path.join(a.out, f"{s}.pt"))
    print(f"saved {s}: {len(rr)} segments, {D}-d | cut before the video start (no recent frames): "
          f"{float((np.abs(rec).sum((1, 2)) == 0).mean()) * 100:.1f}%", flush=True)

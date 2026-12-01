"""Sharper recent frames for the VLM: the same 4 recent frames per segment as 01_frames.py (-1.5, -1.0, -0.5, 0 s before
the cut), but cut from the ORIGINAL 1920 x 1080 video around the work area (where the hands and the toy are) instead of
shrinking the whole frame to 448 x 252. Default box = x 24-84 %, y 0-67 % of the frame, saved at 768 x 480, so the
toy is about 3x larger for the VLM. Older (history) frames are not touched.
Saves <vlm>/<name>/<recording>/<frame30:06d>.jpg (same file names as frames/). Videos are streamed and deleted.
usage: python 21_crop_frames.py /workspace/data/a101_vlm [--name frames_crop] [--limit_rec 2]
       (--limit_rec also writes <vlm>/<name>_check.jpg: old frame next to the new crop, for a look)
"""
import argparse, json, os, shutil, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("HF_HOME", "/workspace/hf")
from concurrent.futures import ThreadPoolExecutor
import decord
from PIL import Image
from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("vlm")
ap.add_argument("--name", default="frames_crop")
ap.add_argument("--box", default="0.24,0.0,0.84,0.67", help="x0,y0,x1,y1 as fractions of the frame")
ap.add_argument("--size", default="768,480")
ap.add_argument("--view", default="C10119_rgb")
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--limit_rec", type=int, default=0)
a = ap.parse_args()
X0, Y0, X1, Y1 = [float(v) for v in a.box.split(",")]
W, H = [int(v) for v in a.size.split(",")]
OUT = os.path.join(a.vlm, a.name); TMP = os.path.join(a.vlm, "_tmp_crop")
need = {}
for s in ("train", "validation"):
    for q in json.load(open(os.path.join(a.vlm, f"{s}.json"))):
        need.setdefault(q["seq"], set()).update(q["recent"])
recs = sorted(need)[: a.limit_rec or None]
print(f"{sum(len(need[r]) for r in recs)} frames in {len(recs)} recordings; box {a.box} -> {W} x {H}", flush=True)


def work(rec):
    d = os.path.join(OUT, rec)
    if os.path.exists(os.path.join(d, ".done")):
        return rec, 0
    os.makedirs(d, exist_ok=True)
    for attempt in range(3):
        try:
            p = hf_hub_download("cvml-nus/assembly101", f"recordings/{rec}/{a.view}.mp4", repo_type="dataset",
                                local_dir=os.path.join(TMP, rec))
            break
        except Exception as e:
            print(f"download {rec} failed ({e}), retry {attempt + 1}", flush=True); time.sleep(10)
    else:
        return rec, -1
    vr = decord.VideoReader(p, num_threads=4)                    # full resolution
    fps, n = vr.get_avg_fps(), len(vr)                           # files are 60 fps, labels count 30-fps frames
    fr30 = sorted(need[rec])
    idx = [min(n - 1, round(f * fps / 30)) for f in fr30]
    for c in range(0, len(idx), 16):
        arr = vr.get_batch(idx[c:c + 16]).asnumpy()
        hh, ww = arr.shape[1:3]
        box = (round(X0 * ww), round(Y0 * hh), round(X1 * ww), round(Y1 * hh))
        for f, im in zip(fr30[c:c + 16], arr):
            Image.fromarray(im).crop(box).resize((W, H), Image.BICUBIC).save(os.path.join(d, f"{f:06d}.jpg"), quality=92)
    del vr
    shutil.rmtree(os.path.join(TMP, rec), ignore_errors=True)
    open(os.path.join(d, ".done"), "w").close()
    return rec, len(fr30)


t0, done, bad = time.time(), 0, []
with ThreadPoolExecutor(a.workers) as ex:
    for rec, k in ex.map(work, recs):
        done += 1
        if k < 0:
            bad.append(rec)
        el = time.time() - t0
        print(f"[{done}/{len(recs)}] {rec[-30:]}: {k} frames | {el / 60:.1f} min, ~{el / done * (len(recs) - done) / 60:.0f} min left", flush=True)
print("FAILED recordings (run again):" if bad else "all recordings done", *bad, flush=True)

if a.limit_rec:                                                  # a sheet to look at: old full frame (top) / new crop (bottom)
    picks = []
    for rec in recs:
        fs = sorted(need[rec]); picks += [(rec, fs[len(fs) * j // 4]) for j in range(1, 4)]
    picks = picks[:6]
    sheet = Image.new("RGB", (W * len(picks) // 2, (H + 252 * W // 448) // 2 + 4))
    for i, (rec, f) in enumerate(picks):
        old = Image.open(os.path.join(a.vlm, "frames", rec, f"{f:06d}.jpg")).resize((W // 2, 252 * W // 448 // 2))
        new = Image.open(os.path.join(OUT, rec, f"{f:06d}.jpg")).resize((W // 2, H // 2))
        sheet.paste(old, (i * W // 2, 0)); sheet.paste(new, (i * W // 2, old.size[1] + 4))
    sheet.save(os.path.join(a.vlm, f"{a.name}_check.jpg"), quality=90)
    print("saved", os.path.join(a.vlm, f"{a.name}_check.jpg"))

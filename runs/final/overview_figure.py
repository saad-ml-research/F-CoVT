"""Overview figure with real frames: one row of Assembly101 and two rows of Ego-Exo4D (fixed camera).
Each row: a small timeline of the clip's past actions with the five sampled moments, the five frames the model can
draw on (60 s, 30 s, 7.5 s and 1.5 s before the current frame, and the current frame = 1 s before the next action),
and the hidden next action. Under the row: the last past actions and the true next action.
Left: a schematic of the method. Everything is drawn by this script; --demo draws it with placeholder images.
usage: python runs/final/overview_figure.py --out /workspace/outputs/fig_overview
       [--a101_id <clip id>] [--ego "Cooking Noodles,Fix a Flat Tire - Replace a Bike Tube"] [--ego_pick 0.5,0.5]
"""
import argparse, csv, json, os, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/workspace/outputs/fig_overview")
ap.add_argument("--a101", default="/workspace/data/a101_vlm"); ap.add_argument("--csvs", default="/workspace/data/a101_anticip/data/CSVs")
ap.add_argument("--egoexo", default="/workspace/data/egoexo")
ap.add_argument("--a101_id", default="", help="validation clip id; default: a clip in the middle of a recording, chosen automatically")
ap.add_argument("--a101_pick", type=float, default=0.5, help="which of the suitable Assembly101 clips (0..1)")
ap.add_argument("--ego", default="Cooking Noodles,Fix a Flat Tire - Replace a Bike Tube", help="two Ego-Exo4D task names")
ap.add_argument("--ego_pick", default="0.5,0.5", help="for each task, which of the suitable steps (0..1)")
ap.add_argument("--demo", action="store_true")
a = ap.parse_args()
OFF = [-60.0, -30.0, -7.5, -1.5, 0.0]                             # seconds relative to the current frame
HEAD = ["−60 s", "−30 s", "−7.5 s", "−1.5 s", "current frame"]
INK, MUTED, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
TC = [plt.cm.rainbow(v) for v in (0.0, 0.25, 0.5, 0.75, 1.0)]      # one colour per sampled moment, violet (oldest) to red (now)
clean = lambda s: " ".join(str(s).replace("_", " ").split())      # noqa: E731


def row_a101():
    data = json.load(open(os.path.join(a.a101, "validation.json")))
    names, segs = {}, {}
    with open(os.path.join(a.csvs, "validation_challenge.csv")) as f:
        for r in csv.DictReader(f):
            names[r["id"]] = clean(r["verb_cls"]) + " " + clean(r["noun_cls"])
            segs.setdefault(r["video"].split("/")[0], []).append((int(r["start"]), int(r.get("end") or r.get("end_frame") or 0), r["id"]))
    fr = lambda q, f: os.path.join(a.a101, "frames", q["seq"], f"{f:06d}.jpg")     # noqa: E731
    def frames_of(q):
        cut = q["start"] - 30
        return [cut - 1800, cut - 900, cut - 225, cut - 45, cut]
    ok = [q for q in data if q["start"] - 30 - 1800 >= 0 and all(os.path.exists(fr(q, f)) for f in frames_of(q))
          and len({names[i] for s, e, i in segs[q["seq"]] if s < q["start"]}) >= 3]
    q = next((x for x in data if x["id"] == a.a101_id), None) or ok[int(a.a101_pick * (len(ok) - 1))]
    past = sorted((s, e, i) for s, e, i in segs[q["seq"]] if s < q["start"] and i != q["id"])
    tl = [((s - (q["start"] - 30)) / 30.0, ((e if e > s else s + 30) - (q["start"] - 30)) / 30.0) for s, e, _ in past]
    print(f"Assembly101: clip {q['id']} in {q['seq']}, starts at {q['start'] / 30:.0f} s | next: {names[q['id']]}", flush=True)
    return {"name": "Assembly101", "imgs": [Image.open(fr(q, f)).convert("RGB") for f in frames_of(q)],
            "past": [names[i] for _, _, i in past][-3:], "next": names[q["id"]], "tl": tl}


def rows_ego():
    import decord
    takes = {t["take_uid"]: t for t in json.load(open(os.path.join(a.egoexo, "takes.json")))}
    ann = json.load(open(os.path.join(a.egoexo, "annotations", "keystep_val.json")))["annotations"]
    sub = set(open(os.path.join(a.egoexo, "subset_uids.txt")).read().split())
    nm = lambda g: clean(g.get("step_description") or g.get("step_name") or g.get("step_unique_id"))   # noqa: E731
    out = []
    for task, pick in zip(a.ego.split(","), [float(v) for v in a.ego_pick.split(",")]):
        cand = []
        for uid, v in ann.items():
            t = takes.get(uid)
            if uid not in sub or t is None or t["task_name"] != task:
                continue
            p = os.path.join(a.egoexo, t["root_dir"], "frame_aligned_videos", "downscaled", "448", t["best_exo"] + ".mp4")
            g = sorted(v["segments"], key=lambda g: g["start_time"])
            for k in range(3, len(g)):
                if os.path.exists(p) and g[k]["start_time"] - 1.0 + OFF[0] >= 0 and len({nm(x) for x in g[:k]}) >= 3:
                    cand.append((uid, k, p, g))
        uid, k, p, g = cand[int(pick * (len(cand) - 1))]
        now = g[k]["start_time"] - 1.0
        vr = decord.VideoReader(p); fps = vr.get_avg_fps()
        idx = [min(len(vr) - 1, int(round((now + o) * fps))) for o in OFF]
        imgs = [Image.fromarray(x) for x in vr.get_batch(idx).asnumpy()]
        print(f"Ego-Exo4D: {task} | take {takes[uid]['take_name']} ({takes[uid]['best_exo']}), step {k} at {g[k]['start_time']:.0f} s | next: {nm(g[k])}", flush=True)
        out.append({"name": "Ego-Exo4D", "imgs": imgs, "past": [nm(x) for x in g[:k]][-3:], "next": nm(g[k]),
                    "tl": [(x["start_time"] - now, x["end_time"] - now) for x in g[:k]]})
    return out


def demo_rows():
    rng = np.random.default_rng(0); rows = []
    for name, nxt in (("Assembly101", "pick up cabin"), ("Ego-Exo4D", "add noodles to the boiling water in the pot"), ("Ego-Exo4D", "insert the new tube into the tire")):
        imgs = [Image.fromarray((np.ones((252, 448, 3)) * rng.integers(60, 200, 3)).astype(np.uint8)) for _ in OFF]
        rows.append({"name": name, "imgs": imgs, "past": ["pick up screwdriver", "screw wheel", "put down screwdriver"], "next": nxt,
                     "tl": [(-70, -52), (-52, -33), (-33, -20), (-20, -9), (-9, -4), (-4, -0.3)]})
    return rows


rows = demo_rows() if a.demo else [row_a101()] + rows_ego()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.6})
W = 7.2; LW, TW, G = 1.02, 1.0, 0.045                              # inches: schematic, timeline, gap
tw = (W - LW - TW - 7 * G - 0.02) / 5.72; th = tw * 9 / 16         # five frames + a narrower hidden tile
hw = 0.72 * tw; CAP, HEADH = 0.36, 0.2
H = HEADH + len(rows) * (th + CAP) + 0.02
fig = plt.figure(figsize=(W, H))
ax_of = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])     # noqa: E731

# ---- left: the method in one glance
ax = ax_of(0, 0, LW, H); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.5, 0.86, "Past actions\n+ past frames", ha="center", va="center", fontsize=7.5, linespacing=1.15)
ax.text(0.5, 0.735, "+", ha="center", va="center", fontsize=10)
ax.text(0.5, 0.64, "Recent video", ha="center", va="center", fontsize=7.5)
ax.annotate("", (0.5, 0.515), (0.5, 0.59), arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=0.8))
for dx, ww, hh in ((0.06, 0.2, 0.16), (0.26, 0.48, 0.11), (0.74, 0.2, 0.16)):
    ax.add_patch(FancyBboxPatch((dx, 0.43 - hh / 2), ww, hh, boxstyle="round,pad=0,rounding_size=0.015", facecolor="#dbe8f8", edgecolor=BLUE, linewidth=0.8))
ax.text(0.5, 0.43, "Anticipator", ha="center", va="center", fontsize=6.6, color=INK)
ax.text(0.5, 0.3, "| |", ha="center", va="center", fontsize=9, rotation=90)
ax.text(0.5, 0.17, "Next action,\n1 s ahead", ha="center", va="center", fontsize=7.5, linespacing=1.15)

x0 = LW + TW + 2 * G
for j, h in enumerate(HEAD + ["next action"]):
    xc = x0 + j * (tw + G) + (tw if j < 5 else hw) / 2
    fig.text(xc / W, (H - HEADH / 2 - 0.01) / H, h, ha="center", va="center", fontsize=7.5)
fig.text((LW + G + TW / 2) / W, (H - HEADH / 2 - 0.01) / H, "past actions", ha="center", va="center", fontsize=7.5)

for i, r in enumerate(rows):
    yb = H - HEADH - (i + 1) * (th + CAP) + CAP
    # the clip's timeline: past actions as blocks, the five sampled moments as coloured marks, then the hidden action
    ax = ax_of(LW + G, yb, TW, th); ax.set_xlim(-66, 6); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((-66, 0), 72, 1, facecolor="#f4f4f4", edgecolor="#cccccc", linewidth=0.5))
    for s, e in r["tl"]:
        s, e = max(s, -65.5), min(e, 0.2)
        if e - s > 0.3:
            ax.add_patch(Rectangle((s + 0.25, 0.56), e - s - 0.5, 0.24, facecolor="#c9d6e8", edgecolor="none"))
    ax.add_patch(Rectangle((1.0, 0.56), 4.6, 0.24, facecolor="white", edgecolor=ORANGE, linewidth=0.7, hatch="////"))
    ax.plot([-65, 5.6], [0.36, 0.36], color=MUTED, linewidth=0.6)
    for o, c in zip(OFF, TC):
        ax.plot([o], [0.36], marker="s", markersize=3.6, color=c, markeredgecolor="white", markeredgewidth=0.4)
    ax.plot([0, 0], [0.22, 0.92], color=INK, linewidth=0.6, linestyle=(0, (2, 1.5)))
    ax.text(-64, 0.1, "−60 s", ha="left", va="center", fontsize=5.5, color=MUTED); ax.text(0, 0.1, "now", ha="center", va="center", fontsize=5.5, color=MUTED)
    for j, im in enumerate(r["imgs"]):
        ax = ax_of(x0 + j * (tw + G), yb, tw, th)
        w, h = im.size; hh = int(round(w * 9 / 16))
        if hh < h:                                                 # crop to 16:9 around the centre
            im = im.crop((0, (h - hh) // 2, w, (h - hh) // 2 + hh))
        ax.imshow(im, aspect="auto", interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.add_patch(Rectangle((0, 0), 0.035, 1, transform=ax.transAxes, facecolor=TC[j], edgecolor="none", clip_on=False))
    ax = ax_of(x0 + 5 * (tw + G), yb, hw, th); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((0.02, 0.02), 0.96, 0.96, facecolor="white", edgecolor=ORANGE, linewidth=0.9, hatch="////"))
    ax.text(0.5, 0.5, "?", ha="center", va="center", fontsize=13, fontweight="bold", bbox=dict(boxstyle="circle,pad=0.15", facecolor="white", edgecolor="none"))
    sh = lambda s, n: textwrap.shorten(s, n, placeholder="…")     # noqa: E731
    past = "  →  ".join(sh(p, 34) for p in r["past"])
    fig.text((LW + G) / W, (yb - 0.1) / H, f"{r['name']}.  Past actions: {past}", ha="left", va="center", fontsize=6.8)
    fig.text((LW + G) / W, (yb - 0.25) / H, f"Next action (hidden from the model): {sh(r['next'], 90)}", ha="left", va="center", fontsize=6.8, fontweight="bold")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
fig.savefig(a.out + ".pdf", dpi=400); fig.savefig(a.out + ".png", dpi=300)
print("saved", a.out + ".pdf", "and .png")

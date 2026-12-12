"""Method figure built around the video: a long tube of the observed video with its past actions, the 1 s gap and the hidden
next action; under it the recognizer (one past action -> a soft label) and the anticipator (history, frame and video tokens ->
the next action); the teacher sits over the future end and supervises the anticipator in training only.
Two small real Assembly101 frames are pulled out of the tube: a past action and the last observed frame.
Everything is drawn by this script; --demo draws it with placeholder images.
usage: python runs/final/method_figure.py --out /workspace/outputs/fig_method
       [--a101_id <clip id>] [--a101_pick 0.5] [--past_back 3] [--crop 0.2,0.1,0.8,0.9]
"""
import argparse, csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/workspace/outputs/fig_method")
ap.add_argument("--a101", default="/workspace/data/a101_vlm"); ap.add_argument("--csvs", default="/workspace/data/a101_anticip/data/CSVs")
ap.add_argument("--a101_id", default="", help="validation clip id; default: a suitable clip chosen automatically")
ap.add_argument("--a101_pick", type=float, default=0.5, help="which of the suitable clips (0..1)")
ap.add_argument("--past_back", type=int, default=3, help="show the n-th most recent past action in the first image")
ap.add_argument("--crop", default="", help="x0,y0,x1,y1 as fractions of the frame, to zoom both images on the hands")
ap.add_argument("--demo", action="store_true")
a = ap.parse_args()
clean = lambda s: " ".join(str(s).replace("_", " ").split())      # noqa: E731


def real_frames():
    """the last observed frame of a validation clip, and a frame from inside one of its past actions"""
    data = json.load(open(os.path.join(a.a101, "validation.json")))
    names, segs = {}, {}
    with open(os.path.join(a.csvs, "validation_challenge.csv")) as f:
        for r in csv.DictReader(f):
            names[r["id"]] = clean(r["verb_cls"]) + " " + clean(r["noun_cls"])
            segs.setdefault(r["video"].split("/")[0], []).append((int(r["start"]), int(r.get("end") or r.get("end_frame") or 0), r["id"]))
    fr = lambda q, f: os.path.join(a.a101, "frames", q["seq"], f"{f:06d}.jpg")     # noqa: E731
    disk = {}
    def on_disk(seq):
        if seq not in disk:
            d = os.path.join(a.a101, "frames", seq)
            disk[seq] = np.array(sorted(int(x[:-4]) for x in os.listdir(d) if x.endswith(".jpg"))) if os.path.isdir(d) else np.array([], int)
        return disk[seq]
    def past_frame(q):
        cut = q["start"] - 30; have = on_disk(q["seq"])
        past = sorted((s, e if e > s else s + 30, i) for s, e, i in segs[q["seq"]] if s < q["start"] and i != q["id"] and s >= cut - 1800)
        order = sorted(range(len(past)), key=lambda k: abs((len(past) - k) - a.past_back))       # the wanted one first, then its neighbours
        for k in order:
            s, e, i = past[k]
            inside = have[(have >= s) & (have <= min(e, cut - 60))]
            if len(inside) and names[i] != names[q["id"]]:
                return int(inside[len(inside) // 2]), names[i]
        return None
    ok = [q for q in data if q["start"] - 30 - 1800 >= 0 and os.path.exists(fr(q, q["start"] - 30)) and past_frame(q) is not None]
    q = next((x for x in data if x["id"] == a.a101_id), None) or ok[int(a.a101_pick * (len(ok) - 1))]
    f, label = past_frame(q)
    print(f"clip {q['id']} in {q['seq']} | past action shown: {label} ({(q['start'] - 30 - f) / 30:.1f} s before the last frame) | next: {names[q['id']]}", flush=True)
    return Image.open(fr(q, f)).convert("RGB"), Image.open(fr(q, q["start"] - 30)).convert("RGB"), label


def demo_frames():
    def im(c):
        g = np.linspace(0.75, 1.0, 448)[None, :, None] * np.array(c)[None, None, :] * np.ones((252, 1, 1))
        return Image.fromarray(g.astype(np.uint8))
    return im((120, 150, 185)), im((185, 150, 120)), "screw wheel"


def fit(im):
    if a.crop:
        x0, y0, x1, y1 = [float(v) for v in a.crop.split(",")]
        w, h = im.size; im = im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
    w, h = im.size; hh = int(round(w * 9 / 16))
    if hh < h:
        im = im.crop((0, (h - hh) // 2, w, (h - hh) // 2 + hh))
    elif hh > h:
        ww = int(round(h * 16 / 9)); im = im.crop(((w - ww) // 2, 0, (w - ww) // 2 + ww, h))
    return im


img_past, img_now, past_label = demo_frames() if a.demo else real_frames()

INK, MUTED = "#111111", "#5a5a5a"
BG_GRAY, BG_BLUE, BG_ORANGE = "#e9eef4", "#dcebfa", "#fdeee4"
T_VID, T_FRM, T_HIS, T_CTX, T_FUT, T_QRY = "#b9c6f2", "#f9c9a8", "#cfe3cf", "#d5d9df", "#dcc6ee", "#fdf1c7"
PINK, ORANGE, SLICE = "#f5bcbc", "#ee7a3a", "#c3ccd8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "mathtext.fontset": "dejavusans", "hatch.linewidth": 0.5})
fig, ax = plt.subplots(figsize=(7.2, 4.0))                        # 2 drawing units per inch


def panel(x, y, w, h, face, edge="none", ls="-", r=0.16, lw=0.9, z=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=face, edgecolor=edge, linewidth=lw, linestyle=ls, zorder=z))


def tokens(x0, y, n, color, pitch=0.155, s=0.125):
    """a row of n token squares starting at centre x0; returns the centre of the row"""
    for i in range(n):
        ax.add_patch(Rectangle((x0 + i * pitch - s / 2, y - s / 2), s, s, facecolor=color, edgecolor=INK, linewidth=0.5, zorder=3))
    return x0 + (n - 1) * pitch / 2


def tbox(xc, yc, w, text, face="white", h=0.36, fs=6.0, fire=True):
    if fire:
        flame(xc - w / 2 + 0.02, yc + h / 2 + 0.03)
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05", facecolor=face, edgecolor=INK, linewidth=0.8, zorder=3))
    ax.text(xc, yc - 0.01, text, ha="center", va="center", fontsize=fs, zorder=4)


def enc(xc, yc, text, w, h=0.32):
    """a frozen encoder: a small trapezoid sitting on an arrow, narrowing in the direction of the flow (downwards)"""
    ax.add_patch(Polygon([(xc - w / 2, yc + h / 2), (xc + w / 2, yc + h / 2), (xc + w / 2 - 0.13, yc - h / 2), (xc - w / 2 + 0.13, yc - h / 2)],
                         closed=True, facecolor=PINK, edgecolor=INK, linewidth=0.8, zorder=3))
    ax.text(xc - 0.13, yc - 0.01, text, ha="center", va="center", fontsize=5.6, zorder=4)
    snow(xc + w / 2 - 0.3, yc)


def flame(xc, yc, h=0.3):
    """trained by us: a small flame, drawn as two filled curves"""
    M, C = Path.MOVETO, Path.CURVE4
    outer = [(0.50, 0.00), (0.15, 0.00), (0.02, 0.30), (0.20, 0.58), (0.24, 0.50), (0.30, 0.46), (0.36, 0.44), (0.30, 0.70), (0.42, 0.90), (0.58, 1.00),
             (0.56, 0.80), (0.72, 0.68), (0.84, 0.50), (0.98, 0.28), (0.85, 0.00), (0.50, 0.00)]
    inner = [(0.50, 0.05), (0.30, 0.05), (0.27, 0.22), (0.38, 0.34), (0.44, 0.41), (0.50, 0.47), (0.52, 0.58), (0.60, 0.48), (0.71, 0.36), (0.69, 0.21),
             (0.67, 0.09), (0.60, 0.05), (0.50, 0.05)]
    for pts, face, z in ((outer, "#ee4f23", 6), (inner, "#ffc93c", 6.1)):
        v = [(xc + (x - 0.5) * h * 0.86, yc + (y - 0.5) * h) for x, y in pts]
        ax.add_patch(PathPatch(Path(v, [M] + [C] * (len(v) - 1)), facecolor=face, edgecolor="none", zorder=z))


def snow(xc, yc, r=0.11):
    """frozen, pretrained: a small snowflake, three crossing strokes with barbs"""
    for k in range(6):
        t = np.pi / 2 + k * np.pi / 3; c, s_ = np.cos(t), np.sin(t)
        ax.plot([xc, xc + r * c], [yc, yc + r * s_], color="#1f86d6", linewidth=0.75, solid_capstyle="round", zorder=6)
        for sg in (-1, 1):
            u = t + sg * np.pi / 3.2
            ax.plot([xc + 0.58 * r * c, xc + 0.58 * r * c + 0.36 * r * np.cos(u)], [yc + 0.58 * r * s_, yc + 0.58 * r * s_ + 0.36 * r * np.sin(u)],
                    color="#1f86d6", linewidth=0.6, solid_capstyle="round", zorder=6)


def hist(xc, yc, w, h, bars, color="#7d8794"):
    """a probability distribution over classes, as a tiny bar chart"""
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.04", facecolor="white", edgecolor=INK, linewidth=0.7, zorder=3))
    bw = (w - 0.12) / len(bars)
    for i, b in enumerate(bars):
        ax.add_patch(Rectangle((xc - w / 2 + 0.06 + i * bw + 0.015, yc - h / 2 + 0.05), bw - 0.03, (h - 0.11) * b, facecolor=color, edgecolor="none", zorder=4))


def arr(p0, p1, color=INK, ls="-", lw=0.9, z=2):
    ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="-|>", color=color, linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0, mutation_scale=6.5), zorder=z)


def path(pts, color=INK, ls="-", lw=0.9):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, solid_joinstyle="miter", zorder=2)
    arr(pts[-2], pts[-1], color=color, ls=ls, lw=lw)


# =================================================================== the video tube
FY0, FY1, DX, DY = 4.45, 5.35, 0.32, 0.24                         # front face (bottom, top) and the oblique depth
X0, XC, XF0, XF1 = 0.5, 10.2, 10.9, 12.4                          # observed video from X0 to the cut XC; the next action from XF0 to XF1
SEG = [0.5, 1.05, 1.5, 2.15, 2.7, 3.3, 4.0, 4.55, 5.2, 5.75, 6.4, 7.0, 7.55, 8.2, 8.8, 9.4, 10.2]      # past action boundaries
J = 5                                                             # the past action shown in detail
tx = lambda t: float(np.interp(t, [-60, -30, -10, -2, 0], [X0, 3.0, 6.4, 9.0, XC]))     # noqa: E731  seconds -> x (not to scale)


def box3d(x0, x1, face, top, end, z=1, **kw):
    ax.add_patch(Polygon([(x0, FY1), (x1, FY1), (x1 + DX, FY1 + DY), (x0 + DX, FY1 + DY)], closed=True, facecolor=top, zorder=z, **kw))
    ax.add_patch(Polygon([(x1, FY0), (x1, FY1), (x1 + DX, FY1 + DY), (x1 + DX, FY0 + DY)], closed=True, facecolor=end, zorder=z, **kw))
    ax.add_patch(Rectangle((x0, FY0), x1 - x0, FY1 - FY0, facecolor=face, zorder=z, **kw))


box3d(X0, XC, "#f3f5f8", "#e3e8ee", "#cdd4dd", edgecolor="none")
for i in range(len(SEG) - 1):                                     # past actions as alternating tints
    if i % 2 == 0:
        ax.add_patch(Rectangle((SEG[i], FY0), SEG[i + 1] - SEG[i], FY1 - FY0, facecolor="#e3e8ef", edgecolor="none", zorder=1))
        ax.add_patch(Polygon([(SEG[i], FY1), (SEG[i + 1], FY1), (SEG[i + 1] + DX, FY1 + DY), (SEG[i] + DX, FY1 + DY)], closed=True, facecolor="#d5dce5", edgecolor="none", zorder=1))
for x in np.arange(X0 + 0.1, XC - 0.01, 0.1):                      # the frames of the video
    ax.plot([x, x, x + DX], [FY0, FY1, FY1 + DY], color=SLICE, linewidth=0.3, zorder=1.2)
ax.add_patch(Rectangle((SEG[J], FY0), SEG[J + 1] - SEG[J], FY1 - FY0, facecolor=T_VID, edgecolor="none", zorder=1.3))
ax.add_patch(Polygon([(SEG[J], FY1), (SEG[J + 1], FY1), (SEG[J + 1] + DX, FY1 + DY), (SEG[J] + DX, FY1 + DY)], closed=True, facecolor="#a4b4ea", edgecolor="none", zorder=1.3))
for x in SEG[1:-1]:
    ax.plot([x, x, x + DX], [FY0, FY1, FY1 + DY], color="#8b96a5", linewidth=0.6, zorder=1.4)
for t in list(np.arange(-60, -7.4, 7.5)) + [-1.5, -1.0, -0.5, 0.0]:      # the 12 frames given to the image encoder
    x = min(max(tx(t), X0 + 0.05), XC - 0.04)
    ax.plot([x, x, x + DX], [FY0, FY1, FY1 + DY], color=ORANGE, linewidth=1.1, zorder=1.6, solid_capstyle="butt")
for pts in ([(X0, FY0), (XC, FY0), (XC, FY1), (X0, FY1), (X0, FY0)], [(X0, FY1), (X0 + DX, FY1 + DY), (XC + DX, FY1 + DY), (XC, FY1)],
            [(XC, FY0), (XC + DX, FY0 + DY), (XC + DX, FY1 + DY)]):
    ax.plot(*zip(*pts), color=INK, linewidth=0.9, zorder=1.8, solid_joinstyle="round")
ax.plot([SEG[J], SEG[J], SEG[J + 1], SEG[J + 1], SEG[J]], [FY0, FY1, FY1, FY0, FY0], color=INK, linewidth=0.9, zorder=1.9)
ax.text(0.22, 4.9, "···", ha="center", va="center", fontsize=8, color=MUTED)
ax.text((SEG[J] + SEG[J + 1]) / 2, 4.9, "a past\naction", ha="center", va="center", fontsize=5.0, linespacing=1.05, zorder=4)
# the hidden next action, 1 s after the cut
kw = dict(edgecolor=INK, linewidth=0.8, linestyle=(0, (3, 2)))
box3d(XF0, XF1, "white", "#efe6f7", "#e0d2ee", z=1, **kw)
ax.add_patch(Rectangle((XF0, FY0), XF1 - XF0, FY1 - FY0, facecolor="none", edgecolor="#b79ad6", linewidth=0, hatch="////", zorder=1.1))
ax.text((XF0 + XF1) / 2, 4.9, "?", ha="center", va="center", fontsize=11, zorder=4,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none"))
ax.text((XF0 + XF1) / 2, 4.26, "next action", ha="center", va="center", fontsize=5.8)
ax.annotate("", (XF0, 4.36), (XC, 4.36), arrowprops=dict(arrowstyle="<->", color=INK, linewidth=0.6, shrinkA=0, shrinkB=0, mutation_scale=4))
ax.text((XC + XF0) / 2, 4.19, "1 s", ha="center", va="center", fontsize=5.6)

# =================================================================== above the tube: legend, two real frames, the teacher
for i, (c, t) in enumerate(((T_VID, "video token"), (T_FRM, "frame token"), (T_HIS, "history token"), (T_CTX, "action vector"), (T_QRY, "query"))):
    tokens(0.38, 7.62 - i * 0.26, 1, c, s=0.15); ax.text(0.58, 7.61 - i * 0.26, t, ha="left", va="center", fontsize=5.6)
snow(0.38, 7.62 - 5 * 0.26, r=0.1); ax.text(0.58, 7.61 - 5 * 0.26, "frozen, pretrained", ha="left", va="center", fontsize=5.6)
flame(0.38, 7.63 - 6 * 0.26, h=0.24); ax.text(0.58, 7.61 - 6 * 0.26, "trained", ha="left", va="center", fontsize=5.6)
TW, TH = 2.5, 2.5 * 9 / 16
for x0, im, src, cap in ((2.4, img_past, [(SEG[J] + DX, FY1 + DY), (SEG[J + 1] + DX, FY1 + DY)], f"a past action: {past_label}"),
                         (7.6, img_now, [(XC + DX - 0.06, FY1 + DY), (XC + DX, FY1 + DY)], "last observed frame")):
    ax.imshow(np.asarray(fit(im)), extent=(x0, x0 + TW, 6.0, 6.0 + TH), aspect="auto", interpolation="lanczos", zorder=3)
    ax.add_patch(Rectangle((x0, 6.0), TW, TH, facecolor="none", edgecolor=INK, linewidth=0.8, zorder=4))
    ax.plot([src[0][0], x0], [src[0][1], 6.0], color=MUTED, linewidth=0.5, zorder=2); ax.plot([src[1][0], x0 + TW], [src[1][1], 6.0], color=MUTED, linewidth=0.5, zorder=2)
    ax.text(x0 + TW / 2, 6.0 + TH + 0.2, cap, ha="center", va="center", fontsize=6.0)
# teacher: sees the next 2 s as well, exists in training only
panel(10.65, 5.95, 3.55, 1.9, BG_ORANGE, edge=INK, ls=(0, (3, 2)))
ax.text(10.85, 7.57, "Teacher", ha="left", va="center", fontsize=8); ax.text(14.02, 7.55, "training only", ha="right", va="center", fontsize=5.8, style="italic")
cp = tokens(10.9, 6.42, 5, T_VID); cf = tokens(11.72, 6.42, 4, T_FUT)
ax.text(cp, 6.17, "past video", ha="center", va="center", fontsize=5.3); ax.text(cf + 0.05, 6.17, "next 2 s", ha="center", va="center", fontsize=5.3)
arr((cf, FY1 + DY), (cf, 6.02))
tbox(11.55, 7.02, 1.3, "Transformer"); arr((cp, 6.52), (cp, 6.84)); arr((cf, 6.52), (cf, 6.84))
arr((12.2, 7.02), (12.6, 7.02)); hist(13.0, 7.02, 0.8, 0.56, [0.2, 0.35, 1.0, 0.5, 0.15])
ax.text(13.0, 6.58, "soft target", ha="center", va="center", fontsize=5.3)
arr((13.0, 6.44), (13.0, 3.0), ls=(0, (2.5, 1.8)))
ax.text(13.12, 4.9, "distill", ha="left", va="center", fontsize=6.0)

# =================================================================== under the tube, left: the recognizer
panel(0.2, 0.15, 4.4, 3.3, BG_GRAY)
ax.text(0.4, 3.17, "Recognizer", ha="left", va="center", fontsize=8)
xj = 3.65
arr((xj, FY0), (xj, 2.84)); enc(xj, 3.95, "TSM", 1.05)
cw = tokens(xj - 3.5 * 0.17, 2.72, 8, T_VID, pitch=0.17, s=0.14)
ax.text(xj - 0.12, 3.12, "8 windows", ha="right", va="center", fontsize=5.6)
arr((xj, 2.62), (xj, 2.31)); tbox(xj, 2.12, 1.72, "Transformer, mean", fs=5.8)
tokens(0.5, 1.42, 16, T_CTX, pitch=0.13, s=0.105); tokens(2.74, 1.42, 1, T_VID, s=0.15)
path([(xj, 1.94), (xj, 1.42), (2.86, 1.42)])
ax.plot([X0, X0, SEG[J] - 0.06, SEG[J] - 0.06], [4.33, 4.25, 4.25, 4.33], color=INK, linewidth=0.6, zorder=2)
arr((2.45, 4.25), (2.45, 1.53), lw=0.7)
ax.text(0.44, 1.8, "16 preceding actions,\nencoded the same way", ha="left", va="center", fontsize=5.4, linespacing=1.1)
tbox(1.62, 0.72, 2.5, "Sequence Transformer"); arr((1.5, 1.33), (1.5, 0.91)); arr((2.74, 1.32), (2.74, 0.91))
arr((2.87, 0.72), (3.32, 0.72)); hist(3.75, 0.72, 0.82, 0.56, [0.15, 1.0, 0.3, 0.55, 0.1])
ax.text(3.75, 0.29, "soft label", ha="center", va="center", fontsize=5.6)

# =================================================================== under the tube, right: the anticipator
panel(4.9, 0.15, 9.3, 3.3, BG_BLUE, edge=INK)
ax.text(5.1, 3.17, "Anticipator", ha="left", va="center", fontsize=8)
YT, YB = 2.42, 1.62                                               # the token row and the transformer
ch = tokens(5.3, YT, 8, T_HIS); cfr = tokens(6.75, YT, 12, T_FRM); tokens(8.85, YT, 5, T_VID); tokens(9.7, YT, 8, T_VID); cv = 9.82
for xc, t in ((ch, "history · 8 actions"), (cfr, "frames · 12 × 9 tokens"), (cv, "video · 5 + 8 tokens")):
    ax.text(xc, YT + 0.31, t, ha="center", va="center", fontsize=5.4)
path([(4.16, 0.72), (4.75, 0.72), (4.75, YT), (5.3 - 0.13, YT)])                 # soft labels of the last 8 actions become history tokens
arr((cfr, FY0), (cfr, YT + 0.5)); enc(cfr, 3.95, "SigLIP 2", 1.36)
ax.text(cfr - 0.82, 3.95, "12 frames,\nlast 60 s", ha="right", va="center", fontsize=5.4, linespacing=1.1)
arr((cv, FY0), (cv, YT + 0.5)); enc(cv, 3.95, "TSM", 1.05)
ax.text(cv - 0.66, 3.95, "last 10 s", ha="right", va="center", fontsize=5.4)
tbox(8.04, YB, 5.76, "Transformer × 2", h=0.46, fs=6.6)
for xc in (ch, cfr, cv):
    arr((xc, YT - 0.11), (xc, YB + 0.24))
ax.text(5.2, 0.72, "Trained with a focal loss on the true next action\nand with the teacher's soft target.", ha="left", va="center",
        fontsize=5.4, color=MUTED, style="italic", linespacing=1.15)
# read-out: three learned queries, one each for the action, the verb and the object
panel(12.35, 0.38, 1.3, 2.62, "white", edge=INK, lw=0.8, r=0.08, z=1)
ax.text(13.0, 2.82, "next action", ha="center", va="center", fontsize=6.0)
QX = 11.72
for y, name, bars in ((2.36, "action", [0.2, 0.3, 1.0, 0.45, 0.15, 0.1]), (1.62, "verb", [0.3, 1.0, 0.2, 0.5]), (0.88, "object", [0.15, 0.4, 0.25, 1.0, 0.2])):
    tokens(QX, y, 1, T_QRY, s=0.17); arr((QX + 0.1, y), (12.56, y)); hist(13.0, y + 0.04, 0.86, 0.36, bars)
    ax.text(13.0, y - 0.25, name, ha="center", va="center", fontsize=5.4)
arr((10.92, YB), (QX - 0.1, YB))
for y in (2.36, 0.88):
    path([(11.28, YB), (11.28, y), (QX - 0.1, y)])
ax.text(QX, 2.72, "3 queries", ha="center", va="center", fontsize=5.4)
ax.text(11.45, 0.5, "cross-\nattention", ha="center", va="center", fontsize=5.2, color=MUTED, linespacing=1.05)

ax.set_xlim(0, 14.4); ax.set_ylim(0, 8.0); ax.set_aspect("auto"); ax.axis("off")
fig.subplots_adjust(left=0.003, right=0.997, top=0.997, bottom=0.003)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=300); plt.close(fig)
print("wrote", a.out + ".pdf", "and", a.out + ".png")

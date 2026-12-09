"""Option B, part 1: a past-action recognizer and the action history of every anticipation segment (camera C10119).
1. Segment features: for EVERY annotated segment (train.csv rows of this camera, validation_challenge.csv rows), the
   released TSM features between its start and end frame, max-pooled into 8 windows.
2. Recognizer: a small transformer over those 8 windows -> action / verb / object. Train predictions are
   OUT-OF-FOLD (5 folds by recording), so the history used in training is as noisy as at test time; validation
   predictions come from a recognizer trained on all of train.
   (Caveat: the released TSM backbone was itself fine-tuned on train, so out-of-fold train predictions can still be
   a bit better than validation ones.)
3. History: for each segment, the last K annotated segments of the same recording that END before the cut
   (cut = start - 30 frames), oldest first, right-aligned, -1 = none.
Saves <out>/recog.pt = {split: {"y": [n,3], "pred": [n,3], "prob": [n, 1064+17+90] softmax, "hist": [n,K]}, "acc"};
label order action, verb, object.
usage: python 06_recog.py /workspace/data/a101_feats/TSM_features/C10119_rgb /workspace/data/a101_anticip/data/CSVs
                          /workspace/outputs/recog [--K 8]
"""
import argparse, collections, csv, math, os, time
import numpy as np
import lmdb
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("lmdb"); ap.add_argument("csvs"); ap.add_argument("out")
ap.add_argument("--view", default="C10119_rgb")
ap.add_argument("--K", type=int, default=8)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--win", type=int, default=8, help="time windows per segment (8 = default; 32 for the U-Net: about one per frame for short actions)")
ap.add_argument("--arch", default="flat", choices=["flat", "unet"], help="flat: transformer over the windows; unet: multi-scale "
                "(win -> win/2 -> win/4 and back up with skip connections), read out from every level")
ap.add_argument("--d", type=int, default=512)
ap.add_argument("--layers", type=int, default=1, help="flat: number of blocks; unet: blocks per encoder level")
ap.add_argument("--ctx", type=int, default=0, help="sequence-aware recognizer: each segment also sees the --ctx segments of the same "
                "recording that ended before it (0 = each segment alone, as before)")
ap.add_argument("--reread", type=int, default=0, help="re-read the history at every anticipation point: for each segment, the last "
                "--reread actions that ended before its cut are read TOGETHER (each sees the ones before AND after it, all before "
                "the cut) and all relabelled. Saves 'hprob' = the labels of the last 8 of them as read at that point. Needs --base")
ap.add_argument("--subset_from", default="", help="a video bank made with runs/tsm/01_bank.py --drop_missing (other camera views: not every "
                "recording has features): keep exactly its clips, in its order, so the history lines up with that bank")
ap.add_argument("--after", type=int, default=0, help="with --ctx: the recognizer of one action may also see up to --after actions that came "
                "AFTER it (trained with a random number of them, 0..after, one label per window as in --ctx). At every anticipation "
                "point each of the last 8 past actions is then relabelled with the later past actions it has by then (slot k has k-1). "
                "Saves 'hprob' like --reread. Needs --base, and --after >= 7")
ap.add_argument("--reread_loss", default="all", choices=["all", "last"], help="--reread: train on every past action of the window, or "
                "only on the most recent one (diagnostic: then the task is the --ctx recognizer's, through the re-read code)")
ap.add_argument("--base", default="", help="--reread: recog.pt of a per-segment recognizer (its labels are kept in the file and compared with)")
ap.add_argument("--ctx_layers", type=int, default=2, help="blocks of the transformer over the sequence of segments")
ap.add_argument("--cache", default="", help="file for the segment features of this --win (built once, reused by later runs)")
ap.add_argument("--fold_by", default="rec", choices=["rec", "toy"], help="out-of-fold groups for the train predictions: recordings, or "
                "whole toys (no recording of a toy in the fold's training set, like the unseen toys of validation)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda"


def rows_of(split):
    out = []
    if split == "train":
        with open(os.path.join(a.csvs, "train.csv")) as f:
            for r in csv.DictReader(f):
                if r["video"].endswith(f"/{a.view}.mp4"):
                    out.append((r["video"].split("/")[0], int(r["start_frame"]), int(r["end_frame"]),
                                int(r["action_id"]), int(r["verb_id"]), int(r["noun_id"])))
    else:
        with open(os.path.join(a.csvs, "validation_challenge.csv")) as f:
            for r in csv.DictReader(f):
                out.append((r["video"].split("/")[0], int(r["start"]), int(r["end"]),
                            int(r["action"]), int(r["verb"]), int(r["noun"])))
    return out


segs = {s: rows_of(s) for s in ("train", "validation")}
if a.subset_from:
    for s in segs:
        b = torch.load(os.path.join(a.subset_from, f"{s}.pt"))
        want = set(zip(b["seq"], b["start"].tolist()))
        segs[s] = [r for r in segs[s] if (r[0], r[1]) in want]
        assert len(segs[s]) == len(b["y"]) and torch.equal(torch.tensor([r[3:6] for r in segs[s]]), b["y"].long()), \
            f"{s}: the clips kept here and the bank's clips differ ({len(segs[s])} vs {len(b['y'])})"
        del b
by_seq = collections.defaultdict(list)
for s, rows in segs.items():
    for i, r in enumerate(rows):
        by_seq[r[0]].append((s, i))
SIZES = [max(r[j] for rows in segs.values() for r in rows) + 1 for j in (3, 4, 5)]
print({s: len(r) for s, r in segs.items()}, f"segments in {len(by_seq)} recordings | classes {SIZES}", flush=True)

# ------------------------------------------------------------------ 1. segment features
W = a.win
X = {s: np.zeros((len(r), W, 2048), np.float16) for s, r in segs.items()}


def process(seq, frames):
    n = max(frames) + 1
    Fm = np.zeros((n, 2048), np.float32)
    for k, v in frames.items():
        Fm[k] = v
    for s, i in by_seq[seq]:
        _, st, en = segs[s][i][:3]
        edges = np.linspace(st, max(en, st + 1), W + 1).round().astype(int)
        for j in range(W):
            lo, hi = max(0, min(n - 1, edges[j])), max(0, min(n - 1, edges[j + 1]))
            X[s][i, j] = Fm[lo:max(lo, hi) + 1].max(0)


t0 = time.time()
if a.cache and os.path.exists(a.cache):
    Z = np.load(a.cache); X = {s: Z[s] for s in segs}; print('segment features loaded from', a.cache, flush=True)
else:
    env = lmdb.open(a.lmdb, readonly=True, lock=False, readahead=True)
    cur, frames, done = None, {}, 0
    with env.begin() as txn:
        for key, val in txn.cursor():
            k = key.decode(); seq = k.split("/")[0]
            if seq != cur:
                if cur in by_seq:
                    process(cur, frames); done += 1
                    if done % 50 == 0:
                        print(f"features: {done}/{len(by_seq)} recordings | {(time.time() - t0) / 60:.1f} min", flush=True)
                cur, frames = seq, {}
            if seq in by_seq:
                frames[int(k.rsplit("_", 1)[1].split(".")[0]) - 1] = np.frombuffer(val, np.float32)
        if cur in by_seq:
            process(cur, frames)
    print(f"segment features done in {(time.time() - t0) / 60:.1f} min", flush=True)

    if a.cache:
        np.savez(a.cache, **X)
Xg = {s: torch.from_numpy(X[s]).to(dev) for s in X}
Y = {s: torch.tensor([r[3:6] for r in segs[s]]).to(dev) for s in segs}
mu = Xg["train"][:4000].float().mean((0, 1)); sd = Xg["train"][:4000].float().std((0, 1)) + 1e-3



# ------------------------------------------------------------------ action history per segment (used at the end, and by --reread)
def histories(rows):
    H = torch.full((len(rows), a.K), -1, dtype=torch.long)
    per = collections.defaultdict(list)
    for i, r in enumerate(rows):
        per[r[0]].append(i)
    for seq, ids in per.items():
        ends = sorted(ids, key=lambda i: rows[i][2])
        for i in ids:
            cut = rows[i][1] - 30
            past = [j for j in ends if rows[j][2] <= cut][-a.K:]
            if past:
                H[i, a.K - len(past):] = torch.tensor(past)
    return H



def contexts(rows):
    """[n, ctx+1] segment indices: the ctx segments of the same recording that ENDED before this one (oldest first,
    right-aligned, -1 = none), then the segment itself in the last column. Ordered by end frame, so everything a
    past action's label is read from has ended before that action ends, hence before any later anticipation cut."""
    C = torch.full((len(rows), a.ctx + 1), -1, dtype=torch.long)
    per = collections.defaultdict(list)
    for i, r in enumerate(rows):
        per[r[0]].append(i)
    for ids in per.values():
        ids = sorted(ids, key=lambda i: (rows[i][2], rows[i][1]))
        for k, i in enumerate(ids):
            past = ids[max(0, k - a.ctx):k]
            C[i, a.ctx - len(past):a.ctx] = torch.tensor(past, dtype=torch.long)
            C[i, a.ctx] = i
    return C.to(dev)


CTX = {s: contexts(segs[s]) for s in segs} if a.ctx else None
KH = 8                                                            # history slots the anticipation model reads
if a.reread:
    assert not a.ctx and a.base and KH <= a.reread <= a.K, "--reread needs --base, no --ctx, and 8 <= reread <= K"
    HIST = {s: histories(segs[s]) for s in segs}
    CTX = {s: HIST[s][:, -a.reread:].to(dev) for s in segs}      # the last --reread actions before each segment's cut (-1 = none)


if a.after:
    assert a.ctx and a.base and not a.reread and a.after >= KH - 1, "--after needs --ctx, --base and at least 7"
    HIST = {s: histories(segs[s]) for s in segs}

    def afters(rows):
        """[n, after]: the next actions of the same recording in end order (the order of the history), -1 = none."""
        A = torch.full((len(rows), a.after), -1, dtype=torch.long)
        per = collections.defaultdict(list)
        for i, r in enumerate(rows):
            per[r[0]].append(i)
        for ids in per.values():
            ids = sorted(ids, key=lambda i: rows[i][2])
            for k, i in enumerate(ids):
                nxt = ids[k + 1:k + 1 + a.after]
                A[i, :len(nxt)] = torch.tensor(nxt, dtype=torch.long)
        return A.to(dev)

    AFT = {s: afters(segs[s]) for s in segs}


def inputs(s, idx, na=None, aft=None):
    """what the recognizer gets for segments idx of split s: their windows, or (ctx > 0) the windows of the
    preceding segments too, with a mask for the missing ones."""
    if not (a.ctx or a.reread):
        return (Xg[s][idx],)
    c = CTX[s][idx]
    if a.after:                                                    # + the later actions: the first na of the next ones, or the given ones
        if aft is None:
            aft = AFT[s][idx].clone()
            aft[torch.arange(a.after, device=dev)[None] >= na[:, None]] = -1
        c = torch.cat([c, aft], 1)
    pad = c < 0
    if a.reread:                                                   # a segment with no past action: keep one (empty) slot so attention has something
        pad = pad.clone(); pad[:, -1] &= ~pad.all(1)
    return Xg[s][c.clamp(min=0)], pad


# ------------------------------------------------------------------ 2. recognizer
def _enc(d, n):
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, batch_first=True, norm_first=True, activation="gelu"), n)


class Rec(nn.Module):
    """flat: blocks over the W windows, mean-pooled. unet: W -> W/2 -> W/4 (average pooling between levels), then back
    up (nearest upsampling + skip connection + one block per level); the read-out concatenates the mean of every level
    (coarse W/4, middle W/2, fine W), so the classifier sees short and long time scales."""
    def __init__(self):
        super().__init__()
        d = a.d
        self.inp = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, d)); self.pos = nn.Parameter(torch.zeros(1, W, d))
        if a.arch == "flat":
            self.block = _enc(d, a.layers); k = 1
        else:
            assert W % 4 == 0, "--win must be a multiple of 4 for the U-Net"
            self.e1, self.e2, self.mid = _enc(d, a.layers), _enc(d, a.layers), _enc(d, a.layers)
            self.p2 = nn.Parameter(torch.zeros(1, W // 2, d)); self.p3 = nn.Parameter(torch.zeros(1, W // 4, d))
            self.f2, self.f1 = nn.Linear(2 * d, d), nn.Linear(2 * d, d)
            self.d2, self.d1 = _enc(d, 1), _enc(d, 1); k = 3
        self.norm = nn.LayerNorm(k * d); self.drop = nn.Dropout(0.2)
        if a.ctx or a.reread:                                        # a second transformer over the sequence of segments
            self.cin = nn.Linear(k * d, d); self.cpos = nn.Parameter(torch.zeros(1, a.reread or a.ctx + 1 + a.after, d))
            self.cblock = _enc(d, a.ctx_layers); self.cnorm = nn.LayerNorm(d); k = 1
        self.outs = nn.ModuleList(nn.Linear(k * d, n) for n in SIZES)

    def levels(self, x):
        """the token states of every level, coarse to fine (unet) or the single level (flat)."""
        h = self.inp((x.float() - mu) / sd) + self.pos
        if a.arch == "flat":
            return [self.block(h)]
        s1 = self.e1(h)                                                          # [B, W, d]
        s2 = self.e2(F.avg_pool1d(s1.transpose(1, 2), 2).transpose(1, 2) + self.p2)   # [B, W/2, d]
        m = self.mid(F.avg_pool1d(s2.transpose(1, 2), 2).transpose(1, 2) + self.p3)   # [B, W/4, d]
        u2 = self.d2(self.f2(torch.cat([m.repeat_interleave(2, 1), s2], -1)))
        u1 = self.d1(self.f1(torch.cat([u2.repeat_interleave(2, 1), s1], -1)))
        return [m, u2, u1]

    def forward(self, x, pad=None):
        if a.ctx or a.reread:                                        # x [B, S, W, 2048], pad [B, S] (True = no segment)
            B, S = x.shape[:2]
            v = self.norm(torch.cat([l.mean(1) for l in self.levels(x.flatten(0, 1))], -1)).view(B, S, -1)
            h = self.cblock(self.cin(v) + self.cpos, src_key_padding_mask=pad)
            h = self.cnorm(h if a.reread else h[:, a.ctx])           # --ctx: read out at the segment itself (position ctx; later actions, if any, follow it); --reread: every position
        else:
            h = self.norm(torch.cat([l.mean(1) for l in self.levels(x)], -1))
        return [o(self.drop(h)) for o in self.outs]


def fit(idx, seed=0):
    torch.manual_seed(seed)
    m = Rec().to(dev)
    if a.reread:
        idx = idx[(CTX["train"][idx] >= 0).any(1)]                 # segments with at least one past action
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05)
    steps = a.epochs * math.ceil(len(idx) / 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)
    for ep in range(a.epochs):
        m.train()
        perm = idx[torch.randperm(len(idx), device=dev)]
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            lg = m(*inputs("train", b, torch.randint(0, a.after + 1, (len(b),), device=dev) if a.after else None))
            if a.reread:                                           # every past action in the window is labelled
                c = CTX["train"][b]; ok = c >= 0
                if a.reread_loss == "last":
                    ok[:, :-1] = False
                lg = [l[ok] for l in lg]; yb = Y["train"][c.clamp(min=0)][ok]
            else:
                yb = Y["train"][b]
            loss = sum(F.cross_entropy(lg[j].float(), yb[:, j], label_smoothing=0.1) for j in range(3))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m


BS = 128 if (a.ctx or a.reread) else 1024


@torch.no_grad()
def predict(m, split, idx):
    m.eval()
    out = [[], [], []]
    for s in range(0, len(idx), BS):
        for j, o in enumerate(m(*inputs(split, idx[s:s + BS]))):
            out[j].append(o.argmax(-1))
    return torch.stack([torch.cat(o) for o in out], 1)


@torch.no_grad()
def probs(m, split, idx):
    m.eval()
    out = []
    for s in range(0, len(idx), BS):
        out.append(torch.cat([o.float().softmax(-1) for o in m(*inputs(split, idx[s:s + BS]))], -1).half())
    return torch.cat(out)


def acc(p, y):
    return {k: round(100 * (p[:, j] == y[:, j]).float().mean().item(), 1) for j, k in enumerate(("action", "verb", "noun"))}


seqs = sorted({r[0] for r in segs["train"]})
if a.fold_by == "toy":                                           # recording name = ..._<person>-<toy>_<person>_user_id_<date>_<time>
    import re
    toy_of = {}
    for q in seqs:
        mt = re.search(r"_\d+-([A-Za-z0-9]+)_\d+_user_id_", q)
        assert mt, f"no toy id in recording name {q}"
        toy_of[q] = mt.group(1)
    toys = sorted(set(toy_of.values()))
    fold_of = {q: toys.index(toy_of[q]) % a.folds for q in seqs}
    vt = {re.search(r"_\d+-([A-Za-z0-9]+)_\d+_user_id_", r[0]).group(1) for r in segs["validation"]}
    print(f"folds by toy: {len(toys)} train toys ({', '.join(toys[:6])}, ...); validation toys {len(vt)}, of which unseen in train {len(vt - set(toys))}", flush=True)
else:
    fold_of = {q: i % a.folds for i, q in enumerate(seqs)}
fold = torch.tensor([fold_of[r[0]] for r in segs["train"]], device=dev)
if a.reread or a.after:
    @torch.no_grad()
    def reread_probs(m, split, idx):
        m.eval()
        if a.after:                                                # slot k (k-th most recent past action) is read with the k-1 past actions after it
            Hd = HIST[split].to(dev)[idx]
            out = torch.zeros(len(idx), KH, sum(SIZES), dtype=torch.float16, device=dev)
            for k in range(1, KH + 1):
                j = Hd[:, -k]
                aft = torch.full((len(idx), a.after), -1, dtype=torch.long, device=dev)
                if k > 1:
                    aft[:, :k - 1] = Hd[:, -k + 1:]
                for s in range(0, len(idx), BS):
                    o = m(*inputs(split, j[s:s + BS].clamp(min=0), aft=aft[s:s + BS]))
                    out[s:s + BS, KH - k] = torch.cat([x.float().softmax(-1) for x in o], -1).half()
            return out
        out = []
        for s in range(0, len(idx), BS):
            out.append(torch.cat([o[:, -KH:].float().softmax(-1) for o in m(*inputs(split, idx[s:s + BS]))], -1).half())
        return torch.cat(out)

    hp_tr = torch.zeros(len(Y["train"]), KH, sum(SIZES), dtype=torch.float16, device=dev)
    for k in range(a.folds):
        m = fit((fold != k).nonzero().flatten(), seed=k)
        te = (fold == k).nonzero().flatten()
        hp_tr[te] = reread_probs(m, "train", te)
        print(f"fold {k + 1}/{a.folds} done | {(time.time() - t0) / 60:.1f} min", flush=True)
    m = fit(torch.arange(len(Y["train"]), device=dev), seed=99)
    hp_va = reread_probs(m, "validation", torch.arange(len(Y["validation"]), device=dev))
    B = torch.load(a.base, weights_only=False)
    print((f"re-read recognizer: the last {a.reread} past actions read together" if a.reread else
           f"re-read recognizer: each past action sees the {a.ctx} actions before it and the later past actions (up to {a.after})") +
          f" ({a.ctx_layers} sequence layers), "
          f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M parameters. Top-1 action accuracy of the labels in the last {KH} "
          f"history slots (slot 1 = the most recent past action), re-read vs the per-segment recognizer {a.base}:", flush=True)
    ACC = {"base": B["acc"]}
    for s, hp in (("train", hp_tr), ("validation", hp_va)):
        H8 = HIST[s][:, -KH:].to(dev); ok = H8 >= 0
        true = Y[s][H8.clamp(min=0)][..., 0]
        new = hp[..., :SIZES[0]].float().argmax(-1) == true
        old = B[s]["pred"].to(dev)[H8.clamp(min=0)][..., 0] == true
        f = lambda c, mk: round(100 * (c & mk).sum().item() / max(mk.sum().item(), 1), 1)   # noqa: E731
        ACC[s] = {"reread": f(new, ok), "base": f(old, ok)}
        print(f"  {s}{' (out-of-fold)' if s == 'train' else ''}: all slots  re-read {ACC[s]['reread']}  per-segment {ACC[s]['base']}", flush=True)
        for j in range(1, KH + 1):
            mk = torch.zeros_like(ok); mk[:, -j] = ok[:, -j]
            print(f"    slot {j}: re-read {f(new, mk)}  per-segment {f(old, mk)}  ({mk.sum().item()} labels)", flush=True)
    res = {"acc": ACC, "K": a.K, "sizes": SIZES, "reread": a.reread, "after": a.after}
    for s, hp in (("train", hp_tr), ("validation", hp_va)):
        assert torch.equal(B[s]["y"], Y[s].cpu()) and torch.equal(B[s]["hist"][:, -KH:], HIST[s][:, -KH:]), "--base is from another segment list / history"
        res[s] = {"y": Y[s].cpu(), "pred": B[s]["pred"], "prob": B[s]["prob"], "hist": HIST[s], "seg": torch.from_numpy(X[s].max(1)),
                  "hprob": hp.cpu()}                               # [n, 8, classes]: the last 8 past actions as read at this segment's cut
    torch.save(res, os.path.join(a.out, "recog.pt"))
    print(f"saved {os.path.join(a.out, 'recog.pt')} | done in {(time.time() - t0) / 60:.1f} min")
    raise SystemExit

pred_tr = torch.zeros_like(Y["train"])
prob_tr = torch.zeros(len(Y["train"]), sum(SIZES), dtype=torch.float16, device=dev)
for k in range(a.folds):
    m = fit((fold != k).nonzero().flatten(), seed=k)
    te = (fold == k).nonzero().flatten()
    pred_tr[te] = predict(m, "train", te); prob_tr[te] = probs(m, "train", te)
    print(f"fold {k + 1}/{a.folds}: top-1 {acc(pred_tr[te], Y['train'][te])} | {(time.time() - t0) / 60:.1f} min", flush=True)
m = fit(torch.arange(len(Y["train"]), device=dev), seed=99)
va = torch.arange(len(Y["validation"]), device=dev)
pred_va = predict(m, "validation", va); prob_va = probs(m, "validation", va)
ACC = {"train_out_of_fold": acc(pred_tr, Y["train"]), "validation": acc(pred_va, Y["validation"])}
print(f"recognizer ({a.arch}, {a.layers} layers, width {a.d}, {W} windows, {"each segment alone" if not a.ctx else f"sees the {a.ctx} segments before it ({a.ctx_layers} sequence layers)"}, {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M parameters) "
      f"top-1 accuracy: {ACC}", flush=True)


res = {"acc": ACC, "K": a.K, "sizes": SIZES}
for s, p, pr in (("train", pred_tr, prob_tr), ("validation", pred_va, prob_va)):
    H = histories(segs[s])
    res[s] = {"y": Y[s].cpu(), "pred": p.cpu(), "prob": pr.cpu(), "hist": H,
              "seg": torch.from_numpy(X[s].max(1))}      # [n, 2048] TSM features of each segment
    n = (H >= 0).sum(1).float()
    print(f"{s}: past actions per segment mean {n.mean():.1f}, median {n.median():.0f}, max {n.max():.0f}, "
          f"at the cap ({a.K}) {(n == a.K).float().mean():.1%}, none {(n == 0).float().mean():.1%}", flush=True)
torch.save(res, os.path.join(a.out, "recog.pt"))
print(f"saved {os.path.join(a.out, 'recog.pt')} | done in {(time.time() - t0) / 60:.1f} min")

"""Ego-Exo4D: past-step recognizer and the step history of every anticipation segment, for one view's bank (same
recipe and output format as runs/qwen3/06_recog.py, so 04_probe.py --recog reads it; rows like tsm_t10_kd+hS).
1. Segment features: the Omnivore vectors of the bank's camera whose clip centre lies inside the step, max-pooled into 8 windows.
2. Recognizer: 1 transformer block over the 8 windows -> keystep / scenario / task. Train predictions are OUT-OF-FOLD by
   TAKE (the recognizer never saw the recording it labels); validation predictions come from a recognizer trained on all of train.
3. History: the last K steps of the same take that END before the cut (1 s before the start), oldest first.
Also writes <bank>/names.json = {class index: step name} (for the text history, 11_text_feats.py --names).
usage: python 02_recog.py /workspace/data/egoexo /workspace/outputs/egoexo_bank_ego [--K 16]      -> <bank>/recog.pt
"""
import argparse, collections, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("bank")
ap.add_argument("--K", type=int, default=16)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--stride_s", type=float, default=16 / 30)
ap.add_argument("--win_s", type=float, default=32 / 30)
a = ap.parse_args()
dev = "cuda"
t0 = time.time()
B = {s: torch.load(os.path.join(a.bank, f"{s}.pt")) for s in ("train", "validation")}
segs = {s: list(zip(B[s]["seq"], B[s]["start_s"].tolist(), B[s]["end_s"].tolist(), B[s]["camera"])) for s in B}
SIZES = [int(max(B[s]["y"][:, j].max() for s in B)) + 1 for j in range(3)]
D = B["train"]["recent"].shape[-1]
FD = os.path.join(a.root, "features", "omnivore_video")
print({s: len(r) for s, r in segs.items()}, f"segments | classes {SIZES} | features {D}-d | view {B['train'].get('view')}", flush=True)

names = {}                                                       # class index -> step name
for f in ("train", "val"):
    for v in json.load(open(os.path.join(a.root, "annotations", f"keystep_{f}.json")))["annotations"].values():
        for g in v["segments"]:
            if g["step_unique_id"] in B["train"]["step_ids"]:
                names[B["train"]["step_ids"].index(g["step_unique_id"])] = g["step_name"].strip()
json.dump(names, open(os.path.join(a.bank, "names.json"), "w"), indent=0)
print(f"{len(names)} step names, e.g. {list(names.values())[:4]}", flush=True)

X = {s: np.zeros((len(r), 8, D), np.float16) for s, r in segs.items()}
cache = {}
for s, rows in segs.items():
    for i, (v, st, en, cam) in enumerate(rows):
        if cam not in cache:
            if len(cache) > 8:
                cache.clear()
            cache[cam] = torch.load(os.path.join(FD, cam)).float().reshape(-1, D).numpy()
        Fm = cache[cam]; n = len(Fm)
        lo = int(np.clip(math.ceil((st - a.win_s / 2) / a.stride_s), 0, n - 1))      # vectors whose clip centre is inside the step
        hi = int(np.clip(math.floor((en - a.win_s / 2) / a.stride_s), lo, n - 1))
        edges = np.linspace(lo, hi + 1, 9)
        for j in range(8):
            e0 = min(hi, int(edges[j])); e1 = max(e0 + 1, int(math.ceil(edges[j + 1])))
            X[s][i, j] = Fm[e0:e1].max(0)
Xg = {s: torch.from_numpy(X[s]).to(dev) for s in X}
Y = {s: B[s]["y"].long().to(dev) for s in B}
mu = Xg["train"][:4000].float().mean((0, 1)); sd = Xg["train"][:4000].float().std((0, 1)) + 1e-3


class Rec(nn.Module):
    def __init__(self, d=512):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d)); self.pos = nn.Parameter(torch.zeros(1, 8, d))
        self.block = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, batch_first=True, norm_first=True,
                                                                      activation="gelu"), 1)
        self.norm = nn.LayerNorm(d); self.drop = nn.Dropout(0.2)
        self.outs = nn.ModuleList(nn.Linear(d, n) for n in SIZES)

    def forward(self, x):
        h = self.norm(self.block(self.inp((x.float() - mu) / sd) + self.pos)).mean(1)
        return [o(self.drop(h)) for o in self.outs]


def fit(idx, seed=0):
    torch.manual_seed(seed)
    m = Rec().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05)
    steps = a.epochs * math.ceil(len(idx) / 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)
    for ep in range(a.epochs):
        m.train()
        perm = idx[torch.randperm(len(idx), device=dev)]
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            lg = m(Xg["train"][b])
            loss = sum(F.cross_entropy(lg[j].float(), Y["train"][b, j], label_smoothing=0.1) for j in range(3))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m


@torch.no_grad()
def run(m, x):
    m.eval()
    pred, prob = [], []
    for s in range(0, len(x), 1024):
        o = [t.float() for t in m(x[s:s + 1024])]
        pred.append(torch.stack([t.argmax(-1) for t in o], 1)); prob.append(torch.cat([t.softmax(-1) for t in o], -1).half())
    return torch.cat(pred), torch.cat(prob)


def acc(p, y):
    return {k: round(100 * (p[:, j] == y[:, j]).float().mean().item(), 1) for j, k in enumerate(("action", "verb", "noun"))}


vids = sorted({r[0] for r in segs["train"]})
fold_of = {v: i % a.folds for i, v in enumerate(vids)}
fold = torch.tensor([fold_of[r[0]] for r in segs["train"]], device=dev)
pred_tr = torch.zeros_like(Y["train"]); prob_tr = torch.zeros(len(Y["train"]), sum(SIZES), dtype=torch.float16, device=dev)
for k in range(a.folds):
    te = (fold == k).nonzero().flatten()
    m = fit((fold != k).nonzero().flatten(), seed=k)
    pred_tr[te], prob_tr[te] = run(m, Xg["train"][te])
    print(f"fold {k + 1}/{a.folds}: top-1 {acc(pred_tr[te], Y['train'][te])}", flush=True)
m = fit(torch.arange(len(Y["train"]), device=dev), seed=99)
pred_va, prob_va = run(m, Xg["validation"])
ACC = {"train_out_of_fold": acc(pred_tr, Y["train"]), "validation": acc(pred_va, Y["validation"])}
print(f"recognizer top-1 accuracy (keystep / scenario / task): {ACC}", flush=True)


def histories(rows):
    H = torch.full((len(rows), a.K), -1, dtype=torch.long)
    per = collections.defaultdict(list)
    for i, r in enumerate(rows):
        per[r[0]].append(i)
    for v, ids in per.items():
        ends = sorted(ids, key=lambda i: rows[i][2])
        for i in ids:
            cut = rows[i][1] - 1.0
            past = [j for j in ends if rows[j][2] <= cut][-a.K:]
            if past:
                H[i, a.K - len(past):] = torch.tensor(past)
    return H


res = {"acc": ACC, "K": a.K, "sizes": SIZES}
for s, p, pr in (("train", pred_tr, prob_tr), ("validation", pred_va, prob_va)):
    H = histories(segs[s])
    res[s] = {"y": Y[s].cpu(), "pred": p.cpu(), "prob": pr.cpu(), "hist": H, "seg": torch.from_numpy(X[s]).float().max(1).values.half()}
    n = (H >= 0).sum(1).float()
    print(f"{s}: past steps per segment mean {n.mean():.1f}, median {n.median():.0f}, at the cap ({a.K}) {(n == a.K).float().mean():.1%}, "
          f"none {(n == 0).float().mean():.1%}", flush=True)
torch.save(res, os.path.join(a.bank, "recog.pt"))
print(f"saved {os.path.join(a.bank, 'recog.pt')} | done in {(time.time() - t0) / 60:.1f} min")

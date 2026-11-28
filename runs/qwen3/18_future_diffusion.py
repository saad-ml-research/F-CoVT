"""Stage 1 of 'imagine the future': a diffusion model that generates the next 2 s of TSM video features (the 8 windows
of 0.25 s that the oracle teacher reads; the action starts at +1 s) from the past 10 s. At test time it sees only the
past. Feature space, not pixels.
Recipe: Diffusion Forcing (Chen et al., NeurIPS 2024) with a flow-matching loss. Every future window gets its OWN noise
level t in [0, 1] (t = 1 = fully masked); the past stays clean. At test time all 8 future windows start as pure noise
and are denoised together in --steps Euler steps, --K independent samples per segment.
  context (clean)  : TSM last 10 s (5 windows of 2 s, the bank's 'hist') + last 2 s (8 windows of 0.25 s, 'recent')
  target (masked)  : TSM next 2 s (8 windows of 0.25 s, the bank's 'fut', training data only)
  space            : TSM features standardized exactly as in 04_probe.py, PCA to --dim (fit on train), whitened
  model            : bidirectional transformer over 13 context + 8 future tokens; noise-level, position and
                     role (context / future) embeddings added per token
  loss             : flow matching: x_t = (1 - t) x + t eps, predict v = eps - x, MSE on the future tokens only
  training noise   : 50% one shared t for all future windows, 50% an independent t per window, + --p_full fully
                     masked; context noise augmentation (t <= --ctx_noise) on half the batches; EMA weights; the
                     epoch is picked by held-out flow loss on 10% of train (never validation)
Baselines saved alongside:
  reg   the same transformer trained to regress the future directly (MSE) = a deterministic predictor, like our
        earlier 'imagination' latents
  copy  the last observed 0.25-s window repeated 8 times
  pca   the TRUE future after PCA compression = the best any generator in this space can do (upper bound)
Saves <out>/gen_fut.pt = {"validation": {"diff": [n, K, 8, 2048], "reg"/"copy"/"pca": [n, 1, 8, 2048] fp16 in raw
TSM space, "y"}} and <out>/stage1.json (metrics). 04_probe.py --gen_fut reads it (rows oracle@<name>).
usage: python 18_future_diffusion.py /workspace/outputs/tsm_bank /workspace/outputs/futdiff [--epochs 150] [--K 8]
"""
import argparse, copy, json, math, os, time
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("tsm"); ap.add_argument("out")
ap.add_argument("--dim", type=int, default=512, help="PCA dimensions the diffusion runs in")
ap.add_argument("--d", type=int, default=512); ap.add_argument("--blocks", type=int, default=6)
ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--epochs", type=int, default=150); ap.add_argument("--every", type=int, default=10)
ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--ema", type=float, default=0.999)
ap.add_argument("--p_full", type=float, default=0.25, help="extra share of batches with ALL future windows fully masked")
ap.add_argument("--ctx_noise", type=float, default=0.1)
ap.add_argument("--K", type=int, default=8, help="imagined futures per segment")
ap.add_argument("--steps", type=int, default=20, help="Euler steps per sample")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=0, help="smoke test: first N segments of each split")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda"
torch.manual_seed(a.seed)
t0 = time.time()
lg = lambda *x: print(f"[{(time.time() - t0) / 60:5.1f} min]", *x, flush=True)   # noqa: E731

# ------------------------------------------------------------------ data
T = {s: torch.load(os.path.join(a.tsm, f"{s}.pt")) for s in ("train", "validation")}
for s in T:
    n = len(T[s]["y"])
    T[s] = {k: (v[: a.limit or None] if torch.is_tensor(v) and v.dim() > 0 and len(v) == n else v) for k, v in T[s].items()}
x_ = T["train"]["recent"][:4000].float().reshape(-1, 2048)
MT, ST = x_.mean(0).to(dev), (x_.std(0) + 1e-3).to(dev)                 # the same standardization as 04_probe.py
std = lambda x: (x.to(dev).float() - MT) / ST                            # noqa: E731

# PCA on standardized train windows (context + future), then whitening
g = torch.Generator().manual_seed(0)
tr = T["train"]
pool = [tr["recent"].reshape(-1, 2048), tr["fut"].reshape(-1, 2048), tr["hist"][:, -5:][tr["hist_mask"][:, -5:]]]
pool = torch.cat([p[torch.randperm(len(p), generator=g)[:80000]] for p in pool])
S = std(pool)
MU = S.mean(0)
_, _, V = torch.pca_lowrank(S - MU, q=a.dim, center=False, niter=4)          # [2048, dim]
SC = ((S - MU) @ V).std(0) + 1e-6
del S, pool
enc = lambda x: ((std(x) - MU) @ V) / SC                                 # noqa: E731  raw [.., 2048] -> whitened [.., dim]
dec = lambda z: ((z * SC) @ V.T + MU) * ST + MT                          # noqa: E731  whitened -> raw TSM space
xv = std(T["validation"]["fut"][:2000].reshape(-1, 2048))
rec = ((xv - MU) @ V) @ V.T + MU
EV = float(1 - ((xv - rec) ** 2).sum() / ((xv - MU) ** 2).sum())
lg(f"PCA {a.dim}-d keeps {100 * EV:.1f}% of the variance of validation future windows")


def build(s):
    d = T[s]
    ctx = torch.cat([d["hist"][:, -5:], d["recent"]], 1)                  # [n, 13, 2048]: -10 s ... 0 s
    cm = torch.cat([d["hist_mask"][:, -5:], torch.ones(len(ctx), 8, dtype=torch.bool)], 1)
    zc = torch.cat([enc(ctx[i:i + 2048]) for i in range(0, len(ctx), 2048)])
    zf = torch.cat([enc(d["fut"][i:i + 2048]) for i in range(0, len(ctx), 2048)])
    return zc, zf, cm.to(dev)


ZC, ZF, CM = build("train")
VZC, VZF, VCM = build("validation")
lg(f"train {len(ZC)} | validation {len(VZC)} segments | context {tuple(ZC.shape[1:])} future {tuple(ZF.shape[1:])}")
perm = torch.randperm(len(ZC), generator=torch.Generator().manual_seed(a.seed)).to(dev)
HO, FI = perm[: len(perm) // 10], perm[len(perm) // 10:]
ROLE = torch.tensor([0] * 13 + [1] * 8, device=dev)


def fourier(t):
    f = torch.exp(torch.linspace(0, math.log(1000), 32, device=t.device))
    ang = t[..., None] * f * math.pi
    return torch.cat([ang.sin(), ang.cos()], -1)


class Den(nn.Module):
    def __init__(self):
        super().__init__()
        d = a.d
        self.inp = nn.Linear(a.dim, d)
        self.pos = nn.Parameter(torch.randn(1, 21, d) * 0.02)
        self.role = nn.Embedding(2, d)
        self.temb = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, 8, 4 * d, a.drop, batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, a.blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, a.dim)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, zc, zf, tc, tf, cm):
        h = self.inp(torch.cat([zc, zf], 1)) + self.pos + self.role(ROLE) + self.temb(fourier(torch.cat([tc, tf], 1)))
        pad = ~torch.cat([cm, torch.ones(len(cm), 8, dtype=torch.bool, device=dev)], 1)
        return self.out(self.norm(self.blocks(h, src_key_padding_mask=pad)[:, 13:]))


def ctx_aug(zc):
    B = len(zc)
    c = torch.rand(B, 1, device=dev) * a.ctx_noise * (torch.rand(B, 1, device=dev) < 0.5)
    return (1 - c[..., None]) * zc + c[..., None] * torch.randn_like(zc), c.expand(B, 13)


def loss_fn(m, b, kind):
    x0, B = ZF[b], len(b)
    zc, tc = ctx_aug(ZC[b])
    if kind == "reg":                                                    # deterministic: predict the future itself
        out = m(zc, torch.zeros_like(x0), tc, torch.ones(B, 8, device=dev), CM[b])
        return ((out - x0) ** 2).mean()
    eps = torch.randn_like(x0)
    tf = torch.where(torch.rand(B, 1, device=dev) < 0.5, torch.rand(B, 1, device=dev).expand(B, 8), torch.rand(B, 8, device=dev))
    tf = torch.where(torch.rand(B, 1, device=dev) < a.p_full, torch.ones_like(tf), tf)
    xt = (1 - tf[..., None]) * x0 + tf[..., None] * eps
    return ((m(zc, xt, tc, tf, CM[b]) - (eps - x0)) ** 2).mean()


@torch.no_grad()
def heldout(m, kind):
    st_ = torch.cuda.get_rng_state(); torch.cuda.manual_seed(1234)
    m.eval()
    ls = [float(loss_fn(m, HO[i:i + 1024], kind)) * len(HO[i:i + 1024]) for r in range(3 if kind == "diff" else 1)
          for i in range(0, len(HO), 1024)]
    torch.cuda.set_rng_state(st_)
    return sum(ls) / (len(HO) * (3 if kind == "diff" else 1))


def fit(kind):
    m = Den().to(dev)
    ema = copy.deepcopy(m).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(FI) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    best = (float("inf"), None, 0)
    lg(f"[{kind}] training {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M parameters, {a.epochs} epochs")
    for ep in range(a.epochs):
        m.train()
        pm = FI[torch.randperm(len(FI), device=dev)]
        for i in range(0, len(pm), a.bs):
            loss = loss_fn(m, pm[i:i + a.bs], kind)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), m.parameters()):
                    pe.lerp_(p, 1 - a.ema)
        if (ep + 1) % a.every == 0 or ep == a.epochs - 1:
            h = heldout(ema, kind)
            if h < best[0]:
                best = (h, copy.deepcopy(ema.state_dict()), ep + 1)
            lg(f"[{kind}] epoch {ep + 1:4d}  train loss {float(loss):.4f}  held-out loss {h:.4f}{' *' if best[2] == ep + 1 else ''}")
    ema.load_state_dict(best[1])
    lg(f"[{kind}] kept epoch {best[2]} (held-out loss {best[0]:.4f})")
    return ema


@torch.no_grad()
def sample(m, zc, cm):
    B = len(zc); tc = torch.zeros(B, 13, device=dev)
    ts = torch.linspace(1, 0, a.steps + 1, device=dev)
    outs = []
    for _ in range(a.K):
        x = torch.randn(B, 8, a.dim, device=dev)
        for i in range(a.steps):
            x = x + (ts[i + 1] - ts[i]) * m(zc, x, tc, ts[i].expand(B, 8), cm)
        outs.append(x)
    return torch.stack(outs, 1)                                          # [B, K, 8, dim]


diff = fit("diff")
reg = fit("reg")

# ------------------------------------------------------------------ generate on validation + stage-1 metrics
cos = lambda p, q: torch.nn.functional.cosine_similarity(p, q, dim=-1)   # noqa: E731
n = len(VZC)
OUT = {k: [] for k in ("diff", "reg", "copy", "pca")}
M = {k: torch.zeros(8, device=dev) for k in ("diff_sample", "diff_mean", "diff_best", "reg", "copy", "pca")}
R2 = {k: 0.0 for k in ("diff_sample", "diff_mean", "reg", "copy")}
diff.eval(); reg.eval()
with torch.no_grad():
    for i in range(0, n, 1024):
        zc, cm, zf = VZC[i:i + 1024], VCM[i:i + 1024], VZF[i:i + 1024]
        B = len(zc)
        zs = sample(diff, zc, cm)                                         # [B, K, 8, dim]
        zr = reg(zc, torch.zeros_like(zf), torch.zeros(B, 13, device=dev), torch.ones(B, 8, device=dev), cm)
        true = std(T["validation"]["fut"][i:i + B])                       # standardized space, what the oracle sees
        last = T["validation"]["recent"][i:i + B, -1:].expand(B, 8, 2048)
        gen = {"diff": dec(zs), "reg": dec(zr)[:, None], "copy": last.to(dev).float()[:, None], "pca": dec(zf)[:, None]}
        for k, v in gen.items():
            OUT[k].append(v.half().cpu())
        sv = (gen["diff"] - MT) / ST
        c = cos(sv, true[:, None])                                        # [B, K, 8]
        M["diff_sample"] += c.mean(1).sum(0); M["diff_best"] += c.max(1).values.sum(0)
        M["diff_mean"] += cos(sv.mean(1), true).sum(0)
        for k in ("reg", "copy", "pca"):
            M[k] += cos((gen[k][:, 0] - MT) / ST, true).sum(0)
        R2["diff_sample"] += float(((zs - zf[:, None]) ** 2).mean()) * B
        R2["diff_mean"] += float(((zs.mean(1) - zf) ** 2).mean()) * B
        R2["reg"] += float(((zr - zf) ** 2).mean()) * B
        R2["copy"] += float(((enc(last) - zf) ** 2).mean()) * B
res = {"pca_variance_kept": EV, "cosine_per_window": {k: (v / n).tolist() for k, v in M.items()},
       "whitened_mse": {k: v / n for k, v in R2.items()}, "args": vars(a)}
lg("cosine similarity to the TRUE future, per future window (+0.25 s ... +2 s; the action starts at +1 s):")
print("  " + " ".join(f"{(j + 1) * 0.25:5.2f}" for j in range(8)) + "   mean")
for k, v in M.items():
    v = (v / n).tolist()
    print(f"  {' '.join(f'{x:5.3f}' for x in v)}  {sum(v) / 8:5.3f}   {k}")
lg("mean squared error in the whitened PCA space (1.0 = no better than the average future):",
   {k: round(v / n, 3) for k, v in R2.items()})
torch.save({"validation": {**{k: torch.cat(v) for k, v in OUT.items()}, "y": T["validation"]["y"]}}, os.path.join(a.out, "gen_fut.pt"))
json.dump(res, open(os.path.join(a.out, "stage1.json"), "w"), indent=1)
lg(f"saved {os.path.join(a.out, 'gen_fut.pt')} ({a.K} imagined futures per validation segment) and stage1.json")

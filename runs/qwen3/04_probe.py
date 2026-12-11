"""VLM ladder, rungs 1-4, on the official anticipation set (camera C10119): one attentive probe (same as the TSM
runs: tokens -> 2 transformer blocks -> 3 queries -> verb / object / action, focal loss) over any mix of
  Qwen3-VL frame tokens (03_features.py): 8 history frames (last 60 s) + 4 recent frames (last 2 s), at a chosen layer
  Qwen3-VL last prompt token
  TSM tokens (runs/tsm/01_bank.py): 30 history windows + 8 recent windows (+ 8 future windows, teacher only)
Rows (append @18 / @27 / @36 to pick the Qwen3-VL layer; default 27; with --recog, append +hT / +hTP / +hP to add the
past-action history as label tokens: true labels in train and val / true in train, predicted in val / predicted in both;
row hlab = history labels only):
  q_last    rung 1: the VLM's last prompt token only
  q_rec     rung 1: the 4 recent VLM frames
  q_hist    rung 2a: 8 history + 4 recent VLM frames
  tsm_hist  reference: TSM history + recent (our best student without teaching)
  fuse      rung 3: VLM frames + TSM history + recent
  oracle    TSM history + recent + REAL future (cheating ceiling; the teacher)
  fuse_kd   rung 4: fuse student + KD from the oracle teacher (weight --lam_kd, temperature --T)
  tsm_kd    reference: TSM student + the same teacher
Past-action labels in training (teacher forcing family; all use the recognizer's soft labels at test time):
  +hTS    TRUE labels in training (pure teacher forcing)      +hM50S  each past label true with p = 50%, else soft
  +hAS    p(true) falls 1 -> 0 over the first --tf_end of training (scheduled sampling)
  +hSc    soft labels in + a correction loss: every history token also predicts the TRUE label of its past action
  *_kdB   two teachers: oracle (sees the future) + pastT (sees only the true past labels), same total KD weight
  fusec_* label-aware action head: action score + its verb's + its object's scores (trained end to end)
  row#hit / row#bal ...  GRPO on top of row (starts from row's weights when row is listed before it)
The VLM and TSM banks list the same segments in the same order (checked on the labels).
usage: python 04_probe.py /workspace/outputs/q3_feats /workspace/outputs/tsm_bank
       [--rows q_last,q_rec,q_hist@18,q_hist@27,q_hist@36,fuse,fuse_kd,tsm_hist,tsm_kd] [--seeds 3]
"""
import argparse, collections, copy, glob, json, math, os, re, time
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("q3"); ap.add_argument("tsm")
ap.add_argument("--rows", default="q_last,q_rec,q_hist@18,q_hist@27,q_hist@36,tsm_hist,fuse,fuse_kd,tsm_kd")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--seed0", type=int, default=0, help="first seed (repeat runs: 10, 20, ...); saved files are still numbered _seed0.._seed{n-1}")
ap.add_argument("--hist_keep", type=int, default=-1, help="override the ':5' of t_hist in the rows: keep the last N history "
                "windows of the video bank (0 = all); for banks built with other window sizes (01_bank.py --hist_n / --hist_span)")
ap.add_argument("--d", type=int, default=512)
ap.add_argument("--blocks", type=int, default=2)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--gamma", type=float, default=2.0)
ap.add_argument("--lam_kd", type=float, default=2.0)
ap.add_argument("--T", type=float, default=2.0)
ap.add_argument("--fut_s", type=float, default=0, help="seconds of future the oracle teacher sees (0 = all the bank has; bank from 01_bank.py --fut_s)")
ap.add_argument("--kd_future", type=float, default=0.5, help="*_kdB rows: share of the KD weight on the future teacher (rest on the true-past teacher)")
ap.add_argument("--every", type=int, default=5)
ap.add_argument("--tag", default="")
ap.add_argument("--texts", default="", help='style=path,... from 12_text_styles.py: rows +hXP-<style> (steps), +hXL-<style> (final state)')
ap.add_argument("--lam_hand", type=float, default=0.5, help="weight of the hand-forecast loss for *_kdPA rows")
ap.add_argument("--hands", default="", help="hand_bank.pt from 15_hand_bank.py: rows *_kdP (student + hands), *_kdF (teacher + hands), *_kdPF (both)")
ap.add_argument("--thoughts", default="", help="dir from 13_reason.py thoughts: rows fuse_th_kd (+ 2 reasoning tokens)")
ap.add_argument("--train_subset", default="", help="json list of train indices: train / held-out only on these")
ap.add_argument("--rl_epochs", type=int, default=3, help="GRPO fine-tuning epochs for rows with #<reward>")
ap.add_argument("--rl_lr", type=float, default=1e-5)
ap.add_argument("--rl_G", type=int, default=8, help="sampled top-5 lists per segment (group size)")
ap.add_argument("--rl_beta", type=float, default=0.05, help="KL weight to the supervised starting point")
ap.add_argument("--rl_alpha", type=float, default=0.5, help="class weight = count^-alpha (normalized), for bal rewards")
ap.add_argument("--save_val", default="", help="dir: save each row's validation log-probs per seed (for fusion with TempAgg)")
ap.add_argument("--curve", action="store_true", help="print the full LA curve (recall / top-1 / top-5 acc per tau) on validation")
ap.add_argument("--la", default="0,0.25,0.5,0.75,1,1.5,2,2.5,3,4,5", help="logit-adjustment strengths; picked on held-out TRAIN")
ap.add_argument("--fuse", default="", help='late fusion of val predictions: "rowA|rowB,..." (sum of log-probs)')
ap.add_argument("--text", default="", help="text.pt from 11_text_feats.py: enables +hX (true text) / +hXP (predicted text)")
ap.add_argument("--lam_corr", type=float, default=0.5, help="weight of the history-correction loss (rows +hSc)")
ap.add_argument("--tf_end", type=float, default=0.6, help="+hAS rows: share of training after which the past labels are fully predicted (true -> soft)")
ap.add_argument("--ho_rec", default="", help="a101_vlm train.json: pick the held-out 10%% by RECORDING (whole videos) instead of by segment")
ap.add_argument("--gen_fut", default="", help="gen_fut.pt from 18_future_diffusion.py: rows oracle@<name> = the oracle reading IMAGINED futures (mean probability over the samples)")
ap.add_argument("--experts", default="", help="name=path,... from 17_frame_experts.py: rows ex_<name><k>_..._kd (single-frame expert tokens on the no-history model)")
ap.add_argument("--mem", default="", help="long frame memories, name=path[,name=path] (25_frame_memory.py): rows fm_<name>_kd "
                "(video + memory) and frm_<name>_kd (video + the 12 frames + memory); one pooled SigLIP 2 token per frame, tagged with its time before the cut")
ap.add_argument("--dino", default="", help="dino.pt from 16_dino_grid.py: rows dino_* / both_* (plain-ViT frame tokens, group d_rec)")
ap.add_argument("--recog", default="", help="recog.pt from 06_recog.py: enables history rows (+hT, +hTP, +hP)")
a = ap.parse_args()
dev = "cuda"


def load_q3(split):
    parts = sorted(glob.glob(os.path.join(a.q3, f"{split}_*.pt")), key=lambda p: int(re.findall(r"_(\d+)\.pt$", p)[0]))
    ch = [torch.load(p) for p in parts]
    return {"frames": torch.cat([c["frames"] for c in ch]), "mask": torch.cat([c["mask"] for c in ch]),
            "last": torch.cat([c["last"] for c in ch]), "y": torch.cat([c["y"] for c in ch]), "layers": ch[0]["layers"]}


T = {s: torch.load(os.path.join(a.tsm, f"{s}.pt")) for s in ("train", "validation")}
NOVLM = a.q3 == "none"                          # first argument "none": video-bank rows only (tsm_*, oracle), no VLM features needed
if NOVLM:
    Q = {s: {"y": T[s]["y"].long(), "layers": [27]} for s in T}
    a.q3 = a.tsm                                # the result json goes next to the video bank
else:
    Q = {s: load_q3(s) for s in ("train", "validation")}
for s in Q:
    assert len(Q[s]["y"]) == len(T[s]["y"]) and torch.equal(Q[s]["y"], T[s]["y"]), f"{s}: VLM and TSM banks differ"
VD = T["train"]["recent"].shape[-1]            # width of the video features in the bank given as the 2nd argument
print(f"video bank {a.tsm}: {VD}-d", flush=True)
LAYERS = Q["train"]["layers"]
NFUT = int(round(4 * a.fut_s)) if a.fut_s else T["train"]["fut"].shape[1]      # future windows of 0.25 s for the teacher
assert NFUT <= T["train"]["fut"].shape[1], "the TSM bank holds less future than --fut_s"
_ws = T["train"].get("windows", {}).get("fut_s", 0.25)
print(f"oracle teacher sees the next {NFUT} future windows (each starts {_ws:.2f} s after the previous one); two-teacher rows: {a.kd_future:.2f} future / {1 - a.kd_future:.2f} past", flush=True)
SIZES = [int(max(Q["train"]["y"][:, j].max(), Q["validation"]["y"][:, j].max())) + 1 for j in range(3)]
print(f"train {len(Q['train']['y'])}  val {len(Q['validation']['y'])} | VLM layers {LAYERS} | classes {SIZES}", flush=True)

# token groups: name -> (source, kind id, n tokens); positions = index inside the group
GROUPS = {"q_last": 0, "q_hist": 1, "q_rec": 2, "t_hist": 3, "t_rec": 4, "t_fut": 5, "h": 6, "th": 7, "p_past": 8, "p_fut": 9, "d_rec": 10}
ROWS = {"q_last": ["q_last"], "q_rec": ["q_rec"], "q_hist": ["q_hist", "q_rec"], "tsm_hist": ["t_hist", "t_rec"],
        "tsm_kd": ["t_hist", "t_rec"], "fuse": ["q_hist", "q_rec", "t_hist", "t_rec"],
        "fuse_kd": ["q_hist", "q_rec", "t_hist", "t_rec"], "oracle": ["t_hist", "t_rec", "t_fut"], "hlab": []}
ROWS["fuse_kdH"], ROWS["tsm_kdH"] = ROWS["fuse_kd"], ROWS["tsm_kd"]     # same students, taught by oracleH
ROWS["fuse_th_kd"] = ROWS["fuse_kd"] + ["th"]
# history-length ablation (same teacher): no VLM history frames / TSM history 30 s or 10 s / both short
ROWS["fuse_noqh_kd"] = ["q_rec", "t_hist", "t_rec"]
ROWS["fuse_t30_kd"] = ["q_hist", "q_rec", "t_hist:15", "t_rec"]
ROWS["fuse_t10_kd"] = ["q_hist", "q_rec", "t_hist:5", "t_rec"]
ROWS["fuse_t10_noqh_kd"] = ["q_rec", "t_hist:5", "t_rec"]
ROWS["fuse_t10_noqh"] = ROWS["fuse_t10_noqh_kd"]                   # same model WITHOUT the oracle teacher (teacher ablation)
ROWS["fuse_t30_noqh_kd"] = ["q_rec", "t_hist:15", "t_rec"]
# plain ViT (DINOv2, 3 x 3 grid of the 4 recent frames) instead of / next to the VLM frames; tsm_t10 = no frame tokens at all
ROWS["dino_t10_kd"] = ["d_rec", "t_hist:5", "t_rec"]
ROWS["both_t10_kd"] = ["q_rec", "d_rec", "t_hist:5", "t_rec"]
ROWS["tsm_t10_kd"] = ["t_hist:5", "t_rec"]
# single-frame vision experts (17_frame_experts.py) on the no-history model: ex_dino9_sam4_kd = + 9 DINOv2 + 4 SAM tokens
ROWS["tsm_t10"] = ["t_hist:5", "t_rec"]; ROWS["vlm_rec"] = ["q_rec"]; ROWS["vlm_rec_kd"] = ["q_rec"]
ROWS["fusel_t10_noqh_kd"] = ["q_last", "q_rec", "t_hist:5", "t_rec"]     # + the VLM's last-token ("what next") state
ROWS["fuse_t10_noqh_kdH"] = ROWS["fuse_t10_noqh_kd"]              # teacher = oracle that also sees the TRUE past labels
ROWS["fuse_t10_noqh_kdB"] = ROWS["fuse_t10_noqh_kd"]              # two teachers: oracle (future) + pastT (true past labels)
ROWS["fusec_t10_noqh_kd"] = ROWS["fuse_t10_noqh_kd"]              # label-aware action head (verb + object scores added)
MDROP = {}                     # row base -> share of training examples whose TSM tokens are hidden (modality dropout)
for _r in a.rows.split(","):
    _b = _r.split("@")[0].split("#")[0].split("+")[0]
    _md = re.fullmatch(r"(.+)_mdT(\d+)_kd", _b)                  # fuse_t10_noqh_mdT50_kd = main model, TSM hidden in 50% of
    if _md:                                                       # training examples (never at test time)
        ROWS[_b] = ROWS[_md.group(1) + "_kd"]; MDROP[_b] = int(_md.group(2)) / 100
    if _b.startswith("ex_") and _b.endswith("_kd"):
        _t = _b[3:-3].split("_")
        for _x in _t:
            GROUPS.setdefault("x_" + _x, len(GROUPS))
        ROWS[_b] = ROWS["fuse_t10_noqh_kd"] + ["x_" + _x for _x in _t]
    if _b.startswith("fr_") and _b.endswith("_kd"):               # fr_<variant>_kd = the video-only model + a variant of the 12 frames
        GROUPS.setdefault("v_" + _b[3:-3], len(GROUPS))          # tokens (8 older + 4 recent; --dino file from 22_siglip_grid.py --which both)
        ROWS[_b] = ["v_" + _b[3:-3]] + ROWS["tsm_t10"]
    if (_b.startswith("fm_") or _b.startswith("frm_")) and _b.endswith("_kd"):   # a long frame memory, without / with the 12 frames
        _m = _b.split("_", 1)[1][:-3]
        GROUPS.setdefault("m_" + _m, len(GROUPS))
        if _b.startswith("frm_"):
            GROUPS.setdefault("v_both", len(GROUPS))
        ROWS[_b] = ["m_" + _m] + (["v_both"] if _b.startswith("frm_") else []) + ROWS["tsm_t10"]
    if _b.startswith("tx_") and _b.endswith("_kd"):               # tx_dino9_sam4_kd = the video-only model (no VLM tokens) + expert tokens
        _t = _b[3:-3].split("_")
        for _x in _t:
            GROUPS.setdefault("x_" + _x, len(GROUPS))
        ROWS[_b] = ROWS["tsm_t10"] + ["x_" + _x for _x in _t]
# hand pose: P = student gets the last 4 s of hand motion; F = teacher (oracleP) also sees hands past + next 2 s
ROWS["fuse_kdP"], ROWS["fuse_kdF"], ROWS["fuse_kdPF"] = ROWS["fuse_kd"] + ["p_past"], ROWS["fuse_kd"], ROWS["fuse_kd"] + ["p_past"]
ROWS["fuse_kdPA"] = ROWS["fuse_kdP"]          # A = + auxiliary output: forecast the next 2 s of hand motion (real target)
ROWS["tsm_kdP"], ROWS["tsm_kdF"], ROWS["tsm_kdPF"] = ROWS["tsm_kd"] + ["p_past"], ROWS["tsm_kd"], ROWS["tsm_kd"] + ["p_past"]          # + 2 tokens from the VLM's reasoning (13_reason.py thoughts)
# teachers: oracle = TSM past + real future; oracleH = the same + the TRUE past-action labels (privileged)
ROWS["oracleP"] = ROWS["oracle"] + ["p_past", "p_fut"]
TEACH = {"oracle": ("oracle", ROWS["oracle"]), "oracleH": ("oracle+hT8", ROWS["oracle"] + ["h"]),
         "oracleP": ("oracleP", ROWS["oracleP"]),   # oracleH: last 8 true labels
         "pastT": ("hlab+hT8", ROWS["hlab"] + ["h"])}   # pastT: ONLY the last 8 true past labels (no video, no future)
# history modes (row suffix): labels of the past actions used in (training, validation)
HMODE = {"hT": ("true", "true"), "hTP": ("true", "pred"), "hP": ("pred", "pred"), "hS": ("soft", "soft"),
         "hV": ("seg", "seg"), "hX": ("txtT", "txtT"), "hXP": ("txtP", "txtP")}   # hX / hXP: history as text (11_text_feats.py)       # hV = aligned video history: TSM features of each past action segment
NOISE = sorted({int(x) for x in re.findall(r"hN(\d+)", a.rows)})   # hN30 = true labels with 30% replaced at random


def hmode(hm):
    """'hS' / 'hS64' / 'hTP' ... -> (train source, val source) as 'src:length'; length = last N past actions (default 8)."""
    mt = re.fullmatch(r"(hXP|hXL)(\d*)-(\w+)", hm)         # text styles (12_text_styles.py)
    if mt:
        kind = "P" if mt.group(1) == "hXP" else "L"
        L = 1 if kind == "L" else int(mt.group(2) or 8)
        return (f"txt{kind}_{mt.group(3)}:{L}",) * 2
    mn = re.fullmatch(r"hN(\d+)(P?)(?:_(\d+))?", hm)      # hN40 = 40% noisy true labels; hN40P = same in training,
    if mn:                                                # PREDICTED labels at test (AAG+-style); _3 = last 3 steps
        L = int(mn.group(3) or 8)
        return (f"n{mn.group(1)}:{L}", f"pred:{L}" if mn.group(2) else f"n{mn.group(1)}:{L}")
    mf = re.fullmatch(r"h(TS|AS|M(\d+)S)(\d*)", hm)       # teacher forcing: TRUE past labels in training, soft at test.
    if mf:                                                # hTS = always true; hM50S = each label true with p = 50%;
        L = int(mf.group(3) or 8)                         # hAS = p falls 1 -> 0 during training (scheduled sampling)
        src = "mix100" if mf.group(1) == "TS" else "ann" if mf.group(1) == "AS" else f"mix{mf.group(2)}"
        return (f"{src}:{L}", f"soft:{L}")
    m = re.fullmatch(r"(hTP|hT|hP|hS|hV|hXP|hX)(\d*)", hm)
    L = int(m.group(2) or 8)
    return tuple(f"{src}:{L}" for src in HMODE[m.group(1)])
PSUM = sum(SIZES)                    # soft history token = recognizer probabilities (action | verb | object)
R = torch.load(a.recog) if a.recog else None
if R:
    print(f"recognizer top-1 accuracy: {R['acc']}" + (" | soft history = RE-READ labels (hprob)" if "hprob" in R["train"] else ""), flush=True)
    for s_ in ("train", "validation"):
        assert torch.equal(R[s_]["y"], Q[s_]["y"]), f"{s_}: recog and VLM banks differ"


def stats(x):
    x = x[:4000].float().reshape(-1, x.shape[-1])
    return x.mean(0), x.std(0) + 1e-3


cache = {}
TDIM = [0]                     # (PCA dim + 1) of the text-style tokens, set when --texts is loaded
HDIM = [0]                     # values per hand-pose step, set when --hands is loaded
DDIM = [0]                     # DINOv2 width, set when --dino is loaded
MDIM = [0]                     # width of a memory token (frame feature + 16 time features), set when --mem is loaded
MFREQ = torch.tensor([0.25, 0.5, 1, 2, 4, 8, 16, 32])   # moved to the GPU when --mem is loaded
MEMT = {}                      # name -> standardized table of frame features [T, D] on the GPU
DF = [0]                       # frames per clip in the --dino file (12 = 8 older + 4 recent: enables the fr_* variant rows)
EXP_DIMS = []                  # padded widths of the single-frame expert tokens (one input layer each)


def gpu_data(layer):
    """standardized tokens on the GPU for one VLM layer (TSM shared)."""
    if layer in cache:
        return cache[layer]
    li = LAYERS.index(layer)
    out = {}
    pick = lambda fr: fr[:, :, :, li] if fr.dim() == 5 else fr[:, :, li][:, :, None]   # [n, 12, cells, D]  # noqa: E731
    if not NOVLM:
        mq, sq = stats(pick(Q["train"]["frames"])[:, 8:]); ml, sl = stats(Q["train"]["last"][:, li:li + 1])
    mt, st = stats(T["train"]["recent"])
    for s in ("train", "validation"):
        if NOVLM:                                                        # placeholders, never read by the video-bank rows
            n = len(Q[s]["y"]); z = torch.zeros(n, 1, 4096, dtype=torch.half, device=dev)
            qd = {"q_hist": z, "q_rec": z, "q_hist_m": torch.ones(n, 1, dtype=torch.bool, device=dev), "q_last": z}
        else:
            fr = ((pick(Q[s]["frames"]).float() - mq) / sq).half()
            n, _, c, d = fr.shape                                        # c = grid cells per frame (1 = mean)
            qd = {"q_hist": fr[:, :8].reshape(n, 8 * c, d).to(dev), "q_rec": fr[:, 8:].reshape(n, 4 * c, d).to(dev),
                  "q_hist_m": Q[s]["mask"][:, :8].repeat_interleave(c, 1).to(dev),
                  "q_last": ((Q[s]["last"][:, li:li + 1].float() - ml) / sl).half().to(dev)}
        out[s] = {**qd,
                  "t_hist": ((T[s]["hist"].float() - mt) / st).half().to(dev), "t_hist_m": T[s]["hist_mask"].to(dev),
                  "t_rec": ((T[s]["recent"].float() - mt) / st).half().to(dev),
                  "t_fut": ((T[s]["fut"][:, :NFUT].float() - mt) / st).half().to(dev), "y": Q[s]["y"].to(dev)}
        if R:
            H = R[s]["hist"]; ok = H >= 0
            pad = torch.tensor(SIZES)
            for src, lab in (("true", R[s]["y"]), ("pred", R[s]["pred"])):
                v = lab[H.clamp(min=0)]                                     # [n, K, 3]
                out[s]["h_" + src] = torch.where(ok[..., None], v, pad).to(dev)
            out[s]["h_idx"] = H.to(dev)
            if "seg" in R[s] and R[s]["seg"].shape[-1] == VD:         # TSM segment features (+hV rows): only with a TSM video bank
                out[s]["seg"] = ((R[s]["seg"].float() - mt) / st).half().to(dev)
            g = torch.Generator().manual_seed(123 + (s == "validation"))
            for p in NOISE:      # replace p% of the history slots by a random TRAIN segment's (action, verb, object)
                v = R[s]["y"][H.clamp(min=0)]
                rnd = R["train"]["y"][torch.randint(len(R["train"]["y"]), H.shape, generator=g)]
                flip = torch.rand(H.shape, generator=g) < p / 100
                v = torch.where(flip[..., None], rnd, v)
                out[s][f"h_n{p}"] = torch.where(ok[..., None], v, pad).to(dev)
            if "prob" in R[s]:
                out[s]["prob"] = R[s]["prob"].to(dev)                          # [n, PSUM], gathered per batch
            if "hprob" in R[s]:                                              # 06_recog.py --reread: the last 8 past actions as
                out[s]["hprob"] = R[s]["hprob"].to(dev)                      # relabelled at THIS segment's cut, [n, 8, PSUM]
            m_ = ok.clone(); m_[:, -1] = True                               # last slot always on ("no history" token)
            out[s]["h_m"] = m_.to(dev)
    if a.text:
        TX = torch.load(a.text)
        for s in ("train", "validation"):
            for src, k in (("txtT", "true"), ("txtP", "pred")):
                x = TX[s][k].float(); x = torch.cat([x, torch.ones_like(x[..., :1])], -1)   # 4097-d: marks text tokens
                out[s]["txt_" + src] = x.half().to(dev)
            out[s]["txt_m"] = TX[s]["mask"].to(dev)
    if a.gen_fut:
        GF = torch.load(a.gen_fut)["validation"]
        assert torch.equal(GF["y"], Q["validation"]["y"]), "imagined futures and VLM bank differ"
        for k in [k for k in GF if k != "y"]:
            out["validation"]["gf_" + k] = ((GF[k].float() - mt) / st).half().to(dev)       # [n, K, 8, 2048], standardized like t_fut
            print(f"imagined futures {k}: {tuple(GF[k].shape)}", flush=True)
    for spec in [x for x in a.experts.split(",") if x]:
        ename, epath = spec.split("=")
        EB = torch.load(epath)
        for k in [k for k in EB["train"] if re.fullmatch(r"g\d+", k)]:
            gname = f"x_{ename}{k[1:]}"
            if gname not in GROUPS:
                continue
            me, se = stats(EB["train"][k])
            D0 = EB["train"][k].shape[-1]
            used = {4096, 2048, 4097, 4098, PSUM, HDIM[0], TDIM[0], DDIM[0], *EXP_DIMS}
            W = D0 + 1
            while W in used:
                W += 1
            EXP_DIMS.append(W)
            for s in ("train", "validation"):
                assert torch.equal(EB[s]["y"], Q[s]["y"]), f"{s}: expert {ename} and VLM banks differ"
                x = (EB[s][k].float() - me) / se
                x = torch.cat([x, torch.ones(*x.shape[:-1], W - D0)], -1)       # marker columns -> unique width per group
                out[s][gname] = x.half().to(dev)
            print(f"expert tokens {gname}: {tuple(EB['train'][k].shape[1:])} -> width {W}", flush=True)
    if a.dino:
        DB = torch.load(a.dino)
        DDIM[0] = DB["train"]["rec"].shape[-1]
        assert DDIM[0] not in (4096, 2048, PSUM, HDIM[0], TDIM[0]), "DINO width clashes with another token type"
        md, sd = stats(DB["train"]["rec"])
        for s in ("train", "validation"):
            assert torch.equal(DB[s]["y"], Q[s]["y"]), f"{s}: DINO and VLM banks differ"
            n = len(DB[s]["y"])
            out[s]["d_rec"] = ((DB[s]["rec"].float() - md) / sd).half().reshape(n, -1, DDIM[0]).to(dev)
            DF[0] = DB[s]["rec"].shape[1]
            if DF[0] == 12:                                        # what the fr_* variants need besides the tokens themselves
                mc, sc = stats(DB["train"]["rec_cls"])
                out[s]["d_cls"] = ((DB[s]["rec_cls"].float() - mc) / sc).half().to(dev)                    # one pooled token per frame
                out[s]["v_miss"] = (DB[s]["rec"][:, :8].float().abs().sum((2, 3)) == 0).to(dev)           # older frame before the video start
                gen = torch.Generator().manual_seed(0)
                out[s]["v_perm"] = torch.randperm(n, generator=gen).to(dev)                                # another clip, for 'mis'
                out[s]["v_order"] = torch.rand(n, 12, generator=gen).argsort(1).to(dev)                    # a fixed random frame order per clip, for 'shuf'
        if DF[0] == 12:
            print(f"12-frame tokens loaded: {tuple(DB['train']['rec'].shape)}; older frames missing (before the video start): "
                  f"{out['validation']['v_miss'].float().mean():.2f} of validation slots", flush=True)
    if a.mem:
        global MFREQ
        MFREQ = MFREQ.to(dev)
        for spec in a.mem.split(","):
            mname, mpath = spec.split("=")
            MB = torch.load(mpath)
            tb = MB["table"].float(); mm, ms = tb.mean(0, keepdim=True), tb.std(0, keepdim=True).clamp(min=1e-4)
            MEMT[mname] = ((tb - mm) / ms).half().to(dev); MDIM[0] = tb.shape[1] + 16
            for s in ("train", "validation"):
                assert torch.equal(MB[s]["y"], Q[s]["y"]), f"{s}: memory {mname} and the video bank differ"
                out[s]["m_" + mname + "_idx"] = MB[s]["idx"].to(dev); out[s]["m_" + mname + "_ago"] = MB[s]["ago"].to(dev)
            print(f"frame memory {mname}: {MB['train']['idx'].shape[1]} slots, {(MB['validation']['idx'] >= 0).float().sum(1).mean():.1f} frames per "
                  f"validation clip, oldest {MB['validation']['ago'].max(1).values.median():.0f} s before the cut (median)", flush=True)
            del MB, tb
    if a.hands:
        HB = torch.load(a.hands)
        HDIM[0] = HB["train"]["past"].shape[-1]
        for s in ("train", "validation"):
            assert len(HB[s]["past"]) == len(Q[s]["y"]), f"{s}: hand bank and VLM bank differ"
            out[s]["p_past"], out[s]["p_fut"] = HB[s]["past"].to(dev), HB[s]["fut"].to(dev)
    if a.thoughts:
        for s in ("train", "validation"):
            th = torch.zeros(len(Q[s]["y"]), 2, 4098, dtype=torch.float16)
            for pth in glob.glob(os.path.join(a.thoughts, f"{s}_*.pt")):
                c = torch.load(pth)
                x = c["feats"].float(); x = torch.cat([x, torch.ones_like(x[..., :2])], -1)      # 4098-d marks thought tokens
                th[torch.tensor(c["ids"])] = x.half()
            out[s]["th"] = th.to(dev)
            print(f"thought tokens {s}: {int((th[:, 0, -1] > 0).sum())} segments", flush=True)
    for item in [x for x in a.texts.split(",") if x]:
        st, path = item.split("=")
        TS = torch.load(path)
        for s in ("train", "validation"):
            for k, key in (("pred", "P"), ("last", "L")):
                x = TS[s][k].float(); x = torch.cat([x, torch.ones_like(x[..., :1])], -1)    # (dim+1)-d marks style text
                out[s][f"txt{key}_{st}"] = x.half().to(dev)
            out[s][f"txtm_{st}"] = TS[s]["mask"].to(dev)
        TDIM[0] = TS["train"]["pred"].shape[-1] + 1
    cache.clear(); cache[layer] = out
    return out


def vtokens(D, v, idx):
    """a variant of the 12 SigLIP 2 frames of each clip (frames 0-7 = older, -60 ... -7.5 s; 8-11 = recent, -1.5 ... 0 s; 9 cells each):
    both = all 12 | old = the 8 older | rec = the 4 recent | near = 4 nearest older + recent | far = 4 farthest older + recent
    mis = the older frames of ANOTHER clip + the clip's own recent frames (control)
    shuf = the 12 frames in a fixed random order per clip | cls = one pooled token per frame (no spatial grid)
    diff = per cell, last frame (0 s) minus each older frame (0 where the older frame does not exist) | diffrec = diff + the recent frames"""
    B = len(idx); x = D["d_rec"][idx]; W = x.shape[-1]
    assert DF[0] == 12, "fr_* rows need a 12-frame --dino file (22_siglip_grid.py --which both)"
    x = x.view(B, 12, -1, W)
    if v == "cls":
        return D["d_cls"][idx]
    if v == "old":
        x = x[:, :8]
    elif v == "rec":
        x = x[:, 8:]
    elif v == "near":
        x = x[:, 4:]
    elif v == "far":
        x = torch.cat([x[:, :4], x[:, 8:]], 1)
    elif v == "mis":
        x = torch.cat([D["d_rec"][D["v_perm"][idx]].view(B, 12, -1, W)[:, :8], x[:, 8:]], 1)
    elif v == "shuf":
        x = x.gather(1, D["v_order"][idx][:, :, None, None].expand(-1, -1, x.shape[2], W))
    elif v in ("diff", "diffrec"):
        d = (x[:, 11:12] - x[:, :8]) * (~D["v_miss"][idx])[:, :, None, None]
        x = d if v == "diff" else torch.cat([d, x[:, 8:]], 1)
    else:
        assert v == "both", f"unknown frame variant {v}"
    return x.reshape(B, -1, W)


def tokens(D, groups, idx, hsrc="true:8"):
    xs, ms, kinds, posi = [], [], [], []
    for g in groups:
        if g.startswith("m_"):                                     # long frame memory: one token per past frame + how long ago it was
            mi = D[g + "_idx"][idx]; ag = D[g + "_ago"][idx]; n = mi.shape[1]
            ph = torch.log1p(ag)[..., None] * MFREQ                # how long ago, as 16 sin / cos features of log-seconds
            x = torch.cat([MEMT[g[2:]][mi.clamp(min=0)], ph.sin().half(), ph.cos().half()], -1) * (mi >= 0)[..., None]
            xs.append(x); ms.append(mi >= 0)
            kinds.append(torch.full((n,), GROUPS[g], device=dev)); posi.append(torch.arange(n, device=dev))   # slot (oldest first)
            continue
        if g.startswith("v_"):
            x = vtokens(D, g[2:], idx); n = x.shape[1]
            xs.append(x); ms.append(torch.ones(len(idx), n, dtype=torch.bool, device=dev))
            kinds.append(torch.full((n,), GROUPS[g], device=dev)); posi.append(torch.arange(n, device=dev))
            continue
        if g == "th":
            x = D["th"][idx]; n = x.shape[1]
            xs.append(x); ms.append(torch.ones(len(idx), n, dtype=torch.bool, device=dev))
            kinds.append(torch.full((n,), GROUPS[g], device=dev)); posi.append(torch.arange(n, device=dev))
            continue
        if g == "h":
            src, L = hsrc.split(":"); L = int(L)
            if src.startswith("txt") and "_" in src:               # text styles
                x = D[src][idx][:, -L:]
                m = D["txtm_" + src.split("_", 1)[1]][idx][:, -L:] if src.startswith("txtP") else \
                    torch.ones(len(idx), 1, dtype=torch.bool, device=dev)
                n = x.shape[1]; xs.append(x); ms.append(m)
                kinds.append(torch.full((n,), GROUPS[g], device=dev)); posi.append(torch.arange(n, device=dev))
                continue
            if src.startswith("txt"):
                x, m = D["txt_" + src][idx][:, -L:], D["txt_m"][idx][:, -L:]
                n = x.shape[1]; xs.append(x); ms.append(m)
                kinds.append(torch.full((n,), GROUPS[g], device=dev)); posi.append(torch.arange(n, device=dev))
                continue
            if src.startswith("mix") or src == "ann":           # each past action = its TRUE label (one-hot) with probability
                H = D["h_idx"][idx][:, -L:]; ok = H >= 0        # p, else the recognizer's probabilities; same input layer
                soft = D["prob"][H.clamp(min=0)].float() * ok[..., None]
                lab = D["h_true"][idx][:, -L:]                  # [B, L, 3]; missing slots hold the pad id -> all-zero rows
                hard = torch.cat([F.one_hot(lab[..., j], n + 1)[..., :n] for j, n in enumerate(SIZES)], -1).float()
                p = TFP[0] if src == "ann" else int(src[3:]) / 100
                x = torch.where((torch.rand(H.shape, device=dev) < p)[..., None], hard, soft)
            elif src in ("soft", "seg"):
                H = D["h_idx"][idx][:, -L:]
                if src == "soft" and "hprob" in D:                 # re-read history: labels as read at this segment's cut
                    assert L <= D["hprob"].shape[1], "the re-read file holds 8 history slots"
                    x = D["hprob"][idx][:, -L:] * (H >= 0)[..., None]
                else:
                    x = D["prob" if src == "soft" else "seg"][H.clamp(min=0)] * (H >= 0)[..., None]
            else:
                x = D["h_" + src][idx][:, -L:]
            m = D["h_m"][idx][:, -L:]
        else:
            g, _, keep = g.partition(":")                      # "t_hist:5" = only the 5 most recent history windows
            if keep and a.hist_keep >= 0:
                keep = str(a.hist_keep) if a.hist_keep else ""
            x = D[g][idx]
            m = D[g + "_m"][idx] if g + "_m" in D else torch.ones(len(idx), x.shape[1], dtype=torch.bool, device=dev)
            N = x.shape[1]
            if keep:
                x, m = x[:, -int(keep):], m[:, -int(keep):]
            n = x.shape[1]
            xs.append(x); ms.append(m)                           # positions keep their place in the full window
            kinds.append(torch.full((n,), GROUPS[g], device=dev)); posi.append(torch.arange(N - n, N, device=dev))
            continue
        n = x.shape[1]
        xs.append(x)
        ms.append(m)
        kinds.append(torch.full((n,), GROUPS[g], device=dev)); posi.append(torch.arange(n, device=dev))
    return xs, torch.cat(ms, 1), torch.cat(kinds), torch.cat(posi)


class Probe(nn.Module):
    def __init__(self, aux=False, corr=False, comp=False):
        super().__init__()
        d = a.d
        self.inq = nn.Sequential(nn.LayerNorm(4096), nn.Linear(4096, d))
        self.int = nn.Sequential(nn.LayerNorm(VD), nn.Linear(VD, d))        # video tokens: TSM (2048-d) or V-JEPA 2 (1024-d)
        self.hemb = nn.ModuleList(nn.Embedding(n + 1, d) for n in SIZES)
        self.intx = nn.Sequential(nn.LayerNorm(4096), nn.Linear(4096, d))                # history as text (VLM language states)
        self.inth = nn.Sequential(nn.LayerNorm(4096), nn.Linear(4096, d))                # reasoning (thought) tokens
        self.inexp = nn.ModuleDict({f"w{w}": nn.Sequential(nn.LayerNorm(w), nn.Linear(w, d)) for w in EXP_DIMS})   # single-frame experts
        self.indino = nn.Sequential(nn.LayerNorm(DDIM[0]), nn.Linear(DDIM[0], d)) if DDIM[0] else None   # DINOv2 tokens
        self.inhand = nn.Sequential(nn.LayerNorm(HDIM[0]), nn.Linear(HDIM[0], d)) if HDIM[0] else None   # hand-pose tokens
        self.aux = aux
        if aux:                                                                          # hand forecasting: 4th query
            self.qa = nn.Parameter(torch.randn(1, 1, d) * 0.02); self.outa = nn.Linear(d, 8 * HDIM[0])
        self.intx2 = nn.Sequential(nn.LayerNorm(TDIM[0] - 1), nn.Linear(TDIM[0] - 1, d)) if TDIM[0] else None   # text styles (PCA)          # past action / verb / object labels
        self.kind = nn.Embedding(len(GROUPS), d); self.pos = nn.Embedding(512, d)
        layer = nn.TransformerEncoderLayer(d, 8, 4 * d, a.drop, batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, a.blocks)
        self.norm = nn.LayerNorm(d)
        self.q = nn.Parameter(torch.randn(1, 3, d) * 0.02)
        self.xattn = nn.MultiheadAttention(d, 8, dropout=a.drop, batch_first=True)
        self.qnorm = nn.LayerNorm(d)
        self.drop = nn.Dropout(a.drop)
        self.outs = nn.ModuleList(nn.Linear(d, n) for n in SIZES)
        self.comp = comp                 # created last, so the other layers start exactly as in the plain rows
        if corr:                         # history correction: the true label of each past action, from its token's state
            self.hc = nn.ModuleList(nn.Linear(d, n) for n in SIZES)
        if comp:
            self.cs = nn.Parameter(torch.ones(()))
        self.inmem = nn.Sequential(nn.LayerNorm(MDIM[0]), nn.Linear(MDIM[0], d)) if MDIM[0] else None   # frame-memory tokens (own projection; created last)

    def embed(self, x):
        if MDIM[0] and x.dtype != torch.long and x.shape[-1] == MDIM[0]:
            return self.inmem(x.float())
        if x.dtype == torch.long:                                       # hard labels
            return sum(e(x[..., j]) for j, e in enumerate(self.hemb))
        if x.shape[-1] in EXP_DIMS:
            return self.inexp[f"w{x.shape[-1]}"](x.float())
        if DDIM[0] and x.shape[-1] == DDIM[0]:
            return self.indino(x.float())
        if HDIM[0] and x.shape[-1] == HDIM[0]:
            return self.inhand(x.float())
        if x.shape[-1] == 4098:
            return self.inth(x[..., :4096].float())
        if TDIM[0] and x.shape[-1] == TDIM[0]:
            return self.intx2(x[..., :-1].float())
        if x.shape[-1] == 4097:
            return self.intx(x[..., :4096].float())
        if x.shape[-1] == PSUM:                                         # soft labels: expected label embedding
            parts = x.float().split(SIZES, -1)
            return sum(p @ e.weight[:n] for p, e, n in zip(parts, self.hemb, SIZES))
        return (self.inq if x.shape[-1] == 4096 else self.int)(x.float())

    def forward(self, xs, mask, kinds, posi, want_aux=False, want_tok=False):
        h = torch.cat([self.embed(x) for x in xs], 1)
        h = h + self.kind(kinds) + self.pos(posi)
        pad = ~mask
        h = self.norm(self.blocks(h, src_key_padding_mask=pad))
        qs = self.q.expand(len(h), -1, -1)
        if self.aux:
            qs = torch.cat([qs, self.qa.expand(len(h), -1, -1)], 1)
        q, _ = self.xattn(qs, h, h, key_padding_mask=pad)
        q = self.drop(self.qnorm(q))
        outs = [self.outs[j](q[:, j]) for j in range(3)]
        if self.comp:                    # label-aware: an action's score also gets its verb's and its object's scores
            outs[0] = outs[0] + self.cs * (outs[1][:, A2V] + outs[2][:, A2O]) * AMAP
        if want_tok:
            return outs, h
        if want_aux:
            return outs, self.outa(q[:, 3]).view(len(h), 8, HDIM[0])
        return outs


def focal(lg, y):
    lp = F.log_softmax(lg.float(), -1).gather(1, y[:, None]).squeeze(1)
    return (-(1 - lp.exp()) ** a.gamma * lp).mean()


def kd_loss(s, t):
    return sum(F.kl_div(F.log_softmax(s[j] / a.T, -1), F.softmax(t[j] / a.T, -1), reduction="batchmean")
               for j in range(3)) * a.T ** 2


def cm_recall(lg, y):
    hit = (lg.topk(min(5, lg.shape[-1]), -1).indices == y[:, None]).any(-1)
    per = collections.defaultdict(list)
    for c, h in zip(y.tolist(), hit.tolist()):
        per[c].append(h)
    return 100 * sum(sum(v) / len(v) for v in per.values()) / len(per)


def scores(lg, y):
    """class-mean top-5 recall (official metric) + plain top-1 / top-5 accuracy, for action / verb / noun."""
    r = {"action": cm_recall(lg[0], y[:, 0]), "verb": cm_recall(lg[1], y[:, 1]), "noun": cm_recall(lg[2], y[:, 2])}
    for j, k in enumerate(("action", "verb", "noun")):
        top = lg[j].topk(min(5, lg[j].shape[-1]), -1).indices
        r[f"{k}_top1"] = 100 * (top[:, 0] == y[:, j]).float().mean().item()
        r[f"{k}_top5"] = 100 * (top == y[:, j, None]).any(-1).float().mean().item()
    return r


@torch.no_grad()
def predict(m, D, groups, idx=None, hsrc="true:8"):
    m.eval()
    idx = torch.arange(len(D["y"]), device=dev) if idx is None else idx
    outs = [[], [], []]
    for s in range(0, len(idx), 512):
        for j, o in enumerate(m(*tokens(D, groups, idx[s:s + 512], hsrc))):
            outs[j].append(o.float())
    return [torch.cat(o) for o in outs]


def plackett_luce(logits, idx):
    """log-prob of ordered picks idx [B, G, k] (without replacement) under softmax(logits [B, C])."""
    B, G, k = idx.shape
    l = logits[:, None, :].expand(B, G, -1)
    taken = torch.zeros_like(l, dtype=torch.bool)
    lp = 0
    for j in range(k):
        c = idx[..., j]
        lp = lp + l.gather(-1, c[..., None]).squeeze(-1) - l.masked_fill(taken, float("-inf")).logsumexp(-1)
        taken = taken.scatter(-1, c[..., None], True)
    return lp


def grpo(m, D, groups, htr, fi, ho, teacher, variant, seed):
    """GRPO on the probe's ACTION head: sample G top-5 lists per segment (Gumbel top-k), reward each, advantage =
    reward standardized within its group; loss = -A * log PL(list) + beta * KL(policy || start), plus the usual focal
    loss on verb / object so those heads do not drift. Epoch kept by held-out mean recall (epoch 0 = start)."""
    torch.manual_seed(1000 + seed)
    ref = copy.deepcopy(m).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=a.rl_lr, weight_decay=0.0)
    ytr = D["train"]["y"]
    w = (CNT_A.clamp(min=1) ** -a.rl_alpha); w = w / w[ytr[fi, 0]].mean()          # mean weight 1 over training segments
    h0 = scores(predict(m, D["train"], groups, ho, htr), ytr[ho]); best = ((h0["verb"] + h0["noun"] + h0["action"]) / 3, copy.deepcopy(m.state_dict()), 0)
    for ep in range(a.rl_epochs):
        m.train(); stats = []
        for b in fi[torch.randperm(len(fi), device=dev)].split(a.bs):
            lg = m(*tokens(D["train"], groups, b, htr))
            la = lg[0].float()
            gum = -torch.log(-torch.log(torch.rand(len(b), a.rl_G, la.shape[-1], device=dev).clamp(1e-9, 1 - 1e-9)))
            idx = (la.detach()[:, None, :] + gum).topk(5, -1).indices                     # [B, G, 5]
            y = ytr[b]
            hit = (idx == y[:, None, None, 0]).any(-1).float()
            r = hit.clone()
            if variant in ("bal", "sbal", "tbal"):
                r = r * w[y[:, 0]][:, None]
            if variant == "sbal":
                vh = (A2V[idx] == y[:, None, None, 1]).any(-1).float(); oh = (A2O[idx] == y[:, None, None, 2]).any(-1).float()
                r = r + w[y[:, 0]][:, None] * 0.25 * (vh + oh) * (1 - hit)
            if variant == "tbal":
                with torch.no_grad():
                    tp = teacher[0](*tokens(D["train"], teacher[1], b, teacher[2]))[0].float().softmax(-1)
                r = r + tp[:, None, :].expand(-1, a.rl_G, -1).gather(-1, idx).sum(-1)
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
            lp = plackett_luce(la, idx)
            with torch.no_grad():
                lr_ = ref(*tokens(D["train"], groups, b, htr))[0].float().log_softmax(-1)
            ls = la.log_softmax(-1)
            kl = (ls.exp() * (ls - lr_)).sum(-1).mean()
            loss = -(adv * lp).mean() + a.rl_beta * kl + focal(lg[1], y[:, 1]) + focal(lg[2], y[:, 2])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            stats.append((r.mean().item(), hit.mean().item(), kl.item()))
        h = scores(predict(m, D["train"], groups, ho, htr), ytr[ho]); sel = (h["verb"] + h["noun"] + h["action"]) / 3
        rm, hm_, km = (sum(x[i] for x in stats) / len(stats) for i in range(3))
        print(f"    [GRPO {variant} seed {seed}] epoch {ep + 1}  reward {rm:.3f}  hit {hm_:.3f}  KL {km:.4f}  held-out mean recall {sel:5.1f}"
              f"{' *' if sel > best[0] else ''}", flush=True)
        if sel > best[0]:
            best = (sel, copy.deepcopy(m.state_dict()), ep + 1)
    m.load_state_dict(best[1])
    return best[2]


def hand_forecast_loss(pred, target):
    """MSE on the next 2 s of hand motion, only where a hand is present (last value of each hand's block)."""
    t = target.float().view(len(target), 8, 2, HDIM[0] // 2); p = pred.view_as(t)
    w = t[..., -1:]                                        # present flag per step and hand
    return (((p - t) ** 2) * w).sum() / (w.sum() * t.shape[-1]).clamp(min=1)


def train(name, base, D, seed, fi, ho, teacher=None, rlv="", teacher2=None):
    torch.manual_seed(seed)
    full = name.split("#")[0]                                 # the row without its GRPO reward
    base, _, hm = base.partition("+")
    corr = bool(re.fullmatch(r"hS\d*c", hm))                  # +hSc: soft history + correction loss
    hm = hm[:-1] if corr else hm
    use_aux = base.endswith("PA")
    groups = ROWS[base] + (["h"] if hm else [])
    htr, hte = hmode(hm) if hm else ("true:8", "true:8")
    hsel = hte if htr.startswith(("mix", "ann")) else htr     # teacher-forcing rows: epoch picked under the TEST-time history
    m = Probe(aux=use_aux, corr=corr, comp=base.startswith("fusec_")).to(dev)
    nb = math.ceil(len(fi) / a.bs)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * nb, pct_start=0.1)
    best = (-1.0, None, 0)
    reuse = bool(rlv) and (full, seed) in SUP                 # GRPO row: start from its base row's trained weights
    if reuse:
        best = (0.0,) + SUP[(full, seed)]
    for ep in range(0 if reuse else a.epochs):
        m.train()
        perm = fi[torch.randperm(len(fi), device=dev)]
        for s in range(0, len(perm), a.bs):
            b = perm[s:s + a.bs]
            if htr.startswith("ann"):                             # scheduled sampling: P(true past label) falls 1 -> 0
                TFP[0] = max(0.0, 1.0 - (ep * nb + s // a.bs) / max(1.0, a.tf_end * a.epochs * nb))
            tk = tokens(D["train"], groups, b, htr)
            if MDROP.get(base):                                   # modality dropout: hide all TSM tokens of some examples
                xs_, msk_, kinds_, posi_ = tk
                tsm_ = (kinds_ == GROUPS["t_hist"]) | (kinds_ == GROUPS["t_rec"])
                hide = torch.rand(len(b), device=dev) < MDROP[base]
                tk = (xs_, msk_ & ~(hide[:, None] & tsm_[None, :]), kinds_, posi_)
            if corr:
                lg, htok = m(*tk, want_tok=True)
            elif use_aux:
                lg, fc = m(*tk, want_aux=True)
            else:
                lg = m(*tk)
            loss = sum(focal(lg[j], D["train"]["y"][b, j]) for j in range(3))
            if corr:                                              # each history token also predicts the TRUE label of its past action
                Lc = int(htr.split(":")[1])
                okc = D["train"]["h_idx"][b][:, -Lc:] >= 0
                if okc.any():
                    hv = htok[:, tk[2] == GROUPS["h"]][okc]
                    labc = D["train"]["h_true"][b][:, -Lc:][okc]
                    loss = loss + a.lam_corr * sum(F.cross_entropy(m.hc[j](hv).float(), labc[:, j]) for j in range(3))
            if use_aux:
                loss = loss + a.lam_hand * hand_forecast_loss(fc, D["train"]["p_fut"][b])
            if teacher is not None:
                with torch.no_grad():
                    teacher[0].eval(); t = teacher[0](*tokens(D["train"], teacher[1], b, teacher[2]))
                if teacher2 is None:
                    loss = loss + a.lam_kd * kd_loss(lg, t)
                else:                                             # two privileged teachers, same total distillation weight
                    with torch.no_grad():
                        teacher2[0].eval(); t2 = teacher2[0](*tokens(D["train"], teacher2[1], b, teacher2[2]))
                    loss = loss + a.lam_kd * (a.kd_future * kd_loss(lg, t) + (1 - a.kd_future) * kd_loss(lg, t2))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        h = scores(predict(m, D["train"], groups, ho, hsel), D["train"]["y"][ho])
        sel = (h["verb"] + h["noun"] + h["action"]) / 3
        if sel > best[0]:
            best = (sel, copy.deepcopy(m.state_dict()), ep + 1)
        if a.every and ((ep + 1) % a.every == 0 or ep == 0):
            v = scores(predict(m, D["validation"], groups, hsrc=hte), D["validation"]["y"])
            print(f"  [{name} seed {seed}] epoch {ep + 1:3d}  held-out mean recall {sel:5.1f}{' *' if best[2] == ep + 1 else '  '}"
                  f"  val verb {v['verb']:5.1f}  object {v['noun']:5.1f}  action {v['action']:4.1f}", flush=True)
    m.load_state_dict(best[1])
    if not rlv and full in RLBASES:
        SUP[(full, seed)] = (best[1], best[2])
    rl_ep = grpo(m, D, groups, htr, fi, ho, teacher, rlv, seed) if rlv else None
    if rlv:
        print(f"    [GRPO {rlv} seed {seed}] kept RL epoch {rl_ep} (0 = the supervised model){' | started from the base row' if reuse else ''}", flush=True)
    if corr:                                                  # are the corrected past labels better than the recognizer's?
        with torch.no_grad():
            m.eval(); Dv = D["validation"]; Lc = int(hte.split(":")[1]); c_ = torch.zeros(2, 3, device=dev); n_ = 0
            for s in range(0, len(Dv["y"]), 512):
                iv = torch.arange(s, min(s + 512, len(Dv["y"])), device=dev)
                okc = Dv["h_idx"][iv][:, -Lc:] >= 0
                if not okc.any():
                    continue
                tkv = tokens(Dv, groups, iv, hte)
                hv = m(*tkv, want_tok=True)[1][:, tkv[2] == GROUPS["h"]][okc]
                labc, recc = Dv["h_true"][iv][:, -Lc:][okc], Dv["h_pred"][iv][:, -Lc:][okc]
                for j in range(3):
                    c_[0, j] += (recc[:, j] == labc[:, j]).sum(); c_[1, j] += (m.hc[j](hv).argmax(-1) == labc[:, j]).sum()
                n_ += len(labc)
            c_ = (100 * c_ / max(n_, 1)).tolist()
            print(f"  [corr] {name} seed {seed}: top-1 of the past-action labels on validation, recognizer -> corrected: action "
                  f"{c_[0][0]:.1f} -> {c_[1][0]:.1f} | verb {c_[0][1]:.1f} -> {c_[1][1]:.1f} | object {c_[0][2]:.1f} -> {c_[1][2]:.1f}", flush=True)
    lg = predict(m, D["validation"], groups, hsrc=hte)
    VAL[name] = [F.log_softmax(o, -1).half() for o in lg]                 # kept for late fusion
    HO[name] = [F.log_softmax(o, -1).half() for o in predict(m, D["train"], groups, ho, hte)]
    r = scores(lg, D["validation"]["y"]); r["epoch"] = best[2]
    hh = scores([x.float() for x in HO[name]], D["train"]["y"][ho])     # same model on held-out TRAIN segments
    print(f"  [gap] {name} seed {seed}: held-out train action {hh['action']:4.1f} verb {hh['verb']:4.1f} object {hh['noun']:4.1f}"
          f" | validation action {r['action']:4.1f} verb {r['verb']:4.1f} object {r['noun']:4.1f}", flush=True)
    return r, m


rows = a.rows.split(",")
FUSE = [f.split("|") for f in a.fuse.split(",") if f]
TAUS = [float(t) for t in a.la.split(",") if t]
HO = {}
_cnt = [torch.bincount(Q["train"]["y"][:, j], minlength=n).float() + 1 for j, n in enumerate(SIZES)]
LOGP = [(c / c.sum()).log().to(dev) for c in _cnt]                         # log class priors (train)
CNT_A = torch.bincount(Q["train"]["y"][:, 0], minlength=SIZES[0]).float().to(dev)      # action counts (GRPO class weights)
_yall = torch.cat([Q["train"]["y"], Q["validation"]["y"]])
A2V = torch.zeros(SIZES[0], dtype=torch.long); A2O = torch.zeros(SIZES[0], dtype=torch.long)
A2V[_yall[:, 0]], A2O[_yall[:, 0]] = _yall[:, 1], _yall[:, 2]
A2V, A2O = A2V.to(dev), A2O.to(dev)                                            # action -> verb / object (structured reward)
AMAP = torch.zeros(SIZES[0]); AMAP[_yall[:, 0]] = 1.0; AMAP = AMAP.to(dev)     # 1 = action id that occurs in the label lists
TFP = [1.0]                    # +hAS rows: current probability that a past label is the TRUE one (training only)
SUP = {}                       # (row, seed) -> (supervised weights, epoch), reused by that row's GRPO variants (row#reward)
RLBASES = {r_.split("#")[0] for r_ in rows if "#" in r_}


def logit_adjust(val_lp, ho_lp, y_ho, y_val):
    """post-hoc logit adjustment: score - tau * log prior; tau picked on the held-out TRAIN split (mean recall)."""
    best = None
    for t in TAUS:
        h = scores([ho_lp[j].float() - t * LOGP[j] for j in range(3)], y_ho)
        sel = (h["verb"] + h["noun"] + h["action"]) / 3
        if best is None or sel > best[0]:
            best = (sel, t)
    r = scores([val_lp[j].float() - best[1] * LOGP[j] for j in range(3)], y_val); r["tau"] = best[1]
    return r


CURVES = collections.defaultdict(lambda: collections.defaultdict(list))   # name -> tau -> [scores per seed]


def curve(name, val_lp, y_val):
    for t in TAUS:
        CURVES[name][t].append(scores([val_lp[j].float() - t * LOGP[j] for j in range(3)], y_val))
res = collections.defaultdict(list)
VAL, TIMES, t_start = {}, {}, time.time()
IMAG = []                      # oracle@<name> rows (imagined futures)


def imagine_eval(tm, D, seed):
    """the trained oracle reads each imagined future instead of the real one; probabilities averaged over samples."""
    Dv0 = D["validation"]
    for gname in sorted(k[3:] for k in Dv0 if k.startswith("gf_")):
        G = Dv0["gf_" + gname]; acc = None
        for k in range(G.shape[1]):
            Dv = dict(Dv0); Dv["t_fut"] = G[:, k]
            lp = [F.log_softmax(o, -1) for o in predict(tm, Dv, ROWS["oracle"])]
            acc = lp if acc is None else [torch.logaddexp(x, y) for x, y in zip(acc, lp)]
        lp = [x - math.log(G.shape[1]) for x in acc]
        nm = f"oracle@{gname}"; VAL[nm] = [x.half() for x in lp]
        if nm not in IMAG:
            IMAG.append(nm)
        r = scores(lp, Dv0["y"]); res[nm].append(r)
        print(f"{nm:12s} seed {seed}: verb {r['verb']:5.1f}  object {r['noun']:5.1f}  action {r['action']:4.1f}"
              f"  top-1 {r['action_top1']:4.1f}  top-5 acc {r['action_top5']:4.1f}  ({G.shape[1]} imagined futures)", flush=True)
        if a.curve:
            curve(nm, VAL[nm], Dv0["y"])
        if a.save_val:
            os.makedirs(a.save_val, exist_ok=True)
            torch.save([x.cpu() for x in VAL[nm]], os.path.join(a.save_val, f"{nm}_seed{seed - a.seed0}.pt"))
def _teacher_of(r_):
    """teachers of a row: [] | [oracle] | [oracleH] | [oracleP] | [oracle, pastT] (_kdB = future teacher + true-past teacher)."""
    b = r_.split("@")[0].split("#")[0].split("+")[0]
    if b.endswith("_kdB"):
        return ["oracle", "pastT"]
    if not b.endswith(("_kd", "_kdH", "_kdP", "_kdF", "_kdPF", "_kdPA")):
        return []
    return ["oracleH" if b.endswith("_kdH") else "oracleP" if b.endswith(("_kdF", "_kdPF")) else "oracle"]


JOBS = rows + sorted({t for r_ in rows for t in _teacher_of(r_)})


def eta(seed, done_names):
    """minutes left: known per-row times (from seed 0), mean time for rows not seen yet."""
    known = list(TIMES.values()); avg = sum(known) / len(known) if known else 0
    left = [n for n in JOBS if n not in done_names] + JOBS * (a.seeds - (seed - a.seed0) - 1)
    m = sum(TIMES.get(n, avg) for n in left) / 60
    fin = time.strftime("%H:%M UTC", time.gmtime(time.time() + m * 60))
    return f"[timer] {(time.time() - t_start) / 60:.0f} min elapsed, ~{m:.0f} min left (done around {fin})"


for seed in range(a.seed0, a.seed0 + a.seeds):
    done_names = []
    perm = torch.randperm(len(Q["train"]["y"]), generator=torch.Generator().manual_seed(seed)).to(dev)
    if a.train_subset:
        S = torch.tensor(json.load(open(a.train_subset)))
        perm = S[torch.randperm(len(S), generator=torch.Generator().manual_seed(seed))].to(dev)
    ho, fi = perm[: len(perm) // 10], perm[len(perm) // 10:]
    if a.ho_rec:                                                  # held-out = every segment of 10% of the training videos
        seqs = [q["seq"] for q in json.load(open(a.ho_rec))]
        assert len(seqs) == len(Q["train"]["y"]), "train.json and banks differ"
        uniq = sorted(set(seqs)); g_ = torch.Generator().manual_seed(seed)
        pick = {uniq[i] for i in torch.randperm(len(uniq), generator=g_)[: max(1, len(uniq) // 10)].tolist()}
        isho = torch.tensor([sq in pick for sq in seqs], device=dev)
        ho, fi = perm[isho[perm]], perm[~isho[perm]]
        print(f"held-out by recording: {len(pick)} of {len(uniq)} videos, {len(ho)} segments", flush=True)
    teachers = {}; SUP.clear()
    for name in rows:
        base, layer = (name.split("@") + ["27"])[:2]
        base, _, rlv = base.partition("#")                  # fuse_kd#bal = fuse_kd + GRPO with the 'bal' reward
        D = gpu_data(int(layer))
        tks = _teacher_of(name)
        if tks:
            for tk in tks:
                if tk not in teachers:
                    t_ = time.time()
                    r0, tm = train(tk, TEACH[tk][0], D, seed, fi, ho)
                    TIMES.setdefault(tk, time.time() - t_); done_names.append(tk)
                    res[tk].append(r0)
                    print(f"{tk:12s} seed {seed}: verb {r0['verb']:5.1f}  object {r0['noun']:5.1f}  action {r0['action']:4.1f}", flush=True)
                    for p in tm.parameters():
                        p.requires_grad_(False)
                    teachers[tk] = (tm, TEACH[tk][1], "true:8")
                    if a.gen_fut and tk == "oracle":
                        imagine_eval(tm, D, seed)
            t_ = time.time()
            r, _ = train(name, base, D, seed, fi, ho, teacher=teachers[tks[0]], rlv=rlv,
                         teacher2=teachers[tks[1]] if len(tks) > 1 else None)
        else:
            t_ = time.time()
            r, _ = train(name, base, D, seed, fi, ho, rlv=rlv)
        TIMES.setdefault(name, time.time() - t_); done_names.append(name)
        if a.save_val:
            os.makedirs(a.save_val, exist_ok=True)
            torch.save([x.cpu() for x in VAL[name]], os.path.join(a.save_val, f"{name.replace('|', '_')}_seed{seed - a.seed0}.pt"))
        res[name].append(r)
        print(f"{name:12s} seed {seed}: verb {r['verb']:5.1f}  object {r['noun']:5.1f}  action {r['action']:4.1f}"
              f"  top-1 {r['action_top1']:4.1f}  epoch {r['epoch']}", flush=True)
        if a.curve:
            curve(name, VAL[name], D["validation"]["y"])
        if TAUS:
            rl = logit_adjust(VAL[name], HO[name], D["train"]["y"][ho], D["validation"]["y"]); res[name + " +LA"].append(rl)
            print(f"{name + ' +LA':12s} seed {seed}: verb {rl['verb']:5.1f}  object {rl['noun']:5.1f}  action {rl['action']:4.1f}"
                  f"  top-1 {rl['action_top1']:4.1f}  tau {rl['tau']}", flush=True)
        print(eta(seed, done_names), flush=True)
    for A, B in FUSE:
        fl = [VAL[A][j].float() + VAL[B][j].float() for j in range(3)]
        r = scores(fl, D["validation"]["y"]); res[f"{A}|{B}"].append(r)
        if a.save_val:
            torch.save([x.half().cpu() for x in fl], os.path.join(a.save_val, f"{A}_{B}_seed{seed - a.seed0}.pt"))
        print(f"{A + '|' + B:24s} seed {seed}: verb {r['verb']:5.1f}  object {r['noun']:5.1f}  action {r['action']:4.1f}"
              f"  top-1 {r['action_top1']:4.1f}  (late fusion)", flush=True)
        if a.curve:
            curve(f"{A}|{B}", fl, D["validation"]["y"])
        if TAUS and A in HO and B in HO:
            fh = [HO[A][j].float() + HO[B][j].float() for j in range(3)]
            rl = logit_adjust(fl, fh, D["train"]["y"][ho], D["validation"]["y"]); res[f"{A}|{B} +LA"].append(rl)
            print(f"{A + '|' + B + ' +LA':24s} seed {seed}: verb {rl['verb']:5.1f}  object {rl['noun']:5.1f}  action {rl['action']:4.1f}"
                  f"  top-1 {rl['action_top1']:4.1f}  tau {rl['tau']}", flush=True)

print(f"\n({a.seeds} seeds, mean +- sd; class-mean top-5 recall on validation_challenge, camera C10119)")
for name in [t for t in TEACH if t in res] + IMAG + [x for r_ in rows + [f"{A}|{B}" for A, B in FUSE] for x in (r_, r_ + " +LA") if x in res]:
    rs = res[name]
    ms = lambda k: (lambda t: f"{t.mean():5.1f} +- {t.std():3.1f}")(torch.tensor([r[k] for r in rs]))   # noqa: E731
    print(f"{name:12s} verb {ms('verb')} | object {ms('noun')} | action {ms('action')} | action top-1 {ms('action_top1')}"
          f" | action top-5 acc {ms('action_top5')}")
for name, cv in CURVES.items():
    print(f"\nLA curve on validation: {name} ({a.seeds} seeds, mean)\n  tau | verb  object  action | action top-1  top-5 acc")
    for t, rs in cv.items():
        m = lambda k: sum(r[k] for r in rs) / len(rs)   # noqa: E731
        print(f"{t:5.2f} | {m('verb'):5.1f}  {m('noun'):5.1f}  {m('action'):5.1f}  | {m('action_top1'):5.1f}  {m('action_top5'):5.1f}")
json.dump({"args": vars(a), "results": res, "curves": {k: {str(t): v for t, v in cv.items()} for k, cv in CURVES.items()}}, open(os.path.join(a.q3, f"probe{('_' + a.tag) if a.tag else ''}.json"), "w"), indent=1)

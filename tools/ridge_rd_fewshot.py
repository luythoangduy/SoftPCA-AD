"""Training-free few-shot anomaly detection with ridge attention.

Reverse distillation in closed form: a frozen DINOv2 is the teacher, and the
"student" predicts the teacher's deep patch features from a bottleneck (shallow
features of the same patch, optionally plus the deep features of its
neighbours) by kernel ridge regression over the patches of the k normal shots:

    a(q) = (K K^T + lam I)^-1 K q          (ridge attention weights)
    v_hat(q) = V^T a(q)

Feature balancing, so that a few normal channels with a large natural error do
not dominate the score:
- keys and values are standardized per channel with the statistics of the
  normal shots;
- the prediction error is divided, per channel, by its leave-one-block-out
  (LOO) variance on the normal shots, so every channel contributes in units of
  its own normal error;
- lam is chosen without labels by minimizing that LOO error. Blocks are image
  quadrants, so spatially correlated neighbours never leak into their own
  held-out prediction (this also works for 1 shot).

Compared methods (all on the same patch features and post-processing):
    pca           SubspaceAD core: PCA residual (99% variance)
    knn           AnomalyDINO-style nearest-neighbour cosine distance
    self_ridge    FastRecon-style ridge self-reconstruction (key = value)
    rd_ridge      ridge reverse distillation, key = shallow features
    rd_ridge_ctx  ridge reverse distillation, key = shallow + neighbour context
    knn_rd_ridge  knn + rd_ridge: each patch score is z-scored with its own
                  leave-one-block-out distribution on the normal shots
                  (no test statistics), then the two are summed

Usage:
    python tools/ridge_rd_fewshot.py --categories bottle,cable,screw --shots 1,2,4 --seeds 0,1,2
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import kornia
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import compute_aupro  # noqa: E402  (same AU-PRO as the benchmark)
from snn_common import CATEGORICAL, DEVICE, INK, Preprocessor, gt_mask, mvtec_test, mvtec_train, plt, save  # noqa: E402

PIX = 224  # resolution of the maps used for pixel metrics
ALL_CATEGORIES = "bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper"
METHODS = ["pca", "knn", "self_ridge", "rd_ridge", "rd_ridge_ctx", "knn_rd_ridge"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="datasets/mvtec-ad")
    p.add_argument("--model_ckpt", default="facebook/dinov2-with-registers-base")
    p.add_argument("--image_res", type=int, default=448)
    p.add_argument("--categories", default=ALL_CATEGORIES)
    p.add_argument("--shots", default="1,2,4")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--key_layers", default="2,3,4", help="hidden_states averaged into the bottleneck key")
    p.add_argument("--value_layers", default="7,8,9,10", help="hidden_states averaged into the teacher target")
    p.add_argument("--mid_layers", default="4,5,6,7,8,9", help="features of the pca / knn / self_ridge baselines")
    p.add_argument("--kernel", choices=["linear", "rbf"], default="linear")
    p.add_argument("--no_balance", action="store_true", help="disable per-channel standardization and LOO weighting")
    p.add_argument("--pca_ev", type=float, default=0.99)
    p.add_argument("--aupro", action="store_true", help="also compute AU-PRO (slower)")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--out_dir", default="results/ridge_rd_fewshot")
    return p.parse_args()


# ============================================================================ features


class Features:
    """Mean patch features of three layer groups for every image (cached)."""

    def __init__(self, args):
        self.prep = Preprocessor(args.model_ckpt, args.image_res)
        self.model = AutoModel.from_pretrained(args.model_ckpt).eval().to(DEVICE)
        self.n_drop = 1 + getattr(self.model.config, "num_register_tokens", 0)
        self.grid = args.image_res // self.model.config.patch_size
        self.groups = {name: [int(x) for x in getattr(args, f"{name}_layers").split(",")] for name in ("key", "value", "mid")}
        self.bs = args.batch_size
        self.cache = {}

    @torch.no_grad()
    def extract(self, paths):
        """{group: (B, P, C) float16 CPU tensor}."""
        out = {g: [] for g in self.groups}
        for i in range(0, len(paths), self.bs):
            hs = torch.stack(self.model(pixel_values=self.prep(paths[i : i + self.bs]), output_hidden_states=True).hidden_states)
            hs = hs[:, :, self.n_drop :]
            for g, idx in self.groups.items():
                out[g].append(hs[idx].mean(0).half().cpu())
        return {g: torch.cat(v) for g, v in out.items()}

    def __call__(self, paths):
        """Cached features of the (few) memory images, as float32 on the GPU."""
        todo = [p for p in paths if p not in self.cache]
        if todo:
            new = self.extract(todo)
            for j, p in enumerate(todo):
                self.cache[p] = {g: v[j] for g, v in new.items()}
        return {g: torch.stack([self.cache[p][g] for p in paths]).to(DEVICE).float() for g in self.groups}  # (B, P, C)


def neighbour_context(x, grid):
    """Mean of the 8 neighbouring patches (centre excluded) for (B, P, C) features."""
    B, P, C = x.shape
    m = x.transpose(1, 2).reshape(B, C, grid, grid)
    ones = torch.ones(1, 1, grid, grid, device=x.device)
    k = torch.ones(1, 1, 3, 3, device=x.device)
    k[0, 0, 1, 1] = 0
    num = F.conv2d(m.reshape(B * C, 1, grid, grid), k, padding=1).reshape(B, C, grid, grid)
    den = F.conv2d(ones, k, padding=1)
    return (num / den).reshape(B, C, P).transpose(1, 2)


# ============================================================================ ridge attention


class Standardizer:
    """Per-channel standardization with the statistics of the normal shots."""

    def __init__(self, X, enabled=True):
        flat = X.reshape(-1, X.shape[-1])
        self.mu = flat.mean(0) if enabled else torch.zeros_like(flat[0])
        self.sd = flat.std(0).clamp_min(1e-6) if enabled else torch.ones_like(flat[0])

    def __call__(self, X):
        return (X - self.mu) / self.sd


class RidgeAttention:
    """Kernel ridge regression from keys to values over the normal patches,
    with lam and the per-channel error scale chosen by leave-one-block-out."""

    def __init__(self, keys, values, blocks, kernel="linear", balance=True, n_lam=13):
        self.kernel = kernel
        self.K = keys  # (N, dk)
        if kernel == "rbf":
            sub = keys[torch.randperm(keys.shape[0], device=keys.device)[:2048]]
            self.gamma = 1.0 / torch.cdist(sub, sub).pow(2).median().clamp_min(1e-6)
        G = self._kernel(keys, keys).double()
        s, U = torch.linalg.eigh(G)
        s = s.clamp_min(0)
        V = values.double()
        UtV = U.T @ V
        best = None
        for c in torch.logspace(-4, 1, n_lam).tolist():
            lam = c * s.mean()
            inv = 1.0 / (s + lam)
            alpha = U @ (inv[:, None] * UtV)  # (K + lam I)^-1 V
            loo = torch.empty_like(V)
            for b in blocks:  # LOO residual of a held-out block: (G^-1)_BB^-1 alpha_B
                Ub = U[b]
                Gbb = (Ub * inv) @ Ub.T
                loo[b] = torch.linalg.solve(Gbb, alpha[b])
            err = loo.pow(2).mean().item()
            if best is None or err < best[0]:
                best = (err, lam, alpha, loo)
        self.loo_err, self.lam, alpha, loo = best
        self.alpha = alpha.float()
        self.scale = loo.pow(2).mean(0).sqrt().float().clamp_min(1e-6) if balance else torch.ones(V.shape[1], device=V.device)
        self.rel_lam = (self.lam / s.mean()).item()
        # held-out scores of the normal patches, in the same units as score()
        self.loo_scores = (loo.float() / self.scale).pow(2).mean(-1).sqrt()

    def _kernel(self, A, B):
        if self.kernel == "linear":
            return A @ B.T
        return torch.exp(-self.gamma * torch.cdist(A, B).pow(2))

    def predict(self, Q):
        return self._kernel(Q, self.K) @ self.alpha

    def score(self, Q, V):
        """Balanced prediction error per patch: RMS over channels of the error
        in units of each channel's normal (LOO) error."""
        return ((V - self.predict(Q)) / self.scale).pow(2).mean(-1).sqrt()


def quadrant_blocks(n_images, grid, device):
    """Indices of the 4 spatial quadrants of every memory image."""
    r = torch.arange(grid, device=device)
    row, col = r[:, None].expand(grid, grid), r[None, :].expand(grid, grid)
    quad = ((row >= grid // 2).long() * 2 + (col >= grid // 2).long()).reshape(-1)
    P = grid * grid
    return [torch.nonzero(quad == q).squeeze(1) + i * P for i in range(n_images) for q in range(4)]


# ============================================================================ detectors


def fit_detectors(mem, grid, methods, args):
    """mem: dict of (k, P, C) normal features. Returns {method: score_fn(test_feats) -> (B, P)}."""
    k = mem["mid"].shape[0]
    blocks = quadrant_blocks(k, grid, mem["mid"].device)
    balance = not args.no_balance
    det, info = {}, {}
    mid = mem["mid"].reshape(-1, mem["mid"].shape[-1])

    if "pca" in methods:
        mu = mid.mean(0)
        _, S, Vh = torch.linalg.svd(mid - mu, full_matrices=False)
        ev = torch.cumsum(S**2, 0) / (S**2).sum()
        P_ = Vh[: int((ev < args.pca_ev).sum()) + 1]
        info["pca_k"] = P_.shape[0]
        det["pca"] = lambda t, mu=mu, P_=P_: ((t["mid"] - mu) - ((t["mid"] - mu) @ P_.T) @ P_).norm(dim=-1)

    bank = F.normalize(mid, dim=-1)
    knn = lambda t: 1 - (F.normalize(t["mid"], dim=-1) @ bank.T).amax(-1)  # noqa: E731
    if "knn" in methods:
        det["knn"] = knn

    def ridge(key_fn, val_name, tag):
        kz = Standardizer(key_fn(mem), balance)
        vz = Standardizer(mem[val_name], balance)
        keys = kz(key_fn(mem)).reshape(-1, kz.mu.numel())
        vals = vz(mem[val_name]).reshape(-1, vz.mu.numel())
        ra = RidgeAttention(keys, vals, blocks, args.kernel, balance)
        info[f"{tag}_rel_lam"] = ra.rel_lam
        return (lambda t: ra.score(kz(key_fn(t)), vz(t[val_name]))), ra

    if "self_ridge" in methods:
        det["self_ridge"] = ridge(lambda f: f["mid"], "mid", "self_ridge")[0]
    if "rd_ridge" in methods or "knn_rd_ridge" in methods:
        rd, ra = ridge(lambda f: f["key"], "value", "rd_ridge")
        if "rd_ridge" in methods:
            det["rd_ridge"] = rd
    if "rd_ridge_ctx" in methods:
        det["rd_ridge_ctx"] = ridge(lambda f: torch.cat([f["key"], neighbour_context(f["value"], grid)], -1), "value", "rd_ridge_ctx")[0]
    if "knn_rd_ridge" in methods:
        # z-score both with their own held-out distribution on the normal shots
        k_mu, k_sd = robust_stats(knn_block_scores(bank, blocks))
        r_mu, r_sd = robust_stats(ra.loo_scores)
        det["knn_rd_ridge"] = lambda t: (knn(t) - k_mu) / k_sd + (rd(t) - r_mu) / r_sd
    return det, info


def knn_block_scores(bank, blocks):
    """kNN distance of every normal patch to the memory without its own block."""
    out = torch.empty(bank.shape[0], device=bank.device)
    for b in blocks:
        sims = bank[b] @ bank.T
        sims[:, b] = -1.0
        out[b] = 1 - sims.amax(-1)
    return out


def robust_stats(x):
    """Median and MAD-based scale (robust to the few outlying normal patches)."""
    med = x.median()
    return med, ((x - med).abs().median() * 1.4826).clamp_min(1e-6)


def to_maps(scores, grid, res):
    """(B, P) patch scores -> image scores (mean of top-1% pixels) and PIX maps."""
    g = scores.reshape(-1, 1, grid, grid)
    big = kornia.filters.gaussian_blur2d(F.interpolate(g, size=(res, res), mode="bilinear", align_corners=False), (33, 33), (4.0, 4.0))
    flat = big.flatten(1)
    img = flat.topk(max(1, flat.shape[1] // 100), dim=1).values.mean(1)
    return img, F.adaptive_avg_pool2d(big, PIX)[:, 0]


def rank_auc(scores, labels):
    order = torch.argsort(scores)
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, scores.numel() + 1, device=scores.device, dtype=torch.float64)
    pos = labels.bool()
    n_pos, n_neg = pos.sum().double(), (~pos).sum().double()
    return ((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


# ============================================================================ main


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.makedirs(args.out_dir, exist_ok=True)
    methods = args.methods.split(",")
    shots = [int(s) for s in args.shots.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    feats = Features(args)
    rows = []
    for cat in args.categories.split(","):
        test = mvtec_test(args.data_root, cat)
        labels = np.array([Path(p).parent.name != "good" for p in test], int)
        gts = np.stack([gt_mask(args.data_root, cat, p, PIX) for p in test])
        gt_t = torch.from_numpy(gts).to(DEVICE).flatten()
        train = mvtec_train(args.data_root, cat)
        test_feats = feats.extract(test)  # float16 on the CPU, moved to the GPU chunk by chunk
        tfeat = [{g: v[i : i + 16] for g, v in test_feats.items()} for i in range(0, len(test), 16)]
        for k in shots:
            for seed in seeds:
                shot_paths = random.Random(seed).sample(train, k)
                det, info = fit_detectors(feats(shot_paths), feats.grid, methods, args)
                for m, fn in det.items():
                    img, maps = [], []
                    for t in tfeat:
                        t = {g: v.to(DEVICE).float() for g, v in t.items()}
                        s_img, s_map = to_maps(fn(t), feats.grid, args.image_res)
                        img.append(s_img)
                        maps.append(s_map)
                    img, maps = torch.cat(img).cpu().numpy(), torch.cat(maps)
                    row = {"category": cat, "shots": k, "seed": seed, "method": m,
                           "image_auroc": roc_auc_score(labels, img), "pixel_auroc": rank_auc(maps.flatten(), gt_t)}
                    if args.aupro:
                        row["aupro"] = compute_aupro(maps.cpu().numpy(), gts)
                    rows.append({**row, **{key: v for key, v in info.items() if key.startswith(m)}})
                logging.info(f"{cat} k={k} seed={seed}: " + ", ".join(f"{r['method']} {r['image_auroc']:.3f}" for r in rows[-len(det):]))
                pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "results.csv"), index=False)
        feats.cache = {}  # keep memory bounded across categories
        del tfeat, test_feats
        torch.cuda.empty_cache()
    report(pd.DataFrame(rows), methods, shots, args)


def report(df, methods, shots, args):
    metrics = [m for m in ("image_auroc", "pixel_auroc", "aupro") if m in df]
    summary = df.groupby(["shots", "method"])[metrics].mean().reset_index()
    summary["method"] = pd.Categorical(summary["method"], [m for m in METHODS if m in methods])
    summary = summary.sort_values(["shots", "method"])
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False, float_format="%.4f")
    logging.info("\n" + summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 3.8), squeeze=False)
    ms = [m for m in METHODS if m in methods]
    w = 0.8 / len(ms)
    x = np.arange(len(shots))
    for ax, metric in zip(axes[0], metrics):
        for i, m in enumerate(ms):
            vals = [summary[(summary.shots == k) & (summary.method == m)][metric].mean() for k in shots]
            ax.bar(x - 0.4 + w * (i + 0.5), vals, w * 0.9, color=CATEGORICAL[i], label=m)
        lo = np.nanmin(summary[metric]) - 0.02
        ax.set(xticks=x, xticklabels=[f"{k}-shot" for k in shots], ylim=(max(0.5, lo), 1.0), title=metric.replace("_", " "))
        ax.grid(axis="x", visible=False)
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(f"Few-shot MVTec AD ({df.category.nunique()} categories, {df.seed.nunique()} seeds)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, "summary.png")


if __name__ == "__main__":
    main()

"""Balancing the anomaly score of SNN features: five S-curve / normalization directions.

Every direction is training-free; its parameters come from normal training
images only. The training set is split into a PCA-fit part (80%) and a
held-out reference part (20%) used for the normalization statistics, so the
reference residuals are not in-sample. The baseline uses the same split.

    D1  contextual S-curve on the patch residual:
        r' = S((r - med_ctx) / s_ctx), ctx = (a) patch position,
        (b) k-means cluster of the patch feature, (c) k nearest normal patches.
    D2  per-channel S-curve before PCA: (a) quantile -> probit transform,
        (b) robust standardization + tanh.
    D3  mu-law (log) rate code inside the neurons (geometric threshold growth),
        evaluated as separate SNN models; all other directions are applied
        on top of them as well.
    D4  residual metric whitened by (a) the ANN-to-SNN quantization noise
        covariance (SNN only), (b) the normal residual covariance.
    D5  global S-curve on the blurred anomaly map before top-1% aggregation.

S shapes: "z" (normalization only) and tanh(z / c) for c in --s_widths.

Usage:
    python tools/snn_scurve.py --out_dir results/snn_scurve
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import cv2
import kornia
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import compute_aupro  # noqa: E402  (same AU-PRO as the benchmark)
from snn_common import DEVICE, INK, NEG, SEQ, Preprocessor, mvtec_test, mvtec_train, plt, save  # noqa: E402
from subspacead.core.snn import (  # noqa: E402
    configure_neurons,
    convert_dinov2_to_snn,
    get_snn_state,
    layerwise_calibrate,
    load_snn_state,
    set_exact_simulation,
    set_snn_mode,
    spiking_nodes,
)

PIX = 224  # resolution of the maps used for pixel AUROC / plots


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="datasets/mvtec-ad")
    p.add_argument("--model_ckpt", default="facebook/dinov2-with-registers-base")
    p.add_argument("--image_res", type=int, default=448)
    p.add_argument("--categories", default="cable,transistor,screw,bottle")
    p.add_argument("--snn_T", type=int, default=32)
    p.add_argument("--attn_t_scale", type=float, default=4.0)
    p.add_argument("--mus", default="16,64", help="mu-law factors for D3 (0 = linear SNN is always run)")
    p.add_argument("--ad_layers", default="4,5,6,7,8,9")
    p.add_argument("--pca_ev", type=float, default=0.99)
    p.add_argument("--ref_frac", type=float, default=0.2)
    p.add_argument("--s_widths", default="2,4")
    p.add_argument("--n_clusters", type=int, default=32)
    p.add_argument("--knn", type=int, default=32)
    p.add_argument("--out_dir", default="results/snn_scurve")
    p.add_argument("--fast", action="store_true", help="only the baseline and the D1c kNN variants")
    p.add_argument("--aupro", action="store_true", help="also compute AU-PRO (slower)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ============================================================================ features


class Backbone:
    def __init__(self, args):
        self.args = args
        self.prep = Preprocessor(args.model_ckpt, args.image_res)
        self.m = convert_dinov2_to_snn(AutoModel.from_pretrained(args.model_ckpt).eval().to(DEVICE))
        self.nodes = spiking_nodes(self.m)
        self.n_drop = 1 + getattr(self.m.config, "num_register_tokens", 0)
        self.grid = (args.image_res // self.m.config.patch_size,) * 2
        self.ad_layers = [int(x) for x in args.ad_layers.split(",")]
        rng = random.Random(args.seed)
        calib = []
        for cat in sorted(p.name for p in Path(args.data_root).iterdir() if p.is_dir()):
            calib += rng.sample(mvtec_train(args.data_root, cat), 2)
        calib = [self.prep(calib[i : i + 4]) for i in range(0, len(calib), 4)]
        self.states = {}
        for mu in [0.0] + [float(x) for x in args.mus.split(",") if x]:
            configure_neurons(self.m, t_scale={"attn": args.attn_t_scale}, mu=mu)
            layerwise_calibrate(self.m, calib, args.snn_T)
            self.states[mu] = get_snn_state(self.m)
            logging.info(f"calibrated SNN mu={mu:g}")
        del calib
        set_exact_simulation(self.m, False)
        for n in self.nodes.values():
            n.count_spikes = False

    def use(self, name):
        """name: 'ANN' or a mu value of a calibrated SNN."""
        self.snn = name != "ANN"
        if self.snn:
            load_snn_state(self.m, self.states[name])
            for n in self.nodes.values():
                n.mu = name

    @torch.no_grad()
    def extract(self, paths):
        out = []
        for i in range(0, len(paths), 4):
            set_snn_mode(self.m, "snn" if self.snn else "ann", T=self.args.snn_T)
            hs = torch.stack(self.m(pixel_values=self.prep(paths[i : i + 4]), output_hidden_states=True).hidden_states)
            out.append(hs[self.ad_layers].mean(0)[:, self.n_drop :].half().cpu())
        return torch.cat(out)  # (N, P, C) float16 on CPU


# ============================================================================ detector pieces


def chunks(X, size=8):
    for i in range(0, X.shape[0], size):
        yield X[i : i + size].to(DEVICE).float()


def pca_fit(X, ev, transform=None):
    C = X.shape[-1]
    n, s1, s2 = 0, torch.zeros(C, dtype=torch.float64, device=DEVICE), torch.zeros(C, C, dtype=torch.float64, device=DEVICE)
    for x in chunks(X):
        x = (transform(x) if transform else x).reshape(-1, C).double()
        n, s1, s2 = n + x.shape[0], s1 + x.sum(0), s2 + x.T @ x
    mu = s1 / n
    evals, evecs = torch.linalg.eigh(s2 / n - torch.outer(mu, mu))
    evals, evecs = evals.flip(0), evecs.flip(1)
    k = int((torch.cumsum(evals, 0) / evals.sum() < ev).sum()) + 1
    return mu.float(), evecs[:, :k].float()


def residual(X, pca, transform=None, metric=None):
    """(N, P) patch residual norms; with `metric` M, sqrt(r^T M r)."""
    mu, V = pca
    out = []
    for x in chunks(X):
        x = (transform(x) if transform else x) - mu
        r = x - (x @ V) @ V.T
        out.append(((r @ metric) * r).sum(-1).clamp_min(0).sqrt() if metric is not None else r.norm(dim=-1))
    return torch.cat(out)


def residual_cov(X, pca, A=None):
    """Covariance of the residual vectors of X (or of X - A, the quantization noise)."""
    mu, V = pca
    C = mu.numel()
    n, s1, s2 = 0, torch.zeros(C, dtype=torch.float64, device=DEVICE), torch.zeros(C, C, dtype=torch.float64, device=DEVICE)
    for i in range(0, X.shape[0], 8):
        x = X[i : i + 8].to(DEVICE).float()
        if A is not None:
            r = x - A[i : i + 8].to(DEVICE).float()
        else:
            x = x - mu
            r = x - (x @ V) @ V.T
        r = r.reshape(-1, C).double()
        n, s1, s2 = n + r.shape[0], s1 + r.sum(0), s2 + r.T @ r
    m = s1 / n
    return (s2 / n - torch.outer(m, m)).float()


def whitening_metric(cov, V):
    """(P_perp cov P_perp + lam I)^-1 with lam = mean variance in the residual space."""
    C = cov.shape[0]
    P = torch.eye(C, device=DEVICE) - V @ V.T
    S = P @ cov @ P
    lam = torch.trace(S) / (C - V.shape[1])
    return torch.linalg.inv(S + lam * torch.eye(C, device=DEVICE))


def subsample(X, n, gen):
    flat = X.reshape(-1, X.shape[-1])
    idx = torch.randperm(flat.shape[0], generator=gen)[:n]
    return flat[idx].to(DEVICE).float()


def quantile_transform(sample, n_q=1001):
    qs = torch.linspace(0, 1, n_q, device=DEVICE)
    table = torch.quantile(sample, qs, dim=0).T.contiguous()  # (C, Q)

    def f(x):
        shp = x.shape
        xt = x.reshape(-1, shp[-1]).T.contiguous()  # (C, M)
        pos = torch.searchsorted(table, xt).clamp(1, n_q - 1)
        lo, hi = table.gather(1, pos - 1), table.gather(1, pos)
        frac = ((xt - lo) / (hi - lo).clamp_min(1e-8)).clamp(0, 1)
        cdf = ((pos - 1).float() + frac) / (n_q - 1)
        return torch.special.ndtri(cdf.clamp(1e-4, 1 - 1e-4)).T.reshape(shp)

    return f


def robust_tanh_transform(sample, c=3.0):
    med = sample.median(0).values
    mad = (sample - med).abs().median(0).values * 1.4826
    return lambda x: torch.tanh((x - med) / (c * mad.clamp_min(1e-6)))


def kmeans(sample, k, gen, iters=25):
    cent = sample[torch.randperm(sample.shape[0], generator=gen)[:k].to(DEVICE)].clone()
    for _ in range(iters):
        a = torch.cdist(sample, cent).argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                cent[j] = sample[m].mean(0)
    return cent


def assign(X, cent):
    return torch.cat([torch.cdist(x.reshape(-1, x.shape[-1]), cent).argmin(1) for x in chunks(X)]).reshape(X.shape[:2])


def robust_stats(v):
    med = v.median()
    return med, (torch.quantile(v.float(), 0.9) - med).clamp_min(1e-6)


def ctx_position(r_ref, r):
    med = r_ref.median(0).values
    s = (torch.quantile(r_ref, 0.9, dim=0) - med)
    s = s.clamp_min(0.25 * robust_stats(r_ref.flatten())[1])
    return (r - med) / s


def ctx_cluster(r_ref, a_ref, r, a, k):
    gmed, gs = robust_stats(r_ref.flatten())
    med = torch.full((k,), gmed.item(), device=DEVICE)
    s = torch.full((k,), gs.item(), device=DEVICE)
    for j in range(k):
        v = r_ref[a_ref == j]
        if v.numel() >= 30:
            med[j], s[j] = robust_stats(v)
    s = s.clamp_min(0.25 * gs)
    return (r - med[a]) / s[a]


def ctx_knn(F_ref, r_ref, F_test, r, k):
    ref = F.normalize(F_ref.reshape(-1, F_ref.shape[-1]).to(DEVICE).float(), dim=-1).half()
    rr = r_ref.flatten()
    gs = robust_stats(rr)[1]
    out = []
    flat = F_test.reshape(-1, F_test.shape[-1])
    for i in range(0, flat.shape[0], 2048):
        q = F.normalize(flat[i : i + 2048].to(DEVICE).float(), dim=-1).half()
        idx = (q @ ref.T).topk(k, dim=1).indices
        nb = rr[idx]
        out.append((nb.mean(1), nb.std(1).clamp_min(0.25 * gs)))
    mean = torch.cat([o[0] for o in out]).reshape(r.shape)
    std = torch.cat([o[1] for o in out]).reshape(r.shape)
    return (r - mean) / std


def as_grid(g):
    """(N, P) patch scores -> (N, h, w) square grid."""
    if g.dim() == 3:
        return g
    h = int(round(g.shape[1] ** 0.5))
    return g.reshape(g.shape[0], h, h)


def to_maps(grid, res):
    """Patch grid (N, h, w) -> blurred full-res maps; returns (image scores, PIX maps)."""
    grid = as_grid(grid)
    scores, maps = [], []
    for i in range(0, grid.shape[0], 16):
        g = grid[i : i + 16, None].float()
        big = F.interpolate(g, size=(res, res), mode="bilinear", align_corners=False)
        big = kornia.filters.gaussian_blur2d(big, (33, 33), (4.0, 4.0))
        flat = big.flatten(1)
        scores.append(flat.topk(flat.shape[1] // 100, dim=1).values.mean(1))
        maps.append(F.adaptive_avg_pool2d(big, PIX)[:, 0])
    return torch.cat(scores).cpu().numpy(), torch.cat(maps)


def rank_auc(scores, labels):
    """AUROC via the Mann-Whitney statistic (GPU, no tie correction)."""
    order = torch.argsort(scores)
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, scores.numel() + 1, device=scores.device, dtype=torch.float64)
    pos = labels.bool()
    n_pos, n_neg = pos.sum().double(), (~pos).sum().double()
    return ((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


# ============================================================================ evaluation


def evaluate(Fs, A_fit, labels, gts, args, gen, keep_maps=False):
    """All directions for one backbone. Fs = dict(fit, ref, test) features."""
    widths = [float(c) for c in args.s_widths.split(",")]
    shapes = [("z", lambda z: z)] + [(f"tanh(z/{c:g})", (lambda c: lambda z: torch.tanh(z / c))(c)) for c in widths]
    res = args.image_res
    gt_t = torch.from_numpy(gts).to(DEVICE).flatten()
    out, maps_keep = {}, {}

    def record(name, grid):
        sc, mp = to_maps(grid, res)
        out[name] = {"image_auroc": float(roc_auc_score(labels, sc)), "pixel_auroc": rank_auc(mp.flatten(), gt_t)}
        if args.aupro:
            out[name]["aupro"] = compute_aupro(mp.float().cpu().numpy(), gts)
        if keep_maps:
            maps_keep[name] = (sc, mp.half().cpu())

    pca = pca_fit(Fs["fit"], args.pca_ev)
    r_ref, r_te = as_grid(residual(Fs["ref"], pca)), as_grid(residual(Fs["test"], pca))
    record("baseline", r_te)

    if args.fast:
        z = ctx_knn(Fs["ref"], r_ref, Fs["test"], r_te, args.knn)
        for sname, s in shapes:
            record(f"D1c kNN · {sname}", s(z))
        return out, maps_keep

    # D1 contextual S-curves
    sample = subsample(Fs["fit"], 40000, gen)
    cent = kmeans(sample, args.n_clusters, gen)
    a_ref, a_te = as_grid(assign(Fs["ref"], cent)), as_grid(assign(Fs["test"], cent))
    z_ctx = {
        "D1a position": ctx_position(r_ref, r_te),
        "D1b cluster": ctx_cluster(r_ref, a_ref, r_te, a_te, args.n_clusters),
        "D1c kNN": ctx_knn(Fs["ref"], r_ref, Fs["test"], r_te, args.knn),
    }
    for cname, z in z_ctx.items():
        for sname, s in shapes:
            record(f"{cname} · {sname}", s(z))

    # D2 per-channel S-curves before PCA
    for tname, tf in (("D2a quantile-probit", quantile_transform(sample)), ("D2b robust tanh", robust_tanh_transform(sample))):
        p2 = pca_fit(Fs["fit"], args.pca_ev, tf)
        r2_ref, r2_te = as_grid(residual(Fs["ref"], p2, tf)), as_grid(residual(Fs["test"], p2, tf))
        record(tname, r2_te)
        record(f"{tname} + D1b cluster · tanh(z/{widths[0]:g})", torch.tanh(ctx_cluster(r2_ref, a_ref, r2_te, a_te, args.n_clusters) / widths[0]))

    # D4 whitened residual metrics
    record("D4b normal-residual whitening", residual(Fs["test"], pca, metric=whitening_metric(residual_cov(Fs["ref"], pca), pca[1])))
    if A_fit is not None:
        record("D4a quantization-noise whitening", residual(Fs["test"], pca, metric=whitening_metric(residual_cov(Fs["fit"], pca, A=A_fit), pca[1])))

    # D5 global S-curve on the blurred map, before top-1% aggregation
    _, ref_maps = to_maps(r_ref, res)
    gmed = ref_maps.median()
    gs = torch.quantile(ref_maps.flatten()[:: max(1, ref_maps.numel() // 2_000_000)].float(), 0.9) - gmed
    for c in widths:
        scores, maps = [], []
        for i in range(0, r_te.shape[0], 16):
            g = F.interpolate(r_te[i : i + 16, None], size=(res, res), mode="bilinear", align_corners=False)
            g = torch.tanh((kornia.filters.gaussian_blur2d(g, (33, 33), (4.0, 4.0)) - gmed) / (c * gs))
            flat = g.flatten(1)
            scores.append(flat.topk(flat.shape[1] // 100, dim=1).values.mean(1))
            maps.append(F.adaptive_avg_pool2d(g, PIX)[:, 0])
        sc, mp = torch.cat(scores).cpu().numpy(), torch.cat(maps)
        out[f"D5 global map tanh(z/{c:g})"] = {"image_auroc": float(roc_auc_score(labels, sc)), "pixel_auroc": rank_auc(mp.flatten(), gt_t)}
    return out, maps_keep


def gt_masks(root, cat, paths):
    out = []
    for p in paths:
        p = Path(p)
        if p.parent.name == "good":
            out.append(np.zeros((PIX, PIX), np.uint8))
        else:
            m = cv2.imread(os.path.join(root, cat, "ground_truth", p.parent.name, f"{p.stem}_mask.png"), cv2.IMREAD_GRAYSCALE)
            out.append((cv2.resize(m, (PIX, PIX), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8))
    return np.stack(out)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)  # importing main configures logging
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.makedirs(args.out_dir, exist_ok=True)
    bb = Backbone(args)
    models = ["ANN"] + list(bb.states)
    mname = lambda m: "ANN" if m == "ANN" else ("SNN" if m == 0 else f"SNN mu={m:g}")
    results, cable_maps = {}, {}
    for cat in args.categories.split(","):
        rng = random.Random(args.seed)
        train = mvtec_train(args.data_root, cat)
        rng.shuffle(train)
        n_ref = max(12, int(args.ref_frac * len(train)))
        split = {"fit": train[n_ref:], "ref": train[:n_ref]}
        test = mvtec_test(args.data_root, cat)
        split["test"] = test
        labels = np.array([Path(p).parent.name != "good" for p in test], int)
        gts = gt_masks(args.data_root, cat, test)
        A_fit = None
        for m in tqdm(models, desc=cat):
            bb.use(m)
            Fs = {k: bb.extract(v) for k, v in split.items()}
            gen = torch.Generator().manual_seed(args.seed)
            r, keep = evaluate(Fs, A_fit if m != "ANN" else None, labels, gts, args, gen, keep_maps=(cat == "cable" and m in ("ANN", 0)))
            results.setdefault(cat, {})[mname(m)] = r
            if keep:
                cable_maps[mname(m)] = keep
            if m == "ANN" and not args.fast:  # D4a needs the paired ANN features
                A_fit = Fs["fit"]
            del Fs
            torch.cuda.empty_cache()
            logging.info(f"{cat} {mname(m)}: baseline {r['baseline']['image_auroc']:.3f}, best "
                         f"{max(r, key=lambda k: r[k]['image_auroc'])} {max(v['image_auroc'] for v in r.values()):.3f}")
            with open(os.path.join(args.out_dir, "scurve_results.json"), "w") as f:
                json.dump({"args": vars(args), "results": results}, f, indent=2)
        del A_fit
    report(results, cable_maps, args)


def report(results, cable_maps, args):
    cats = list(results)
    models = list(results[cats[0]])
    variants = list(results[cats[0]]["SNN"])
    # mean over categories, every metric
    metrics = [k for k in results[cats[0]]["SNN"]["baseline"]]
    rows = ["model,variant," + ",".join(f"{k} (mean)" for k in metrics)]
    for m in models:
        for v in variants:
            if v in results[cats[0]][m]:
                rows.append(f"{m},{v}," + ",".join(f"{np.nanmean([results[c][m][v][k] for c in cats]):.4f}" for k in metrics))
    with open(os.path.join(args.out_dir, "summary_mean.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows))
    logging.info("summary (mean over categories):\n" + "\n".join(rows))
    # table: variant x (model) -> mean image AUROC over categories, plus per category
    lines = ["variant," + ",".join(f"{m} | {c}" for m in models for c in cats) + "," + ",".join(f"{m} | mean" for m in models)]
    for v in variants:
        row = []
        for m in models:
            for c in cats:
                row.append(results[c][m].get(v, {}).get("image_auroc", np.nan))
        means = [np.nanmean([results[c][m].get(v, {}).get("image_auroc", np.nan) for c in cats]) for m in models]
        lines.append(v + "," + ",".join(f"{x:.4f}" for x in row + means))
    with open(os.path.join(args.out_dir, "image_auroc_table.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    for metric in ("image_auroc", "pixel_auroc"):
        cols = [(m, c) for m in models for c in cats]
        mat = np.array([[results[c][m].get(v, {}).get(metric, np.nan) for (m, c) in cols] for v in variants])
        base = np.array([results[c][m]["baseline"][metric] for (m, c) in cols])
        fig, axes = plt.subplots(1, 2, figsize=(4 + 0.9 * len(cols) * 2, 0.36 * len(variants) + 2.2), gridspec_kw={"width_ratios": [1, 1]})
        im = axes[0].imshow(mat, cmap=SEQ, aspect="auto", vmin=np.nanmin(mat), vmax=1.0)
        axes[0].set_title(f"{metric.replace('_', ' ')}", fontsize=10)
        d = (mat - base[None]) * 100
        lim = np.nanmax(np.abs(d))
        im2 = axes[1].imshow(d, cmap="RdBu", aspect="auto", vmin=-lim, vmax=lim)
        axes[1].set_title("change vs baseline of the same backbone (points; blue = better)", fontsize=10)
        for ax, M_ in ((axes[0], mat), (axes[1], d)):
            for i in range(M_.shape[0]):
                for j in range(M_.shape[1]):
                    if not np.isnan(M_[i, j]):
                        ax.text(j, i, f"{M_[i, j]:.3f}" if M_ is mat else f"{M_[i, j]:+.1f}", ha="center", va="center", fontsize=6,
                                color="#fcfcfb" if (M_ is mat and M_[i, j] > np.nanmin(mat) + 0.6 * (1 - np.nanmin(mat))) else INK)
            ax.set_xticks(range(len(cols)), [f"{m}\n{c}" for m, c in cols], fontsize=7)
            ax.set_yticks(range(len(variants)), variants, fontsize=7)
            ax.grid(False)
        axes[1].set_yticks([])
        fig.colorbar(im, ax=axes[0], shrink=0.6)
        fig.colorbar(im2, ax=axes[1], shrink=0.6)
        fig.tight_layout()
        save(fig, args.out_dir, f"S1_{metric}_all_variants.png")

    # cable: SNN baseline vs best SNN variant on the images the SNN baseline gets wrong
    if "SNN" in cable_maps and "ANN" in cable_maps:
        snn = cable_maps["SNN"]
        best = max((v for v in snn if v != "baseline"), key=lambda v: results["cable"]["SNN"][v]["image_auroc"])
        test = mvtec_test(args.data_root, "cable")
        labels = np.array([Path(p).parent.name != "good" for p in test], int)
        prep = Preprocessor(args.model_ckpt, PIX)

        def best_thr(sc):
            from sklearn.metrics import precision_recall_curve
            p, r, t = precision_recall_curve(labels, sc)
            f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
            return t[int(np.nanargmax(f1))]

        s_a, m_a = cable_maps["ANN"]["baseline"]
        s_b, m_b = snn["baseline"]
        s_v, m_v = snn[best]
        pa, pb, pv = s_a >= best_thr(s_a), s_b >= best_thr(s_b), s_v >= best_thr(s_v)
        wrong = np.where((pb != labels) & (pa == labels))[0]
        fixed = wrong[pv[wrong] == labels[wrong]]
        still = wrong[pv[wrong] != labels[wrong]]
        cases = list(fixed[:4]) + list(still[:2])
        if cases:
            fig, axes = plt.subplots(len(cases), 4, figsize=(11, 2.8 * len(cases)), squeeze=False)
            for r_, i in enumerate(cases):
                img = prep.display(test[i])
                gt = gt_masks(args.data_root, "cable", [test[i]])[0]
                status = "fixed" if i in fixed else "still wrong"
                for c_, (title, arr) in enumerate(
                    [(f"{Path(test[i]).parent.name} · {status}", img), ("ANN map", m_a[i].float().numpy()), ("SNN baseline map", m_b[i].float().numpy()), (f"SNN + {best}", m_v[i].float().numpy())]
                ):
                    ax = axes[r_, c_]
                    ax.imshow(arr, cmap=None if c_ == 0 else SEQ)
                    if gt.any():
                        ax.contour(gt, levels=[0.5], colors=[NEG], linewidths=1)
                    ax.set_title(title, fontsize=8)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.grid(False)
            fig.suptitle(f"cable: SNN-only failures, baseline vs best direction ({len(fixed)}/{len(wrong)} fixed)", color=INK, fontsize=11, x=0.01, ha="left", y=0.995)
            fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / len(cases)))
            save(fig, args.out_dir, "S2_cable_failures_fixed.png")


if __name__ == "__main__":
    main()

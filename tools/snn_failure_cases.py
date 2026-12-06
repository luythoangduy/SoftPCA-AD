"""Visualizes the anomaly-detection failure cases of the SNN backbone vs the ANN.

For each category, ANN and SNN features are extracted side by side on the
same images, a full-shot PCA-reconstruction detector (SubspaceAD-style) is fit
for each, and the images that the SNN misclassifies at its best-F1 threshold
while the ANN gets them right are plotted together with where (which block,
which patches) the SNN features drift away from the ANN ones.

Usage:
    python tools/snn_failure_cases.py --categories cable,transistor --out_dir results/snn_failure_cases
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from matplotlib.colors import LogNorm
from sklearn.metrics import precision_recall_curve, roc_auc_score
from tqdm import tqdm
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snn_common import (  # noqa: E402
    CATEGORICAL,
    DEVICE,
    INK,
    INK_2,
    NEG,
    SEQ,
    Preprocessor,
    mvtec_test,
    mvtec_train,
    plt,
    save,
)
from subspacead.core.snn import (  # noqa: E402
    configure_neurons,
    convert_dinov2_to_snn,
    layerwise_calibrate,
    set_exact_simulation,
    set_snn_mode,
    spiking_nodes,
)

VIZ = 112  # resolution of the stored maps


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="datasets/mvtec-ad")
    p.add_argument("--model_ckpt", default="facebook/dinov2-with-registers-base")
    p.add_argument("--image_res", type=int, default=448)
    p.add_argument("--categories", default="cable,transistor")
    p.add_argument("--snn_T", type=int, default=32)
    p.add_argument("--attn_t_scale", type=float, default=4.0)
    p.add_argument("--ad_layers", default="4,5,6,7,8,9", help="hidden_states indices (= main.py --layers -4..-9)")
    p.add_argument("--pca_ev", type=float, default=0.99)
    p.add_argument("--calib_per_category", type=int, default=2)
    p.add_argument("--max_cases", type=int, default=6, help="failure cases plotted per kind (FP / FN)")
    p.add_argument("--out_dir", default="results/snn_failure_cases")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def best_f1_threshold(labels, score):
    p, r, t = precision_recall_curve(labels, score)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.nanargmax(f1))])


def gt_mask(root, cat, path, res):
    p = Path(path)
    if p.parent.name == "good":
        return np.zeros((res, res), bool)
    m = cv2.imread(os.path.join(root, cat, "ground_truth", p.parent.name, f"{p.stem}_mask.png"), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(m, (res, res), interpolation=cv2.INTER_NEAREST) > 0


class Runner:
    """Runs the converted model as ANN or SNN and returns patch tokens."""

    def __init__(self, model, n_drop, ad_layers):
        self.model, self.n_drop, self.ad_layers = model, n_drop, ad_layers

    @torch.no_grad()
    def __call__(self, px, snn):
        set_snn_mode(self.model, "snn" if snn else "ann")
        hs = torch.stack(self.model(pixel_values=px, output_hidden_states=True).hidden_states)
        hs = hs[:, :, self.n_drop :]  # (L+1, B, P, C)
        return hs, hs[self.ad_layers].mean(0)


@torch.no_grad()
def fit_pca(run, prep, train, ev):
    """Streaming covariance PCA for ANN and SNN features (one pass, both models)."""
    stats = {m: [0, None, None] for m in ("ann", "snn")}
    for i in tqdm(range(0, len(train), 4), desc="train", leave=False):
        px = prep(train[i : i + 4])
        for m in stats:
            f = run(px, m == "snn")[1].reshape(-1, run.model.config.hidden_size).double()
            st = stats[m]
            st[0] += f.shape[0]
            st[1] = f.sum(0) if st[1] is None else st[1] + f.sum(0)
            st[2] = f.T @ f if st[2] is None else st[2] + f.T @ f
    pcas = {}
    for m, (n, s1, s2) in stats.items():
        mu = s1 / n
        cov = s2 / n - torch.outer(mu, mu)
        evals, evecs = torch.linalg.eigh(cov)
        evals, evecs = evals.flip(0), evecs.flip(1)
        k = int((torch.cumsum(evals, 0) / evals.sum() < ev).sum().item()) + 1
        pcas[m] = (mu, evecs[:, :k])
    return pcas


@torch.no_grad()
def score_test(run, prep, test, pcas, grid, res):
    """Anomaly maps / image scores for both models, plus ANN-vs-SNN divergence."""
    out = {m: {"maps": [], "scores": []} for m in pcas}
    block_err, ad_err, ann_norm = [], [], []
    for i in tqdm(range(0, len(test), 4), desc="test", leave=False):
        px = prep(test[i : i + 4])
        hs = {}
        for m, (mu, V) in pcas.items():
            h, f = run(px, m == "snn")
            hs[m] = (h, f)
            xc = f.double() - mu
            resid = (xc - xc @ V @ V.T).norm(dim=-1).reshape(-1, *grid).float().cpu().numpy()
            for r in resid:
                big = cv2.GaussianBlur(cv2.resize(r, (res, res)), (0, 0), 4)
                flat = np.sort(big.ravel())
                out[m]["scores"].append(float(flat[-flat.size // 100 :].mean()))
                out[m]["maps"].append(cv2.resize(big, (VIZ, VIZ), interpolation=cv2.INTER_AREA))
        (ha, fa), (hn, fn) = hs["ann"], hs["snn"]
        cos_b = torch.nn.functional.cosine_similarity(ha, hn, dim=-1)  # (L+1, B, P)
        block_err.append((1 - cos_b).permute(1, 0, 2).reshape(cos_b.shape[1], cos_b.shape[0], *grid).cpu().numpy())
        ad_err.append((1 - torch.nn.functional.cosine_similarity(fa, fn, dim=-1)).reshape(-1, *grid).cpu().numpy())
        ann_norm.append(fa.norm(dim=-1).reshape(-1, *grid).cpu().numpy())
    for m in out:
        out[m]["maps"] = np.stack(out[m]["maps"])
        out[m]["scores"] = np.array(out[m]["scores"])
    return out, np.concatenate(block_err), np.concatenate(ad_err), np.concatenate(ann_norm)


def zmap(m, ref):
    return (m - ref.mean()) / (ref.std() + 1e-8)


def axis_img(ax, arr, title=None, **kw):
    ax.imshow(arr, **kw)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8)


def analyze_category(cat, run, prep, args, grid):
    train = mvtec_train(args.data_root, cat)
    test = mvtec_test(args.data_root, cat)
    types = np.array([Path(p).parent.name for p in test])
    labels = (types != "good").astype(int)
    pcas = fit_pca(run, prep, train, args.pca_ev)
    res, block_err, ad_err, ann_norm = score_test(run, prep, test, pcas, grid, args.image_res)
    # In-sample scores of normal training images (same PCA they were fit on).
    train_sub = train[:: max(1, len(train) // 48)]
    res_tr = score_test(run, prep, train_sub, pcas, grid, args.image_res)[0]

    s_a, s_s = res["ann"]["scores"], res["snn"]["scores"]
    m_a, m_s = res["ann"]["maps"], res["snn"]["maps"]
    t_a, t_s = best_f1_threshold(labels, s_a), best_f1_threshold(labels, s_s)
    p_a, p_s = (s_a >= t_a).astype(int), (s_s >= t_s).astype(int)
    ok_a, ok_s = p_a == labels, p_s == labels
    fail = np.where(ok_a & ~ok_s)[0]
    fp = fail[labels[fail] == 0]
    fn = fail[labels[fail] == 1]
    # rank by how badly the SNN gets them wrong (distance past its threshold, in SNN score std)
    fp = fp[np.argsort(-(s_s[fp] - t_s))]
    fn = fn[np.argsort(-(t_s - s_s[fn]))]
    both_ok = np.where(ok_a & ok_s)[0]
    summary = {
        "image_auroc_ann": float(roc_auc_score(labels, s_a)),
        "image_auroc_snn": float(roc_auc_score(labels, s_s)),
        "pca_k_ann": int(pcas["ann"][1].shape[1]),
        "pca_k_snn": int(pcas["snn"][1].shape[1]),
        "snn_only_FP": int(len(fp)),
        "snn_only_FN": int(len(fn)),
        "ann_only_errors": int((~ok_a & ok_s).sum()),
        "fail_types": {t: int((types[fail] == t).sum()) for t in sorted(set(types[fail]))},
        # generalization gap of normal images: test-good vs train (in-sample) score,
        # in units of the train score std
        "good_gap_ann": float((s_a[labels == 0].mean() - res_tr["ann"]["scores"].mean()) / res_tr["ann"]["scores"].std()),
        "good_gap_snn": float((s_s[labels == 0].mean() - res_tr["snn"]["scores"].mean()) / res_tr["snn"]["scores"].std()),
    }
    logging.info(f"{cat}: {summary}")

    # ------------------------------------------------------------- F1: score scatter
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    kinds = ["good"] + sorted(set(types) - {"good"})
    for k, t in enumerate(kinds):
        sel = types == t
        ax.scatter(s_a[sel], s_s[sel], s=26 if t == "good" else 18, color=CATEGORICAL[k % 8], marker="o" if t == "good" else "^",
                   label=t, zorder=3 if t == "good" else 2, edgecolors="none")
    ax.scatter(s_a[fail], s_s[fail], s=90, facecolors="none", edgecolors=INK, lw=1.0, label="SNN-only failure", zorder=4)
    ax.axvline(t_a, color=INK_2, ls="--", lw=1)
    ax.axhline(t_s, color=INK_2, ls="--", lw=1)
    ax.set(xlabel=f"ANN image score (threshold {t_a:.2f})", ylabel=f"SNN image score (threshold {t_s:.2f})",
           title=f"{cat}: per-image scores, ANN vs SNN (AUROC {summary['image_auroc_ann']:.3f} → {summary['image_auroc_snn']:.3f})")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
    ax = axes[1]
    bins = np.linspace(min(s_s.min(), s_a.min()), max(s_s.max(), s_a.max()), 45)
    for m, sc, ls in (("ANN", s_a, "-"), ("SNN", s_s, "--")):
        ax.hist(sc[labels == 0], bins=bins, histtype="step", lw=1.6, ls=ls, color=CATEGORICAL[0], label=f"{m} good")
        ax.hist(sc[labels == 1], bins=bins, histtype="step", lw=1.6, ls=ls, color=CATEGORICAL[1], label=f"{m} defect")
    ax.set(xlabel="image score", ylabel="images", title="Score distributions (solid ANN, dashed SNN)")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    save(fig, args.out_dir, f"{cat}_F1_score_scatter.png")

    # ------------------------------------------------------------- F2: failure gallery
    cases = [(i, "FP") for i in fp[: args.max_cases]] + [(i, "FN") for i in fn[: args.max_cases]]
    if cases:
        lo_a, hi_a = np.percentile(m_a, 1), np.percentile(m_a, 99.9)
        lo_s, hi_s = np.percentile(m_s, 1), np.percentile(m_s, 99.9)
        err_lo, err_hi = np.percentile(ad_err, 2), np.percentile(ad_err, 99.5)
        fig, axes = plt.subplots(len(cases), 5, figsize=(13.5, 2.75 * len(cases)), squeeze=False)
        for r, (i, kind) in enumerate(cases):
            img = cv2.resize(prep.display(test[i]), (VIZ, VIZ))
            gt = gt_mask(args.data_root, cat, test[i], VIZ)
            what = "good flagged as defect" if kind == "FP" else "defect missed"
            dz = zmap(m_s[i], m_s) - zmap(m_a[i], m_a)
            err = cv2.resize(ad_err[i], (VIZ, VIZ), interpolation=cv2.INTER_NEAREST)
            panels = [
                (f"{types[i]} · {kind}: {what}", img, {}),
                (f"ANN map · {s_a[i]:.2f} (thr {t_a:.2f}) ✓", m_a[i], {"cmap": SEQ, "vmin": lo_a, "vmax": hi_a}),
                (f"SNN map · {s_s[i]:.2f} (thr {t_s:.2f}) ✗", m_s[i], {"cmap": SEQ, "vmin": lo_s, "vmax": hi_s}),
                ("SNN − ANN map (z-scored)", dz, {"cmap": "RdBu_r", "vmin": -4, "vmax": 4}),
                ("feature drift 1 − cos(ANN, SNN)\n(AD layers, per patch)", err, {"cmap": SEQ, "vmin": err_lo, "vmax": err_hi}),
            ]
            for c, (title, arr, kw) in enumerate(panels):
                axis_img(axes[r, c], arr, title, **kw)
                if gt.any():
                    axes[r, c].contour(gt, levels=[0.5], colors=[NEG], linewidths=1.0)
        fig.suptitle(f"{cat}: SNN-only failures ({len(fp)} FP, {len(fn)} FN; worst {args.max_cases} of each shown). Red contour = GT defect.",
                     color=INK, fontsize=11, x=0.01, ha="left", y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / len(cases)))
        save(fig, args.out_dir, f"{cat}_F2_failure_gallery.png")

    # ------------------------------------------------------------- F3: where do features diverge? (blocks)
    L = block_err.shape[1] - 1
    groups = {
        "good, SNN false alarm": fp,
        "good, both correct": both_ok[labels[both_ok] == 0],
        "defect, SNN missed": fn,
        "defect, both correct": both_ok[labels[both_ok] == 1],
    }
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    for k, (name, idx) in enumerate(groups.items()):
        if len(idx) == 0:
            continue
        curve = block_err[idx][:, 1:].mean((2, 3))  # (n, L)
        ax.plot(range(1, L + 1), curve.mean(0), marker="o", ms=4, color=CATEGORICAL[k], ls="-" if "both" not in name else "--",
                label=f"{name} (n={len(idx)})")
    ax.set(xlabel="block", ylabel="mean 1 − cos(ANN, SNN) over patches", title="Feature drift per block, by outcome", yscale="log")
    ax.legend(loc="upper left", fontsize=7)
    # spatial drift across blocks for the worst failure
    ax = axes[1]
    ax.axis("off")
    worst = (list(fp[:1]) + list(fn[:1]))[:1]
    if worst:
        i = worst[0]
        sub = fig.add_gridspec(2, 7, left=0.47, right=0.99, top=0.88, bottom=0.08, wspace=0.05, hspace=0.25)
        a0 = fig.add_subplot(sub[0, 0])
        axis_img(a0, cv2.resize(prep.display(test[i]), (VIZ, VIZ)), f"{types[i]} (worst)")
        for b in range(1, L + 1):
            r_, c_ = divmod(b, 7)
            a = fig.add_subplot(sub[r_, c_])
            rel = block_err[i, b] / np.median(block_err[i, b])
            axis_img(a, rel, f"block {b}", cmap="RdBu_r", norm=LogNorm(1 / 3, 3))
        fig.text(0.47, 0.93, "Per-patch drift relative to the block median (red = drifts more than typical patch; log, 1/3x to 3x)",
                 fontsize=9, color=INK)
    save(fig, args.out_dir, f"{cat}_F3_drift_by_block.png")

    # ------------------------------------------------------------- F4: systematic spatial difference
    dz_all = np.stack([zmap(m_s[i], m_s) - zmap(m_a[i], m_a) for i in range(len(test))])
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]})
    ax = axes[4]
    for k, (m, sc_te) in enumerate((("ANN", s_a), ("SNN", s_s))):
        sc_tr = res_tr[m.lower()]["scores"]
        mu, sd = sc_tr.mean(), sc_tr.std()
        bins = np.linspace(-3, 15, 46)
        ax.hist((sc_tr - mu) / sd, bins=bins, histtype="step", lw=1.6, ls="--", color=CATEGORICAL[k], label=f"{m} train good (in-sample)")
        ax.hist((sc_te[labels == 0] - mu) / sd, bins=bins, histtype="step", lw=1.6, color=CATEGORICAL[k], label=f"{m} test good")
    ax.set(xlabel="image score, z-scored by the train scores", ylabel="images", title="Normal images: train vs test")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xticks([0, 5, 10, 15])
    ax.grid(True)
    ref = cv2.resize(prep.display(test[np.where(labels == 0)[0][0]]), (VIZ, VIZ))
    axis_img(axes[0], ref, "example good image")
    axis_img(axes[1], dz_all[labels == 0].mean(0), "mean SNN − ANN map · good test", cmap="RdBu_r", vmin=-2, vmax=2)
    axis_img(axes[2], dz_all[labels == 1].mean(0), "mean SNN − ANN map · defect test", cmap="RdBu_r", vmin=-2, vmax=2)
    axis_img(axes[3], ad_err[labels == 0].mean(0), "mean feature drift · good test", cmap=SEQ)
    fig.suptitle(f"{cat}: where the SNN differs from the ANN on average (red = SNN scores higher than ANN)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, f"{cat}_F4_mean_difference.png")

    # drift vs score change: are flipped images the high-drift ones?
    drift = ad_err.mean((1, 2))
    dscore = zmap(s_s, s_s[labels == 0]) - zmap(s_a, s_a[labels == 0])
    summary["corr_drift_vs_score_shift_good"] = float(np.corrcoef(drift[labels == 0], dscore[labels == 0])[0, 1])
    summary["mean_drift"] = {name: float(drift[idx].mean()) if len(idx) else None for name, idx in groups.items()}
    return summary


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.makedirs(args.out_dir, exist_ok=True)
    ad_layers = [int(x) for x in args.ad_layers.split(",")]

    prep = Preprocessor(args.model_ckpt, args.image_res)
    model = convert_dinov2_to_snn(AutoModel.from_pretrained(args.model_ckpt).eval().to(DEVICE))
    configure_neurons(model, t_scale={"attn": args.attn_t_scale})
    # Same calibration set as main.py --snn: 2 random normal train images per category.
    rng = random.Random(args.seed)
    calib = []
    for cat in sorted(p.name for p in Path(args.data_root).iterdir() if p.is_dir()):
        tr = mvtec_train(args.data_root, cat)
        calib += rng.sample(tr, min(args.calib_per_category, len(tr)))
    layerwise_calibrate(model, [prep(calib[i : i + 4]) for i in range(0, len(calib), 4)], args.snn_T)
    set_exact_simulation(model, False)
    for node in spiking_nodes(model).values():
        node.count_spikes = False
    run = Runner(model, 1 + getattr(model.config, "num_register_tokens", 0), ad_layers)
    grid = (args.image_res // model.config.patch_size,) * 2

    summary = {}
    for cat in args.categories.split(","):
        summary[cat] = analyze_category(cat, run, prep, args, grid)
        with open(os.path.join(args.out_dir, "failure_summary.json"), "w") as f:
            json.dump({"args": vars(args), "categories": summary}, f, indent=2)
    logging.info("done")


if __name__ == "__main__":
    main()

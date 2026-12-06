"""Which spiking nodes make the copper wire cores light up in cable SNN maps?

1. Hot patches: for every good test image, the patches where the full SNN's
   (z-scored) PCA residual exceeds the ANN's the most (top 3%).
2. Node-type ablation: only one node type spikes, the rest stays analog; the
   residual excess on the hot patches and the image AUROC are measured.
3. Saturation: fraction of neurons clamped at their maximum rate on hot
   patches vs the other foreground patches, per node type and block.
4. Conversion variants: max thresholds (no clipping), no expectation
   compensation, and more timesteps.

Usage:
    python tools/snn_core_attribution.py --out_dir results/snn_core_attribution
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
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snn_common import CATEGORICAL, DEVICE, INK, INK_2, NEG, SEQ, Preprocessor, mvtec_test, mvtec_train, plt, save  # noqa: E402
from subspacead.core.snn import (  # noqa: E402
    NODE_NAMES,
    calibrate_thresholds,
    configure_neurons,
    convert_dinov2_to_snn,
    get_snn_state,
    layerwise_calibrate,
    load_snn_state,
    set_exact_simulation,
    set_snn_mode,
    spiking_nodes,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="datasets/mvtec-ad")
    p.add_argument("--model_ckpt", default="facebook/dinov2-with-registers-base")
    p.add_argument("--image_res", type=int, default=448)
    p.add_argument("--category", default="cable")
    p.add_argument("--snn_T", type=int, default=32)
    p.add_argument("--attn_t_scale", type=float, default=4.0)
    p.add_argument("--ad_layers", default="4,5,6,7,8,9")
    p.add_argument("--hot_frac", type=float, default=0.03)
    p.add_argument("--out_dir", default="results/snn_core_attribution")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class Model:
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
        self.calib = [self.prep(calib[i : i + 4]) for i in range(0, len(calib), 4)]
        self.spiking = set(NODE_NAMES)
        self.sat_hook = None

    def calibrate(self, kind="layerwise", T=None, comp=True):
        T = T or self.args.snn_T
        configure_neurons(self.m, t_scale={"attn": self.args.attn_t_scale})
        if kind == "max":  # no clipping on the calibration set
            calibrate_thresholds(self.m, self.calib, 100.0, 100.0)
        else:
            layerwise_calibrate(self.m, self.calib, T, bias_correction=comp)
        set_exact_simulation(self.m, False)
        for n in self.nodes.values():
            n.count_spikes = False
        self.T = T

    @torch.no_grad()
    def feats(self, px, snn):
        set_snn_mode(self.m, "snn" if snn else "ann", T=self.T if snn else None)
        if snn:
            for n in self.nodes.values():
                if n.type not in self.spiking:
                    n.mode = "ann"
            if self.spiking != set(NODE_NAMES):  # compensation was fit for the full SNN
                for layer in self.m.encoder.layer:
                    layer.mlp.apply_comp = False
        hs = torch.stack(self.m(pixel_values=px, output_hidden_states=True).hidden_states)
        return hs[self.ad_layers].mean(0)[:, self.n_drop :]

    @torch.no_grad()
    def detector(self, train, test, snn):
        """Full-shot PCA residual: patch-level residual grids and image scores."""
        C = self.m.config.hidden_size
        n, s1, s2 = 0, torch.zeros(C, dtype=torch.float64, device=DEVICE), torch.zeros(C, C, dtype=torch.float64, device=DEVICE)
        for i in range(0, len(train), 4):
            f = self.feats(self.prep(train[i : i + 4]), snn).reshape(-1, C).double()
            n, s1, s2 = n + f.shape[0], s1 + f.sum(0), s2 + f.T @ f
        mu = s1 / n
        evals, evecs = torch.linalg.eigh(s2 / n - torch.outer(mu, mu))
        evals, evecs = evals.flip(0), evecs.flip(1)
        V = evecs[:, : int((torch.cumsum(evals, 0) / evals.sum() < 0.99).sum()) + 1]
        grids, scores = [], []
        res = self.args.image_res
        for i in range(0, len(test), 4):
            xc = self.feats(self.prep(test[i : i + 4]), snn).double() - mu
            r = (xc - xc @ V @ V.T).norm(dim=-1).reshape(-1, *self.grid).float().cpu().numpy()
            for g in r:
                grids.append(g)
                big = np.sort(cv2.GaussianBlur(cv2.resize(g, (res, res)), (0, 0), 4).ravel())
                scores.append(float(big[-big.size // 100 :].mean()))
        return np.stack(grids), np.array(scores)

    @torch.no_grad()
    def saturation(self, paths):
        """Per node: (B, P) fraction of saturated neurons and mean |x|/threshold per patch."""
        out = {n: [] for n in self.nodes}

        def make_hook(name):
            def hook(mod, inp, _):
                x = inp[0]
                thr = mod.threshold if mod.per_channel else mod.threshold.reshape(())
                steps, D = mod.steps, mod.max_spikes
                limit = thr * D * (steps + 0.5) / steps  # beyond this the count is clamped
                sat = (x.abs() >= limit).float()
                if mod.type == "attn":  # (B, H, Nq, Nk): per query token
                    sat = sat.mean((1, 3))
                else:
                    sat = sat.mean(-1)
                out[name].append(sat[:, self.n_drop :].cpu().numpy())

            return hook

        handles = [m.register_forward_hook(make_hook(n)) for n, m in self.nodes.items()]
        for i in range(0, len(paths), 4):
            self.feats(self.prep(paths[i : i + 4]), True)
        for h in handles:
            h.remove()
        return {n: np.concatenate(v).reshape(-1, *self.grid) for n, v in out.items()}


def zgrid(g, ref):
    return (g - np.median(ref)) / (ref.std() + 1e-8)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.makedirs(args.out_dir, exist_ok=True)
    M = Model(args)
    cat = args.category
    train = mvtec_train(args.data_root, cat)
    test = mvtec_test(args.data_root, cat)
    labels = np.array([Path(p).parent.name != "good" for p in test], int)
    good = np.where(labels == 0)[0]

    M.calibrate()
    base_state = get_snn_state(M.m)
    g_ann, s_ann = M.detector(train, test, snn=False)
    g_snn, s_snn = M.detector(train, test, snn=True)
    z_ann, z_snn = zgrid(g_ann, g_ann[good]), zgrid(g_snn, g_snn[good])

    # hot patches per good image: where the SNN residual exceeds the ANN residual most
    k = max(1, int(args.hot_frac * z_ann[0].size))
    diff = (z_snn - z_ann).reshape(len(test), -1)
    hot = np.zeros_like(diff, bool)
    for i in range(len(test)):
        hot[i, np.argsort(-diff[i])[:k]] = True
    hot = hot.reshape(z_ann.shape)
    # comparison set: other foreground patches (ANN residual above the image median), not hot
    fg = (g_ann > np.median(g_ann.reshape(len(test), -1), 1)[:, None, None]) & ~hot

    def excess(z):  # mean z-residual excess over the ANN on hot patches of good images
        return float(np.mean([(z[i] - z_ann[i])[hot[i]].mean() for i in good]))

    results = {"ANN": {"auroc": float(roc_auc_score(labels, s_ann)), "hot_excess": 0.0}}
    results[f"full SNN (T={args.snn_T})"] = {"auroc": float(roc_auc_score(labels, s_snn)), "hot_excess": excess(z_snn)}
    logging.info(results)

    # ---------------------------------------------- node-type ablation
    for t in tqdm(NODE_NAMES, desc="only one node type spikes"):
        M.spiking = {t}
        g, s = M.detector(train, test, snn=True)
        results[f"only {t}"] = {"auroc": float(roc_auc_score(labels, s)), "hot_excess": excess(zgrid(g, g[good]))}
        logging.info(f"only {t}: {results[f'only {t}']}")
    for t in ("gelu", "attn"):
        M.spiking = set(NODE_NAMES) - {t}
        g, s = M.detector(train, test, snn=True)
        results[f"all except {t}"] = {"auroc": float(roc_auc_score(labels, s)), "hot_excess": excess(zgrid(g, g[good]))}
        logging.info(f"all except {t}: {results[f'all except {t}']}")
    M.spiking = set(NODE_NAMES)

    # ---------------------------------------------- saturation on hot vs other patches (full SNN)
    load_snn_state(M.m, base_state)
    good_paths = [test[i] for i in good]
    sat = M.saturation(good_paths)
    hot_g, fg_g = hot[good], fg[good]
    sat_hot = np.array([[sat[f"layer{b}.{t}"][hot_g].mean() for t in NODE_NAMES] for b in range(len(M.m.encoder.layer))])
    sat_fg = np.array([[sat[f"layer{b}.{t}"][fg_g].mean() for t in NODE_NAMES] for b in range(len(M.m.encoder.layer))])

    # ---------------------------------------------- conversion variants
    variants = [("max threshold (no clipping)", dict(kind="max")), ("no expectation comp.", dict(comp=False)), (f"T={2 * args.snn_T}", dict(T=2 * args.snn_T))]
    for name, kw in tqdm(variants, desc="conversion variants"):
        M.calibrate(**kw)
        g, s = M.detector(train, test, snn=True)
        results[name] = {"auroc": float(roc_auc_score(labels, s)), "hot_excess": excess(zgrid(g, g[good]))}
        logging.info(f"{name}: {results[name]}")

    with open(os.path.join(args.out_dir, "core_attribution.json"), "w") as f:
        json.dump({"results": results, "sat_hot": sat_hot.tolist(), "sat_fg": sat_fg.tolist(), "args": vars(args)}, f, indent=2)

    # ---------------------------------------------- figures
    names = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, key, xl in ((axes[0], "hot_excess", "residual excess on hot patches (z, vs ANN)"), (axes[1], "auroc", f"image AUROC · {cat} (full-shot)")):
        vals = [results[n][key] for n in names]
        colors = [INK_2 if n in ("ANN",) or n.startswith("full") else CATEGORICAL[0] if n.startswith("only") else CATEGORICAL[2] if n.startswith("all") else CATEGORICAL[1] for n in names]
        ax.barh(y, vals, color=colors, height=0.7)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f" {v:.2f}", va="center", fontsize=7, color=INK_2)
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, names)
    axes[1].axvline(results["ANN"]["auroc"], color=INK, ls="--", lw=1)
    fig.suptitle(f"{cat}: which spiking nodes make the hot patches light up? (blue: only one type spikes, green: all but one, orange: conversion variants)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, "C1_node_attribution.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    vmax = max(sat_hot.max(), sat_fg.max()) * 100
    for ax, mat, title in ((axes[0], sat_hot * 100, "hot patches (wire cores)"), (axes[1], sat_fg * 100, "other foreground patches")):
        im = ax.imshow(mat, cmap=SEQ, aspect="auto", vmin=0, vmax=vmax)
        ax.set_title(f"% saturated neurons · {title}", fontsize=9.5)
    ratio = (sat_hot + 1e-6) / (sat_fg + 1e-6)
    im2 = axes[2].imshow(np.log2(ratio), cmap="RdBu_r", aspect="auto", vmin=-3, vmax=3)
    axes[2].set_title("log2(hot / other) saturation ratio", fontsize=9.5)
    for ax in axes:
        ax.set_xticks(range(len(NODE_NAMES)), NODE_NAMES)
        ax.set_yticks(range(sat_hot.shape[0]), [f"block {b + 1}" for b in range(sat_hot.shape[0])])
        ax.grid(False)
    fig.colorbar(im, ax=axes[:2], shrink=0.8, label="% neurons at max rate")
    fig.colorbar(im2, ax=axes[2], shrink=0.8, label="log2 ratio")
    fig.suptitle(f"{cat}: neuron saturation (clipping) on good test images, full SNN T={args.snn_T}", color=INK, fontsize=11, x=0.01, ha="left")
    save(fig, args.out_dir, "C2_saturation_hot_vs_other.png")

    # example hot masks to check they really are the wire cores
    ex = good[:: max(1, len(good) // 4)][:4]
    fig, axes = plt.subplots(1, len(ex), figsize=(3.2 * len(ex), 3.3))
    for ax, i in zip(axes, ex):
        img = cv2.resize(M.prep.display(test[i]), (224, 224))
        ax.imshow(img)
        ax.contour(cv2.resize(hot[i].astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST), levels=[0.5], colors=[NEG], linewidths=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle(f"hot patches (top {args.hot_frac:.0%} SNN-over-ANN residual) on good test images", color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, "C0_hot_patches.png")
    logging.info("done")


if __name__ == "__main__":
    main()

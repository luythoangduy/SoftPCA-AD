"""Variance-driven SNN / quantization hybrid for DINOv2.

Nodes whose ANN activations carry a large token-wise variance ratio
Var_tok(x) / E[x^2] become spiking (binary spikes over T steps); all other
nodes become single-step low-bit integer quantizers. The allocation is
compared against controls with the same budget (inverse and random
allocation) and against uniform SNN / uniform quantization, on feature
fidelity and on full-shot PCA anomaly detection.

Usage:
    python tools/snn_variance_allocation.py --out_dir results/snn_variance_alloc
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
    SEQ,
    Preprocessor,
    cos_rows,
    linear_cka,
    mvtec_test,
    mvtec_train,
    plt,
    save,
)
from subspacead.core.snn import (  # noqa: E402
    NODE_NAMES,
    configure_neurons,
    convert_dinov2_to_snn,
    layerwise_calibrate,
    set_exact_simulation,
    set_snn_mode,
    spiking_nodes,
)

CATEGORIES = "bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper".split(",")


# ============================================================================ variance-driven allocation


@torch.no_grad()
def activation_variance_ratios(model, pixel_batches):
    """Token-wise variance over total energy, Var_tok(x) / E[x^2] (pooled over
    channels), of every spiking node's input in the ANN. High = token-specific
    information, low = mostly a shared (mean) component."""
    stats = {}

    def hook(name):
        def fn(mod, inp):
            rows = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            s = stats.setdefault(name, [0.0, 0.0, 0])
            s[0], s[1], s[2] = s[0] + rows.sum(0), s[1] + rows.pow(2).sum(0), s[2] + rows.shape[0]

        return fn

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in spiking_nodes(model).items()]
    set_snn_mode(model, "ann")
    for pixel_values in pixel_batches:
        model(pixel_values=pixel_values)
    for h in handles:
        h.remove()
    ratios = {}
    for n, (s1, s2, cnt) in stats.items():
        mean, energy = s1 / cnt, s2 / cnt
        ratios[n] = ((energy - mean.pow(2)).clamp_min(0).sum() / energy.sum().clamp_min(1e-12)).item()
    return ratios


def allocate_by_variance(model, ratios, snn_frac, snn_steps, quant_bits, order="variance", seed=0):
    """The `snn_frac` of nodes with the largest variance ratio spike (binary
    spikes over `snn_steps` steps); all others become single-step integer
    quantizers with `quant_bits` bits (an integer IF neuron with one step and
    D = 2^(bits-1)-1, or 2^bits-1 for the non-negative attention map).
    `order` = "inverse" / "random" are controls. Returns the spiking nodes."""
    nodes = spiking_nodes(model)
    names = sorted(ratios, key=ratios.get, reverse=True)
    if order == "inverse":
        names = names[::-1]
    elif order == "random":
        g = torch.Generator().manual_seed(seed)
        names = [names[i] for i in torch.randperm(len(names), generator=g).tolist()]
    spiking = set(names[: round(snn_frac * len(names))])
    for name, node in nodes.items():
        if name in spiking:
            node.t_scale, node.max_spikes = 1.0, 1
        else:  # one step: round(T * t_scale) = 1 when T = snn_steps
            node.t_scale = 1.0 / snn_steps
            node.max_spikes = max(1, 2 ** (quant_bits - 1) - 1 if node.signed else 2**quant_bits - 1)
    return [n for n in nodes if n in spiking]


def node_bits(node):
    """Equivalent activation bit-width of a node's quantizer."""
    span = node.steps * node.max_spikes
    levels = 2 * span + 1 if node.signed else span + 1
    return float(np.log2(levels))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="datasets/mvtec-ad")
    p.add_argument("--model_ckpt", default="facebook/dinov2-with-registers-base")
    p.add_argument("--image_res", type=int, default=448)
    p.add_argument("--out_dir", default="results/snn_variance_alloc")
    p.add_argument("--snn_T", type=int, default=32, help="steps of the spiking nodes")
    p.add_argument("--quant_bits", type=int, default=4, help="bits of the single-step quantized nodes")
    p.add_argument("--fracs", default="0.25,0.5,0.75", help="fractions of nodes that spike")
    p.add_argument("--ad_categories", default="cable,transistor")
    p.add_argument("--ad_layers", default="4,5,6,7,8,9", help="hidden_states indices (= main.py --layers -4..-9)")
    p.add_argument("--calib_per_category", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.no_grad()
def hidden(model, px, snn):
    set_snn_mode(model, "snn" if snn else "ann")
    return torch.stack(model(pixel_values=px, output_hidden_states=True).hidden_states)


@torch.no_grad()
def pca_ad(model, prep, train, test, labels, ad_layers, n_drop, grid, res, snn, ev=0.99):
    """Full-shot PCA reconstruction AD (SubspaceAD-style, GPU covariance PCA)."""

    def feats(paths):
        out = []
        for i in range(0, len(paths), 4):
            h = hidden(model, prep(paths[i : i + 4]), snn)
            out.append(h[ad_layers].mean(0)[:, n_drop:].double())
        return torch.cat(out)  # (B, P, C)

    ftr = feats(train).reshape(-1, model.config.hidden_size)
    mu = ftr.mean(0)
    cov = (ftr - mu).T @ (ftr - mu) / ftr.shape[0]
    evals, evecs = torch.linalg.eigh(cov)
    evals, evecs = evals.flip(0), evecs.flip(1)
    k = int((torch.cumsum(evals, 0) / evals.sum() < ev).sum().item()) + 1
    V = evecs[:, :k]
    del ftr
    fte = feats(test)
    Xc = fte - mu
    resid = (Xc - Xc @ V @ V.T).norm(dim=-1).reshape(len(test), *grid).float().cpu().numpy()
    maps = np.stack([cv2.GaussianBlur(cv2.resize(r, (res, res)), (0, 0), 4) for r in resid])
    flat = maps.reshape(len(test), -1)
    score = np.sort(flat, 1)[:, -flat.shape[1] // 100 :].mean(1)
    small = np.stack([cv2.resize(m, (VIZ_RES, VIZ_RES), interpolation=cv2.INTER_AREA) for m in maps])
    return float(roc_auc_score(labels, score)), k, score, small


VIZ_RES = 160


def best_f1_threshold(labels, score):
    p, r, t = precision_recall_curve(labels, score)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.nanargmax(f1))])


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    ad_layers = [int(x) for x in args.ad_layers.split(",")]
    fracs = [float(f) for f in args.fracs.split(",")]

    prep = Preprocessor(args.model_ckpt, args.image_res)
    model = convert_dinov2_to_snn(AutoModel.from_pretrained(args.model_ckpt).eval().to(DEVICE))
    set_exact_simulation(model, False)
    for node in spiking_nodes(model).values():
        node.count_spikes = False
    nodes = spiking_nodes(model)
    n_layers = len(model.encoder.layer)
    n_drop = 1 + getattr(model.config, "num_register_tokens", 0)
    grid = (args.image_res // model.config.patch_size,) * 2

    calib_paths, eval_paths = [], []
    for cat in CATEGORIES:
        calib_paths += rng.sample(mvtec_train(args.data_root, cat), args.calib_per_category)
        eval_paths += rng.sample([p for p in mvtec_test(args.data_root, cat) if Path(p).parent.name != "good"], 1)
    calib = [prep(calib_paths[i : i + 4]) for i in range(0, len(calib_paths), 4)]
    ev_px = [prep(eval_paths[i : i + 4]) for i in range(0, len(eval_paths), 4)]

    # ---- 1. variance ratios of the ANN activations
    ratios = activation_variance_ratios(model, calib)
    with torch.no_grad():
        acts = {}
        x = calib[0][:1]
        set_snn_mode(model, "ann", record=True)
        model(pixel_values=x)
        acts = {n: m.last_in.numel() for n, m in nodes.items()}  # activations per image
        set_snn_mode(model, "ann", record=False)
    logging.info("variance ratios computed")

    # ---- 2. configurations (same per-node quantizer families, different allocations)
    configs = [("uniform SNN", "variance", 1.0), ("uniform SNN, attn x4", "uniform_attn4", 1.0), (f"uniform INT{args.quant_bits}", "variance", 0.0)]
    for f in fracs:
        configs += [(f"variance top {f:.0%}", "variance", f), (f"inverse {f:.0%}", "inverse", f), (f"random {f:.0%}", "random", f)]

    h_ann = [hidden(model, px, False)[:, :, n_drop:] for px in ev_px]
    ad_sets = []
    for cat in args.ad_categories.split(","):
        test = mvtec_test(args.data_root, cat)
        ad_sets.append((cat, mvtec_train(args.data_root, cat), test, np.array([Path(p).parent.name != "good" for p in test], int)))
    results = {"ANN": {}}
    per_image = {}  # (config, category) -> (scores, small maps)
    for cat, train, test, labels in ad_sets:
        auc, _, sc, mp = pca_ad(model, prep, train, test, labels, ad_layers, n_drop, grid, args.image_res, snn=False)
        results["ANN"][f"auroc.{cat}"] = auc
        per_image[("ANN", cat)] = (sc, mp)
    logging.info(f"ANN: {results['ANN']}")

    allocations = {}
    for name, order, frac in tqdm(configs, desc="configs"):
        if order == "uniform_attn4":  # best recipe of the full MVTec benchmark
            configure_neurons(model, t_scale={"attn": 4})
            spiking = list(nodes)
        else:
            configure_neurons(model)
            spiking = allocate_by_variance(model, ratios, frac, args.snn_T, args.quant_bits, order=order, seed=args.seed)
        allocations[name] = spiking
        layerwise_calibrate(model, calib, args.snn_T)
        cos_last, cos_ad = [], []
        A, S = [], []
        for px, ha in zip(ev_px, h_ann):
            hs = hidden(model, px, True)[:, :, n_drop:]
            cos_last.append(cos_rows(ha[-1], hs[-1]).mean().item())
            fa, fs = ha[ad_layers].mean(0), hs[ad_layers].mean(0)
            cos_ad.append(cos_rows(fa, fs).mean().item())
            A.append(fa.reshape(-1, fa.shape[-1]))
            S.append(fs.reshape(-1, fs.shape[-1]))
        tot = sum(acts.values())
        r = {
            "n_spiking_nodes": len(spiking),
            "bits_per_activation": sum(node_bits(m) * acts[n] for n, m in nodes.items()) / tot,
            "bits_per_node": float(np.mean([node_bits(m) for m in nodes.values()])),
            "spiking_activation_share": sum(acts[n] for n in spiking) / tot,
            "latency_steps": max(m.steps for m in nodes.values()),
            "cos_last": float(np.mean(cos_last)),
            "cos_ad_layers": float(np.mean(cos_ad)),
            "cka_ad_layers": linear_cka(torch.cat(A), torch.cat(S)),
        }
        for cat, train, test, labels in ad_sets:
            r[f"auroc.{cat}"], r[f"pca_k.{cat}"], sc, mp = pca_ad(model, prep, train, test, labels, ad_layers, n_drop, grid, args.image_res, snn=True)
            per_image[(name, cat)] = (sc, mp)
        results[name] = r
        logging.info(f"{name}: {r}")
        with open(os.path.join(args.out_dir, "variance_alloc_metrics.json"), "w") as f:
            json.dump({"ratios": ratios, "results": results, "allocations": allocations, "args": vars(args)}, f, indent=2)

    plot(ratios, results, allocations, configs, fracs, n_layers, args)
    plot_failures(results, per_image, ad_sets, configs, prep, args)


def plot(ratios, results, allocations, configs, fracs, n_layers, args):
    # ---- Fig V1: variance ratio map + which nodes spike
    mat = np.array([[ratios[f"layer{i}.{t}"] for t in NODE_NAMES] for i in range(n_layers)])
    fig, axes = plt.subplots(1, len(fracs) + 1, figsize=(5.2 * (len(fracs) + 1), 5.6), constrained_layout=True)
    im = axes[0].imshow(mat, cmap=SEQ, aspect="auto", vmin=0, vmax=1)
    axes[0].set_title("Activation variance ratio  Var_tok(x) / E[x²]\n(ANN, calibration images)", fontsize=9.5)
    fig.colorbar(im, ax=axes[0], shrink=0.8)
    for k, f in enumerate(fracs):
        ax = axes[k + 1]
        chosen = set(allocations[f"variance top {f:.0%}"])
        sel = np.array([[f"layer{i}.{t}" in chosen for t in NODE_NAMES] for i in range(n_layers)], float)
        ax.imshow(sel, cmap=SEQ, aspect="auto", vmin=0, vmax=1.6)
        for i in range(n_layers):
            for j, t in enumerate(NODE_NAMES):
                ax.text(j, i, "SNN" if sel[i, j] else f"INT{args.quant_bits}", ha="center", va="center", fontsize=6.5, color="#fcfcfb" if sel[i, j] else INK_2)
        ax.set_title(f"Variance top {f:.0%}: spiking (T={args.snn_T}) vs INT{args.quant_bits}", fontsize=9.5)
    for ax in axes:
        ax.set_xticks(range(len(NODE_NAMES)), NODE_NAMES)
        ax.set_yticks(range(n_layers), [f"block {i + 1}" for i in range(n_layers)])
        ax.grid(False)
    save(fig, args.out_dir, "figV1_variance_allocation.png")

    # ---- Fig V2: fidelity vs bit budget, and AD
    style = {"variance": (CATEGORICAL[0], "o"), "inverse": (CATEGORICAL[1], "s"), "random": (CATEGORICAL[2], "^"), "uniform": (INK_2, "D")}
    keys = [("cos_ad_layers", "cosine(ANN, SNN) · AD features"), ("cka_ad_layers", "linear CKA · AD features")]
    keys += [(k, f"image AUROC · {k.split('.')[1]} (full-shot)") for k in results["ANN"]]
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4.2), squeeze=False)
    for ax, (key, ylab) in zip(axes[0], keys):
        for name, order, frac in configs:
            r = results[name]
            fam = "uniform" if name.startswith("uniform") else order
            c, m = style[fam]
            ax.scatter(r["bits_per_activation"], r[key], color=c, marker=m, s=60, zorder=3)
            ax.annotate(name, (r["bits_per_activation"], r[key]), textcoords="offset points", xytext=(5, 3), fontsize=7, color=INK_2)
        if key in results["ANN"]:
            ax.axhline(results["ANN"][key], color=INK, ls="--", lw=1.2)
        ax.set(xlabel="equivalent bits per activation (weighted)", ylabel=ylab)
    for fam, (c, m) in style.items():
        axes[0, 0].scatter([], [], color=c, marker=m, label=fam)
    axes[0, 0].legend(loc="lower right")
    fig.suptitle(f"Variance-driven SNN (T={args.snn_T}) / INT{args.quant_bits} hybrid vs controls (dashed = ANN)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, "figV2_fidelity_and_ad_vs_bits.png")


def plot_failures(results, per_image, ad_sets, configs, prep, args, max_cases=8):
    """Image-level failure cases: misclassified by the SNN at its best-F1
    threshold although the ANN classifies them correctly at its own."""
    cats = [c for c, *_ in ad_sets]
    var_names = [n for n, o, f in configs if o == "variance" and not n.startswith("uniform")]
    best = max(var_names, key=lambda n: np.mean([results[n][f"auroc.{c}"] for c in cats]))
    shown = [best, "uniform SNN, attn x4"]
    summary = {}
    for cat, train, test, labels in ad_sets:
        types = np.array([Path(p).parent.name for p in test])
        s_ann, m_ann = per_image[("ANN", cat)]
        thr_ann = best_f1_threshold(labels, s_ann)
        pred_ann = (s_ann >= thr_ann).astype(int)

        # score distributions
        fig, axes = plt.subplots(1, 1 + len(shown), figsize=(5.2 * (1 + len(shown)), 3.6))
        for ax, name in zip(axes, ["ANN"] + shown):
            sc = per_image[(name, cat)][0]
            thr = best_f1_threshold(labels, sc)
            bins = np.linspace(sc.min(), sc.max(), 40)
            ax.hist(sc[labels == 0], bins=bins, color=CATEGORICAL[0], alpha=0.65, label="good")
            ax.hist(sc[labels == 1], bins=bins, color=CATEGORICAL[1], alpha=0.65, label="defect")
            ax.axvline(thr, color=INK, ls="--", lw=1.2, label="best-F1 threshold")
            ax.set(title=f"{name} · AUROC {roc_auc_score(labels, sc):.3f}", xlabel="image score (mean top-1% of map)", ylabel="images")
        axes[0].legend(loc="upper right")
        fig.suptitle(f"{cat}: image-score distributions, good vs defect", color=INK, fontsize=12, x=0.01, ha="left")
        fig.tight_layout()
        save(fig, args.out_dir, f"figV3_score_hist_{cat}.png")

        for name in shown:
            s_snn, m_snn = per_image[(name, cat)]
            thr_snn = best_f1_threshold(labels, s_snn)
            pred_snn = (s_snn >= thr_snn).astype(int)
            fail = np.where((pred_snn != labels) & (pred_ann == labels))[0]
            # rank by how far past the SNN threshold the wrong decision is
            margin = np.abs(s_snn[fail] - thr_snn) / (s_snn.std() + 1e-8)
            fail = fail[np.argsort(-margin)]
            n_fp = int(((pred_snn == 1) & (labels == 0) & (pred_ann == 0)).sum())
            n_fn = int(((pred_snn == 0) & (labels == 1) & (pred_ann == 1)).sum())
            summary[f"{cat} · {name}"] = {
                "snn_only_FP": n_fp,
                "snn_only_FN": n_fn,
                "fail_types": {t: int((types[fail] == t).sum()) for t in sorted(set(types[fail]))},
            }
            cases = fail[:max_cases]
            if len(cases) == 0:
                continue
            lo_a, hi_a = np.percentile(m_ann, 1), np.percentile(m_ann, 99.9)
            lo_s, hi_s = np.percentile(m_snn, 1), np.percentile(m_snn, 99.9)
            fig, axes = plt.subplots(len(cases), 4, figsize=(11, 2.75 * len(cases)), squeeze=False)
            for r, i in enumerate(cases):
                img = cv2.resize(prep.display(test[i]), (VIZ_RES, VIZ_RES))
                gt = gt_mask_small(args.data_root, cat, test[i])
                kind = "FP (good flagged)" if labels[i] == 0 else "FN (defect missed)"
                panels = [
                    (f"{types[i]} · {kind}", img, {}),
                    (f"ANN map · score {s_ann[i]:.2f} (thr {thr_ann:.2f})", m_ann[i], {"cmap": SEQ, "vmin": lo_a, "vmax": hi_a}),
                    (f"SNN map · score {s_snn[i]:.2f} (thr {thr_snn:.2f})", m_snn[i], {"cmap": SEQ, "vmin": lo_s, "vmax": hi_s}),
                    ("SNN minus ANN (z-scored maps)", zdiff(m_snn[i], m_ann[i], m_snn, m_ann), {"cmap": "RdBu_r", "vmin": -4, "vmax": 4}),
                ]
                for c, (title, arr, kw) in enumerate(panels):
                    ax = axes[r, c]
                    ax.imshow(arr, **kw)
                    if gt.any():
                        ax.contour(gt, levels=[0.5], colors=["#e34948"], linewidths=1.0)
                    ax.set_title(title, fontsize=8)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.grid(False)
            fig.suptitle(
                f"{cat} · {name}: SNN-only failures ({n_fp} FP, {n_fn} FN; top {len(cases)} by margin), red contour = GT defect",
                color=INK,
                fontsize=11,
                x=0.01,
                ha="left",
            )
            fig.tight_layout()
            save(fig, args.out_dir, f"figV4_failures_{cat}_{name.replace(' ', '_').replace('%', 'pct')}.png")
    with open(os.path.join(args.out_dir, "failure_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logging.info(f"failure summary: {summary}")


def gt_mask_small(root, cat, path):
    p = Path(path)
    if p.parent.name == "good":
        return np.zeros((VIZ_RES, VIZ_RES), bool)
    m = cv2.imread(os.path.join(root, cat, "ground_truth", p.parent.name, f"{p.stem}_mask.png"), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(m, (VIZ_RES, VIZ_RES), interpolation=cv2.INTER_NEAREST) > 0


def zdiff(a, b, all_a, all_b):
    """Difference of two maps after z-scoring each by its model's test-set statistics."""
    return (a - all_a.mean()) / (all_a.std() + 1e-8) - (b - all_b.mean()) / (all_b.std() + 1e-8)


if __name__ == "__main__":
    main()

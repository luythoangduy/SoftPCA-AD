"""Compares ANN-to-SNN conversion recipes for DINOv2 across timesteps.

For each backbone and recipe, reports how close the SNN features stay to the
ANN (patch cosine at the last block and at the anomaly-detection layers), the
number of spikes per image, and the downstream PCA-reconstruction anomaly
detection AUROC on an MVTec AD category.

Usage:
    python tools/snn_recipe_comparison.py --out_dir results/snn_dinov2/recipes
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snn_common import (  # noqa: E402
    CATEGORICAL,
    DEVICE,
    INK,
    INK_2,
    Preprocessor,
    cos_rows,
    gt_mask,
    mvtec_test,
    mvtec_train,
    plt,
    save,
)
from subspacead.core.snn import (  # noqa: E402
    calibrate_thresholds,
    configure_neurons,
    convert_dinov2_to_snn,
    layerwise_calibrate,
    reset_spike_stats,
    set_exact_simulation,
    set_snn_mode,
    spiking_nodes,
)

import cv2  # noqa: E402

# name -> (calibration, bias_comp, max_spikes, t_scale, analog node types)
RECIPES = {
    "percentile θ (naive)": ("percentile", False, 1, {}, ()),
    "layer-wise MSE θ": ("layerwise", False, 1, {}, ()),
    "+ expectation comp.": ("layerwise", True, 1, {}, ()),
    "+ 4× timesteps for attn": ("layerwise", True, 1, {"attn": 4}, ()),
    "+ analog attn map": ("layerwise", True, 1, {}, ("attn",)),
    "I-LIF D=4 (+comp.)": ("layerwise", True, 4, {}, ()),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="datasets/mvtec-ad")
    p.add_argument("--models", default="facebook/dinov2-base,facebook/dinov2-with-registers-base")
    p.add_argument("--out_dir", default="results/snn_dinov2/recipes")
    p.add_argument("--image_res", type=int, default=224)
    p.add_argument("--timesteps", default="2,4,8,16,32")
    p.add_argument("--recipes", default=",".join(RECIPES), help="comma-separated subset of recipe names")
    p.add_argument("--calib_per_category", type=int, default=2)
    p.add_argument("--eval_per_category", type=int, default=1)
    p.add_argument("--ad_categories", default="bottle,hazelnut,screw", help="AUROCs are averaged over these")
    p.add_argument("--ad_k_shot", type=int, default=16)
    p.add_argument("--ad_layers", default="4,5,6,7,8,9")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


CATEGORIES = "bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper".split(",")


@torch.no_grad()
def run(model, px, mode, T=None, analog=()):
    set_snn_mode(model, mode, T=T)
    if mode == "snn":
        for node in spiking_nodes(model).values():
            if node.type in analog:
                node.mode = "ann"
    return torch.stack(model(pixel_values=px, output_hidden_states=True).hidden_states)


def ad_eval(model, prep, train, test, labels, gts, mode, T, analog, ad_layers, n_drop, grid, res):
    def feats(paths):
        out = []
        for k in range(0, len(paths), 8):
            h = run(model, prep(paths[k : k + 8]), mode, T, analog)
            out.append(h[ad_layers].mean(0)[:, n_drop:].cpu().numpy())
        return np.concatenate(out)

    ftr = feats(train)
    pca = PCA(n_components=0.99, svd_solver="full").fit(ftr.reshape(-1, ftr.shape[-1]))
    fte = feats(test)
    X = fte.reshape(-1, fte.shape[-1])
    resid = np.linalg.norm(X - pca.inverse_transform(pca.transform(X)), axis=1).reshape(len(test), *grid)
    maps = np.stack([cv2.GaussianBlur(cv2.resize(r.astype(np.float32), (res, res)), (0, 0), 4) for r in resid])
    flat = maps.reshape(len(test), -1)
    img = np.sort(flat, 1)[:, -max(1, flat.shape[1] // 100) :].mean(1)
    return float(roc_auc_score(labels, img)), float(roc_auc_score(gts.reshape(-1), maps.reshape(-1)))


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    Ts = [int(t) for t in args.timesteps.split(",")]
    recipes = {k: RECIPES[k] for k in args.recipes.split(",")}
    ad_layers = [int(x) for x in args.ad_layers.split(",")]

    calib_paths, eval_paths = [], []
    for cat in CATEGORIES:
        tr = mvtec_train(args.data_root, cat)
        calib_paths += list(rng.choice(tr, args.calib_per_category, replace=False))
        te = [p for p in mvtec_test(args.data_root, cat) if Path(p).parent.name != "good"]
        eval_paths += list(rng.choice(te, args.eval_per_category, replace=False))
    ad_sets = []
    for cat in args.ad_categories.split(","):
        test = mvtec_test(args.data_root, cat)
        ad_sets.append(
            {
                "cat": cat,
                "train": list(rng.choice(mvtec_train(args.data_root, cat), args.ad_k_shot, replace=False)),
                "test": test,
                "labels": np.array([Path(p).parent.name != "good" for p in test], int),
            }
        )

    results = {}
    for ckpt in args.models.split(","):
        logging.info(f"=== {ckpt}")
        prep = Preprocessor(ckpt, args.image_res)
        model = convert_dinov2_to_snn(AutoModel.from_pretrained(ckpt).eval().to(DEVICE))
        set_exact_simulation(model, False)  # closed form == IF loop for constant input
        n_drop = 1 + getattr(model.config, "num_register_tokens", 0)
        grid = (args.image_res // model.config.patch_size,) * 2
        for a in ad_sets:
            a["gts"] = np.stack([gt_mask(args.data_root, a["cat"], p, args.image_res) for p in a["test"]])

        def ad_mean(mode, T=None, analog=(), model=model):
            out = {}
            for a in ad_sets:
                img, pix = ad_eval(model, prep, a["train"], a["test"], a["labels"], a["gts"], mode, T, analog, ad_layers, n_drop, grid, args.image_res)
                out[f"image_auroc.{a['cat']}"], out[f"pixel_auroc.{a['cat']}"] = img, pix
            out["image_auroc"] = float(np.mean([v for k, v in out.items() if k.startswith("image_auroc.")]))
            out["pixel_auroc"] = float(np.mean([v for k, v in out.items() if k.startswith("pixel_auroc.")]))
            return out

        calib = [prep(calib_paths[i : i + 4]) for i in range(0, len(calib_paths), 4)]
        ev = [prep(eval_paths[i : i + 8]) for i in range(0, len(eval_paths), 8)]
        h_ann = [run(model, px, "ann")[:, :, n_drop:] for px in ev]
        res = {"ann": ad_mean("ann")}
        for name, (calib_kind, comp, D, t_scale, analog) in recipes.items():
            res[name] = {}
            for T in tqdm(Ts, desc=f"{ckpt.split('/')[-1]} · {name}"):
                configure_neurons(model, max_spikes=D, t_scale=t_scale)
                if calib_kind == "percentile":
                    calibrate_thresholds(model, calib, 99.99, 99.5)
                else:
                    layerwise_calibrate(model, calib, T, bias_correction=comp, analog_types=analog)
                cos_last, cos_ad = [], []
                reset_spike_stats(model)
                for px, ha in zip(ev, h_ann):
                    hs = run(model, px, "snn", T, analog)[:, :, n_drop:]
                    cos_last.append(cos_rows(ha[-1], hs[-1]).mean().item())
                    cos_ad.append(cos_rows(ha[ad_layers].mean(0), hs[ad_layers].mean(0)).mean().item())
                spikes = sum(n.spike_count for n in spiking_nodes(model).values()) / len(eval_paths)
                res[name][T] = {
                    "cos_last": float(np.mean(cos_last)),
                    "cos_ad_layers": float(np.mean(cos_ad)),
                    "spikes_per_image": spikes,
                    **ad_mean("snn", T, analog),
                }
                logging.info(f"{name} T={T}: {res[name][T]}")
        results[ckpt] = res
        del model
        torch.cuda.empty_cache()
        with open(os.path.join(args.out_dir, "recipe_metrics.json"), "w") as f:
            json.dump(results, f, indent=2)

    plot(results, Ts, list(recipes), args)


def plot(results, Ts, names, args):
    color = {n: CATEGORICAL[i] for i, n in enumerate(names)}
    models = list(results)
    short = lambda c: c.split("/")[-1]

    def panel_grid(keys, ylabels, title, fname, logerr=False):
        fig, axes = plt.subplots(len(keys), len(models), figsize=(6.2 * len(models), 3.6 * len(keys)), squeeze=False, sharey="row")
        for r, (key, ylab) in enumerate(zip(keys, ylabels)):
            for c, ckpt in enumerate(models):
                ax = axes[r, c]
                res = results[ckpt]
                for n in names:
                    ys = [res[n][T][key] for T in Ts]
                    if logerr:
                        ys = [1 - y for y in ys]
                    ax.plot(Ts, ys, marker="o", ms=5, color=color[n], label=n)
                if key in res["ann"]:
                    ax.axhline(res["ann"][key], color=INK, ls="--", lw=1.2, label="ANN")
                ax.set_xscale("log", base=2)
                ax.set_xticks(Ts, [str(t) for t in Ts])
                if logerr:
                    ax.set_yscale("log")
                ax.set(xlabel="timesteps T (latency)", ylabel=ylab if c == 0 else None)
                if r == 0:
                    ax.set_title(short(ckpt))
        axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
        fig.tight_layout()
        save(fig, args.out_dir, fname)

    panel_grid(
        ["cos_last", "cos_ad_layers"],
        ["1 − cos · last block (log)", "1 − cos · AD layers mean (log)"],
        "Feature error vs timesteps per conversion recipe (lower is better)",
        "figR1_fidelity_vs_T.png",
        logerr=True,
    )
    panel_grid(
        ["image_auroc", "pixel_auroc"],
        ["image AUROC (mean)", "pixel AUROC (mean)"],
        f"Downstream PCA anomaly detection ({args.ad_k_shot}-shot, mean over {args.ad_categories}); dashed = ANN",
        "figR2_anomaly_auroc_vs_T.png",
    )

    fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 4), squeeze=False, sharey=True)
    for c, ckpt in enumerate(models):
        ax = axes[0, c]
        for n in names:
            xs = [results[ckpt][n][T]["spikes_per_image"] for T in Ts]
            ys = [1 - results[ckpt][n][T]["cos_last"] for T in Ts]
            ax.plot(xs, ys, marker="o", ms=5, color=color[n], label=n)
            ax.annotate(f"T={Ts[-1]}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(4, 2), fontsize=7, color=INK_2)
        ax.set(xscale="log", yscale="log", xlabel="spikes per image", ylabel="1 − cos · last block" if c == 0 else None, title=short(ckpt))
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Accuracy–activity trade-off (each point is one T)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, "figR3_error_vs_spikes.png")


if __name__ == "__main__":
    main()

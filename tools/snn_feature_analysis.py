"""Converts DINOv2 into a rate-coded SNN and compares its features with the ANN.

Usage:
    python tools/snn_feature_analysis.py --data_root datasets/mvtec-ad \
        --model_ckpt facebook/dinov2-base --out_dir results/snn_dinov2

Figures and a metrics.json are written to --out_dir.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from matplotlib.colors import LogNorm
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snn_common import (  # noqa: E402
    CATEGORICAL,
    DEVICE,
    INK,
    INK_2,
    NEG,
    POS,
    SEQ,
    T_RAMP,
    Preprocessor,
    cos_rows,
    gt_mask,
    linear_cka,
    mvtec_test,
    mvtec_train,
    plt,
    rel_l2,
    save,
)
from subspacead.core.snn import (  # noqa: E402
    NODE_NAMES,
    calibrate_thresholds,
    configure_neurons,
    convert_dinov2_to_snn,
    get_snn_state,
    layerwise_calibrate,
    load_snn_state,
    reset_spike_stats,
    set_exact_simulation,
    set_snn_mode,
    spiking_nodes,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="datasets/mvtec-ad")
    p.add_argument("--model_ckpt", default="facebook/dinov2-base")
    p.add_argument("--out_dir", default="results/snn_dinov2")
    p.add_argument("--image_res", type=int, default=224)
    p.add_argument("--timesteps", default="4,8,16,32,64")
    p.add_argument("--ref_T", type=int, default=16, help="T used for per-node/CKA figures.")
    p.add_argument("--percentile", type=float, default=99.99)
    p.add_argument("--attn_percentile", type=float, default=99.5)
    p.add_argument("--analog_nodes", default="", help=f"node types kept analog, subset of {NODE_NAMES}")
    p.add_argument("--calib_categories", default="bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper")
    p.add_argument("--calib_per_category", type=int, default=2)
    p.add_argument("--viz_categories", default="bottle,hazelnut,screw,carpet")
    p.add_argument("--ad_categories", default="bottle,hazelnut")
    p.add_argument("--ad_k_shot", type=int, default=16)
    p.add_argument("--ad_layers", default="4,5,6,7,8,9", help="hidden_states indices averaged for AD.")
    p.add_argument("--calibration", choices=["percentile", "layerwise"], default="percentile")
    p.add_argument("--bias_comp", action="store_true", help="expectation compensation (layerwise only)")
    p.add_argument("--attn_t_scale", type=float, default=1.0, help="timestep multiplier for the attention map")
    p.add_argument("--max_spikes", type=int, default=1, help="I-LIF: spikes a neuron may emit per step")
    p.add_argument("--skip_ablation", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


ANALOG_NODES = set()
# Layer-wise calibration is T-specific: T -> thresholds/compensation state.
SNN_STATES = {}
_LOADED = {"T": None}


@torch.no_grad()
def forward(model, px, mode, T=None, record=False, spiking=None):
    """Runs the ANN or SNN; in SNN mode only node types in `spiking` (default:
    all except ANALOG_NODES) emit spikes, the rest stay analog."""
    if mode == "snn" and SNN_STATES and _LOADED["T"] != T:
        load_snn_state(model, SNN_STATES[T])
        _LOADED["T"] = T
    set_snn_mode(model, mode, T=T, record=record)
    # The explicit membrane loop is run whenever activations are recorded for
    # visualization; otherwise its (identical) closed form is used for speed.
    set_exact_simulation(model, record)
    if mode == "snn":
        for n, m in spiking_nodes(model).items():
            typ = n.split(".")[1]
            if typ not in (spiking if spiking is not None else set(NODE_NAMES) - ANALOG_NODES):
                m.mode = "ann"
        if spiking is not None:  # compensation was fitted for the full SNN only
            for m in model.modules():
                if hasattr(m, "apply_comp"):
                    m.apply_comp = False
    out = model(pixel_values=px, output_hidden_states=True)
    return torch.stack(out.hidden_states, 0)  # (L+1, B, N, C)


def node_snapshot(model):
    return {n: (m.last_in, m.last_out) for n, m in spiking_nodes(model).items()}


# ----------------------------------------------------------------------------- plotting helpers


def img_ax(ax, im, title=None, **kw):
    ax.imshow(im, **kw)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)


def pca_rgb(feats_ref, feats_list, grid):
    """Fits 3-component PCA on reference features and colors every set with it."""
    pca = PCA(n_components=3).fit(feats_ref)
    ref = pca.transform(feats_ref)
    lo, hi = np.percentile(ref, 1, 0), np.percentile(ref, 99, 0)
    outs = []
    for f in feats_list:
        z = (pca.transform(f) - lo) / (hi - lo + 1e-8)
        outs.append(np.clip(z, 0, 1).reshape(*grid, 3))
    return outs


def upsample(m, res):
    return cv2.resize(m.astype(np.float32), (res, res), interpolation=cv2.INTER_LINEAR)


# ----------------------------------------------------------------------------- main analysis


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ANALOG_NODES.update(t for t in args.analog_nodes.split(",") if t)
    Ts = [int(t) for t in args.timesteps.split(",")]
    if args.ref_T not in Ts:
        args.ref_T = Ts[len(Ts) // 2]
    t_color = {T: T_RAMP[min(i, len(T_RAMP) - 1)] for i, T in enumerate(Ts)}
    logging.info(f"device={DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'})")

    prep = Preprocessor(args.model_ckpt, args.image_res)
    model = AutoModel.from_pretrained(args.model_ckpt).eval().to(DEVICE)
    convert_dinov2_to_snn(model)
    nodes = spiking_nodes(model)
    n_layers = len(model.encoder.layer)
    ps = model.config.patch_size
    grid = (args.image_res // ps, args.image_res // ps)
    n_drop = 1 + getattr(model.config, "num_register_tokens", 0)
    logging.info(f"{len(nodes)} spiking populations inserted, grid={grid}")

    # ---- calibration
    calib_paths = []
    for cat in args.calib_categories.split(","):
        tr = mvtec_train(args.data_root, cat)
        if tr:
            calib_paths += list(rng.choice(tr, min(args.calib_per_category, len(tr)), replace=False))

    def calibrate(per_channel=True, percentile=args.percentile, attn_percentile=args.attn_percentile):
        for n, m in nodes.items():
            m.per_channel = per_channel and not n.endswith(".attn")
        batches = (prep(calib_paths[i : i + 4]) for i in range(0, len(calib_paths), 4))
        calibrate_thresholds(model, batches, percentile, attn_percentile)

    configure_neurons(model, max_spikes=args.max_spikes, t_scale={"attn": args.attn_t_scale})
    calibrate()
    if args.calibration == "layerwise":
        calib_px = [prep(calib_paths[i : i + 4]) for i in range(0, len(calib_paths), 4)]
        set_exact_simulation(model, False)
        for T in tqdm(Ts, desc="layer-wise calibration"):
            layerwise_calibrate(model, calib_px, T, bias_correction=args.bias_comp, analog_types=tuple(ANALOG_NODES))
            SNN_STATES[T] = get_snn_state(model)
        del calib_px
        args.skip_ablation = True  # the threshold ablation is about percentile calibration
    logging.info(f"calibrated on {len(calib_paths)} images ({args.calibration})")

    # ---- analysis images: two defect images per visual category
    viz = []
    for cat in args.viz_categories.split(","):
        defects = [p for p in mvtec_test(args.data_root, cat) if Path(p).parent.name != "good"]
        types = sorted({Path(p).parent.name for p in defects})
        for t in types[:2]:
            viz.append((cat, [p for p in defects if Path(p).parent.name == t][0]))
    logging.info(f"{len(viz)} analysis images")

    layer_cos = {T: [] for T in Ts}  # list over images of (L,) arrays
    layer_rel = {T: [] for T in Ts}
    cls_cos = {T: [] for T in Ts}
    node_local = {T: {n: [] for n in nodes} for T in Ts}
    node_global = {T: {n: [] for n in nodes} for T in Ts}
    node_clip = {n: [] for n in nodes}
    firing = {T: {} for T in Ts}
    patch_ann, patch_snn = [], {T: [] for T in Ts}  # (L+1, P, C) per image, CPU
    attn_cls = {"ann": [], **{T: [] for T in Ts}}
    patch_cos_maps = {T: [] for T in Ts}
    token_norms = []
    dist_samples = {}
    raster = None
    mid = n_layers // 2 - 1  # 0-based block index used for node-level close-ups

    spike_tot = {T: {n: [0.0, 0.0] for n in nodes} for T in Ts}

    for img_i, (cat, path) in enumerate(tqdm(viz, desc="ANN vs SNN")):
        px = prep([path])
        h_ann = forward(model, px, "ann", record=True)
        ann_nodes = node_snapshot(model)
        pa = h_ann[:, 0, n_drop:]  # (L+1, P, C)
        patch_ann.append(pa.cpu())
        token_norms.append(pa[-1].norm(dim=-1).cpu().numpy())
        attn_cls["ann"].append(ann_nodes[f"layer{n_layers-1}.attn"][0][0, :, 0, n_drop:].mean(0).cpu().numpy())
        for T in Ts:
            reset_spike_stats(model)
            if img_i == 0 and T == 32:
                tok = n_drop + grid[1] * (grid[0] // 2) + grid[1] // 2  # central patch
                chans = ann_nodes[f"layer{mid}.gelu"][0][0, tok].abs().topk(24).indices.cpu().tolist()
                nodes[f"layer{mid}.gelu"].raster_slice = (tok, chans)
            h_snn = forward(model, px, "snn", T=T, record=True)
            nodes[f"layer{mid}.gelu"].raster_slice = None
            ps_ = h_snn[:, 0, n_drop:]
            patch_snn[T].append(ps_.cpu())
            c = cos_rows(pa, ps_)  # (L+1, P)
            layer_cos[T].append(c.mean(1).cpu().numpy())
            layer_rel[T].append(rel_l2(pa, ps_).mean(1).cpu().numpy())
            cls_cos[T].append(cos_rows(h_ann[:, 0, 0], h_snn[:, 0, 0]).cpu().numpy())
            patch_cos_maps[T].append(c.cpu().numpy())  # keep all layers
            for n, m in nodes.items():
                if n.split(".")[1] in ANALOG_NODES:
                    continue
                x_in, x_out = m.last_in, m.last_out
                node_local[T][n].append(cos_rows(x_in, x_out).mean().item())
                node_global[T][n].append(cos_rows(ann_nodes[n][0], x_out).mean().item())
                spike_tot[T][n][0] += m.spike_count
                spike_tot[T][n][1] += m.neuron_steps
                if T == args.ref_T:
                    thr = m.threshold if m.per_channel else m.threshold.reshape(())
                    node_clip[n].append((x_in.abs() > thr).float().mean().item())
            attn_cls[T].append(nodes[f"layer{n_layers-1}.attn"].last_out[0, :, 0, n_drop:].mean(0).cpu().numpy())
            if img_i == 0 and T in (4, 8, args.ref_T):
                for nn_ in ("ln1", "attn", "gelu", "ctx"):
                    m = nodes[f"layer{mid}.{nn_}"]
                    dist_samples[(T, nn_)] = (ann_nodes[m.name][0].flatten().cpu().numpy(), m.last_out.flatten().cpu().numpy())
            if img_i == 0 and T == 32:
                m = nodes[f"layer{mid}.gelu"]
                raster = (
                    m.last_raster.numpy(),
                    ann_nodes[m.name][0][0, tok, chans].cpu().numpy(),
                    m.last_in[0, tok, chans].cpu().numpy(),
                    m.last_out[0, tok, chans].cpu().numpy(),
                )
        set_snn_mode(model, "ann", record=False)

    for T in Ts:
        firing[T] = {n: s / st if st else np.nan for n, (s, st) in spike_tot[T].items()}

    L = np.arange(n_layers + 1)
    metrics = {
        "model": args.model_ckpt,
        "timesteps": Ts,
        "calibration": args.calibration,
        "bias_comp": args.bias_comp,
        "attn_t_scale": args.attn_t_scale,
        "max_spikes": args.max_spikes,
        "percentile": args.percentile,
        "attn_percentile": args.attn_percentile,
        "analog_nodes": sorted(ANALOG_NODES),
    }
    metrics["layer_patch_cos"] = {T: np.mean(layer_cos[T], 0).tolist() for T in Ts}
    metrics["layer_rel_l2"] = {T: np.mean(layer_rel[T], 0).tolist() for T in Ts}
    metrics["layer_cls_cos"] = {T: np.mean(cls_cos[T], 0).tolist() for T in Ts}
    metrics["firing_rate_mean"] = {T: float(np.nanmean(list(firing[T].values()))) for T in Ts}

    # ================================================================ Fig 1: layer fidelity
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for T in Ts:
        axes[0].plot(L[1:], np.mean(layer_cos[T], 0)[1:], color=t_color[T], marker="o", ms=4, label=f"T={T}")
        axes[1].plot(L[1:], np.mean(layer_rel[T], 0)[1:], color=t_color[T], marker="o", ms=4, label=f"T={T}")
        axes[2].plot(L[1:], np.mean(cls_cos[T], 0)[1:], color=t_color[T], marker="o", ms=4, label=f"T={T}")
    axes[0].set(title="Patch tokens: cosine(ANN, SNN)", xlabel="block", ylabel="mean cosine")
    axes[1].set(title="Patch tokens: relative L2 error", xlabel="block", ylabel="‖h_ANN − h_SNN‖ / ‖h_ANN‖")
    axes[2].set(title="CLS token: cosine(ANN, SNN)", xlabel="block", ylabel="cosine")
    axes[1].set_yscale("log")
    axes[0].legend(title="timesteps", loc="lower left")
    fig.suptitle("Residual-stream features before (ANN) vs after spike discretization (SNN)", color=INK, fontsize=12, x=0.01, ha="left")
    save(fig, args.out_dir, "fig1_layer_fidelity.png")

    # ================================================================ Fig 2: node heatmaps
    def node_matrix(d):
        return np.array([[np.mean(d[f"layer{i}.{nn_}"]) if d[f"layer{i}.{nn_}"] else np.nan for nn_ in NODE_NAMES] for i in range(n_layers)])

    loc = 1 - node_matrix(node_local[args.ref_T])
    glo = 1 - node_matrix(node_global[args.ref_T])
    vmin = max(min(np.nanmin(loc), np.nanmin(glo)), 1e-6)
    vmax = max(np.nanmax(loc), np.nanmax(glo))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for ax, mat, title in [
        (axes[0], loc, "Local error: 1 − cos(input current, spike rate)\n(quantization at this node only)"),
        (axes[1], glo, "Accumulated error: 1 − cos(ANN activation, SNN spike rate)\n(includes error propagated from earlier blocks)"),
    ]:
        im = ax.imshow(mat, cmap=SEQ, norm=LogNorm(vmin, vmax), aspect="auto")
        ax.set_xticks(range(len(NODE_NAMES)), NODE_NAMES)
        ax.set_yticks(range(n_layers), [f"block {i+1}" for i in range(n_layers)])
        ax.grid(False)
        ax.set_title(title, fontsize=9.5)
    fig.colorbar(im, ax=axes, label="1 − cosine (log scale, darker = worse)", shrink=0.8)
    fig.suptitle(f"Per spiking-population error at T={args.ref_T}", color=INK, fontsize=12, x=0.01, ha="left")
    save(fig, args.out_dir, "fig2_node_error_heatmap.png")
    metrics["node_local_err_refT"] = {n: float(1 - np.mean(v)) for n, v in node_local[args.ref_T].items() if v}
    metrics["node_global_err_refT"] = {n: float(1 - np.mean(v)) for n, v in node_global[args.ref_T].items() if v}

    # ================================================================ Fig 3: firing & clipping
    fr = np.array([[firing[args.ref_T][f"layer{i}.{nn_}"] for nn_ in NODE_NAMES] for i in range(n_layers)])
    cl = np.array([[np.mean(node_clip[f"layer{i}.{nn_}"]) * 100 if node_clip[f"layer{i}.{nn_}"] else np.nan for nn_ in NODE_NAMES] for i in range(n_layers)])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, mat, title, lab in [
        (axes[0], fr, f"Firing rate at T={args.ref_T}\n(|spikes| per neuron per timestep)", "rate"),
        (axes[1], cl, f"Clipped inputs at T={args.ref_T}\n(% of |current| > threshold)", "%"),
    ]:
        im = ax.imshow(mat, cmap=SEQ, aspect="auto")
        ax.set_xticks(range(len(NODE_NAMES)), NODE_NAMES)
        ax.set_yticks(range(n_layers), [f"block {i+1}" for i in range(n_layers)])
        ax.grid(False)
        ax.set_title(title, fontsize=9.5)
        fig.colorbar(im, ax=ax, label=lab, shrink=0.85)
    for T in Ts:
        axes[2].plot(T, metrics["firing_rate_mean"][T], "o", color=t_color[T], ms=8)
    axes[2].plot(Ts, [metrics["firing_rate_mean"][T] for T in Ts], color=INK_2, lw=1, zorder=0)
    axes[2].set_xscale("log", base=2)
    axes[2].set_xticks(Ts, [str(t) for t in Ts])
    axes[2].set(title="Mean firing rate vs timesteps", xlabel="T", ylabel="spikes / neuron / step")
    save(fig, args.out_dir, "fig3_firing_and_clipping.png")

    # ================================================================ Fig 4: distributions
    dist_T = [t for t in (4, 8, args.ref_T) if (t, "ln1") in dist_samples]
    fig, axes = plt.subplots(len(dist_T), 4, figsize=(15, 3 * len(dist_T)), squeeze=False)
    for r, T in enumerate(dist_T):
        for c, nn_ in enumerate(("ln1", "attn", "gelu", "ctx")):
            ax = axes[r, c]
            a, s = dist_samples[(T, nn_)]
            if nn_ == "attn":
                bins = np.linspace(0, max(a.max(), s.max()), 160)
            else:
                lim = np.percentile(np.abs(a), 99.99)
                bins = np.linspace(-lim, lim, 160)
            ax.hist(a, bins=bins, color=CATEGORICAL[0], alpha=0.55, label="ANN activation", log=True)
            ax.hist(s, bins=bins, color=CATEGORICAL[1], histtype="step", lw=1.3, label="SNN rate (decoded)", log=True)
            ax.set_title(f"block {mid+1} · {nn_} · T={T}", fontsize=9)
            if r == 0 and c == 0:
                ax.legend(loc="upper right")
    fig.suptitle("Activation distributions before vs after discretization (log count)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, "fig4_distributions.png")

    # ================================================================ Fig 5: spike raster
    if raster is not None:
        spikes, a_val, i_val, s_val = raster
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2.2, 1]})
        ax = axes[0]
        for ch in range(spikes.shape[1]):
            tp = np.where(spikes[:, ch] > 0)[0]
            tn = np.where(spikes[:, ch] < 0)[0]
            ax.scatter(tp, np.full_like(tp, ch), marker="|", s=80, color=POS, lw=2)
            ax.scatter(tn, np.full_like(tn, ch), marker="|", s=80, color=NEG, lw=2)
        ax.scatter([], [], marker="|", color=POS, label="+1 spike")
        ax.scatter([], [], marker="|", color=NEG, label="−1 spike")
        ax.set(xlabel="timestep", ylabel="neuron (top-24 |activation|)", title=f"Spike raster · block {mid+1} GELU→fc2 · central patch · T={spikes.shape[0]}")
        ax.set_ylim(-1, spikes.shape[1])
        ax.legend(loc="upper right", ncol=2)
        ax = axes[1]
        y = np.arange(len(a_val))
        ax.scatter(a_val, y, color=CATEGORICAL[0], s=30, label="ANN activation", zorder=3)
        ax.scatter(i_val, y, color=CATEGORICAL[2], s=30, marker="s", label="SNN input current", zorder=3)
        ax.scatter(s_val, y, color=CATEGORICAL[1], s=30, marker="D", label="decoded spike rate", zorder=3)
        for i in y:
            ax.plot([min(a_val[i], i_val[i], s_val[i]), max(a_val[i], i_val[i], s_val[i])], [i, i], color=INK_2, lw=0.8, zorder=2)
        ax.set(xlabel="value", title="ANN → input current (accumulated drift)\n→ decoded rate (local quantization)", ylim=(-1, len(a_val)))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
        fig.tight_layout()
        save(fig, args.out_dir, "fig5_spike_raster.png")

    # ================================================================ Fig 6: PCA-RGB
    show = list(range(0, len(viz), max(1, len(viz) // 4)))[:4]
    ref_feats = np.concatenate([patch_ann[i][-1].numpy() for i in range(len(viz))])
    fig, axes = plt.subplots(len(show), len(Ts) + 2, figsize=(2.1 * (len(Ts) + 2), 2.2 * len(show)), squeeze=False)
    for r, i in enumerate(show):
        sets = [patch_ann[i][-1].numpy()] + [patch_snn[T][i][-1].numpy() for T in Ts]
        rgbs = pca_rgb(ref_feats, sets, grid)
        img_ax(axes[r, 0], prep.display(viz[i][1]), viz[i][0] if r else f"input\n{viz[i][0]}")
        for c, (rgb, lab) in enumerate(zip(rgbs, ["ANN"] + [f"SNN T={T}" for T in Ts])):
            img_ax(axes[r, c + 1], rgb, lab if r == 0 else None, interpolation="nearest")
    fig.suptitle("Last-block patch features → shared 3-component PCA (fit on ANN) → RGB", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, "fig6_pca_rgb.png")

    # ================================================================ Fig 7: where does error concentrate?
    lay_mid, lay_last = int(np.mean([int(x) for x in args.ad_layers.split(",")])), n_layers
    T_map = 8 if 8 in Ts else Ts[0]
    fig, axes = plt.subplots(len(show), 4, figsize=(10, 2.5 * len(show)), squeeze=False)
    for r, i in enumerate(show):
        cat, path = viz[i]
        im = prep.display(path)
        g = gt_mask(args.data_root, cat, path, args.image_res)
        img_ax(axes[r, 0], im, "input + GT" if r == 0 else None)
        axes[r, 0].contour(g, levels=[0.5], colors=[NEG], linewidths=1.2)
        img_ax(axes[r, 1], token_norms[i].reshape(grid), "ANN ‖token‖ (last block)" if r == 0 else None, cmap=SEQ)
        for c, lay in ((2, lay_mid), (3, lay_last)):
            m = patch_cos_maps[T_map][i][lay].reshape(grid)
            img_ax(axes[r, c], 1 - m, f"1 − cos · block {lay} · T={T_map}" if r == 0 else None, cmap=SEQ, norm=LogNorm(1e-4, 1))
    fig.suptitle("Spatial distribution of discretization error (darker = larger error)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, "fig7_error_maps.png")

    fig, ax = plt.subplots(figsize=(6, 4.2))
    norms = np.concatenate(token_norms)
    for T in Ts:
        err = 1 - np.concatenate([patch_cos_maps[T][i][lay_last] for i in range(len(viz))])
        ax.scatter(norms, err, s=5, color=t_color[T], alpha=0.5, label=f"T={T}", edgecolors="none")
    ax.set_yscale("log")
    ax.set(xlabel="ANN token norm (last block)", ylabel="1 − cos(ANN, SNN)", title="Per-patch error vs token norm")
    ax.legend(markerscale=3, loc="upper right")
    save(fig, args.out_dir, "fig7b_error_vs_norm.png")
    metrics["corr_norm_vs_err"] = {
        T: float(np.corrcoef(norms, np.log(1e-8 + 1 - np.concatenate([patch_cos_maps[T][i][lay_last] for i in range(len(viz))])))[0, 1]) for T in Ts
    }

    # ================================================================ Fig 8: CLS attention
    fig, axes = plt.subplots(len(show), len(Ts) + 2, figsize=(2.1 * (len(Ts) + 2), 2.2 * len(show)), squeeze=False)
    for r, i in enumerate(show):
        img_ax(axes[r, 0], prep.display(viz[i][1]), "input" if r == 0 else None)
        a = attn_cls["ann"][i]
        vmax_ = np.percentile(a, 99.5)
        img_ax(axes[r, 1], a.reshape(grid), "ANN" if r == 0 else None, cmap=SEQ, vmin=0, vmax=vmax_)
        for c, T in enumerate(Ts):
            img_ax(axes[r, c + 2], attn_cls[T][i].reshape(grid), f"SNN T={T}" if r == 0 else None, cmap=SEQ, vmin=0, vmax=vmax_)
    fig.suptitle(f"CLS→patch attention, block {n_layers} (mean over heads; same color scale per row)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, "fig8_cls_attention.png")

    # ================================================================ Fig 0: error budget per node type
    pxs = [prep([p]) for _, p in viz]
    budget = {}
    variants = [(t, {t}) for t in NODE_NAMES] + [("all except attn", set(NODE_NAMES) - {"attn"}), ("all", set(NODE_NAMES))]
    for name, spk in tqdm(variants, desc="error budget"):
        budget[name] = {}
        for T in Ts:
            cs = [
                cos_rows(patch_ann[i][-1].to(DEVICE), forward(model, px, "snn", T=T, spiking=spk)[-1, 0, n_drop:]).mean().item()
                for i, px in enumerate(pxs)
            ]
            budget[name][T] = 1 - float(np.mean(cs))
    metrics["error_budget_last_block"] = budget
    fig, ax = plt.subplots(figsize=(11, 4.2))
    xs = np.arange(len(variants))
    w = 0.8 / len(Ts)
    for k, T in enumerate(Ts):
        ax.scatter(xs - 0.4 + w * (k + 0.5), [budget[n][T] for n, _ in variants], color=t_color[T], s=40, label=f"T={T}", zorder=3)
    ax.set_xticks(xs, [n for n, _ in variants])
    ax.set_yscale("log")
    ax.axvline(len(NODE_NAMES) - 0.5, color=INK_2, lw=0.8, ls=":")
    ax.set(ylabel=f"1 − cos(ANN, SNN), block {n_layers} patches", title="Error budget: only the named node type spikes, everything else stays analog")
    ax.legend(title="timesteps", loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, args.out_dir, "fig0_error_budget.png")

    # ================================================================ Fig 9: CKA
    A = torch.cat(patch_ann, 1)  # (L+1, P_total, C)
    cka_mat = np.zeros((n_layers, n_layers))
    S_ref = torch.cat(patch_snn[args.ref_T], 1)
    Ad, Sd = A.to(DEVICE), S_ref.to(DEVICE)
    for i in range(n_layers):
        for j in range(n_layers):
            cka_mat[i, j] = linear_cka(Ad[i + 1], Sd[j + 1])
    diag, diag_inlier, outlier_ratio = {}, [], []
    for T in Ts:
        S = torch.cat(patch_snn[T], 1).to(DEVICE)
        diag[T] = [linear_cka(Ad[l], S[l]) for l in range(1, n_layers + 1)]
    # Same, without the 2% highest-norm ANN tokens (DINOv2's artifact tokens),
    # which otherwise dominate the Gram matrices of the late blocks.
    for l in range(1, n_layers + 1):
        nrm = Ad[l].norm(dim=-1)
        keep = nrm < torch.quantile(nrm, 0.98)
        diag_inlier.append(linear_cka(Ad[l][keep], Sd[l][keep]))
        outlier_ratio.append((nrm.max() / nrm.median()).item())
    del Ad, Sd
    metrics["cka_diag"] = diag
    metrics["cka_diag_without_top2pct_norm_refT"] = diag_inlier
    metrics["token_norm_max_over_median"] = outlier_ratio
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1, 1.2, 1]})
    im = axes[0].imshow(cka_mat, cmap=SEQ, vmin=0, vmax=1)
    axes[0].set(title=f"Linear CKA: ANN block i vs SNN block j (T={args.ref_T})", xlabel="SNN block", ylabel="ANN block")
    axes[0].set_xticks(range(n_layers), range(1, n_layers + 1))
    axes[0].set_yticks(range(n_layers), range(1, n_layers + 1))
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0], shrink=0.85)
    for T in Ts:
        axes[1].plot(range(1, n_layers + 1), diag[T], color=t_color[T], marker="o", ms=4, label=f"T={T}")
    axes[1].set(title="Matched-block CKA (ANN block l vs SNN block l)", xlabel="block", ylabel="linear CKA")
    axes[1].plot(range(1, n_layers + 1), diag_inlier, color=CATEGORICAL[1], ls="--", marker="s", ms=4, label=f"T={args.ref_T}, w/o top-2% norm tokens")
    axes[1].legend(loc="lower left")
    axes[2].plot(range(1, n_layers + 1), outlier_ratio, color=CATEGORICAL[1], marker="o", ms=4)
    axes[2].set(title="ANN token-norm outliers (max / median ‖token‖)", xlabel="block", ylabel="ratio", yscale="log")
    fig.tight_layout()
    save(fig, args.out_dir, "fig9_cka.png")

    # ================================================================ Fig 10: downstream AD
    ad_layers = [int(x) for x in args.ad_layers.split(",")]
    ad_res = {}
    ad_maps_show = []
    modes = ["ann"] + Ts
    for cat in args.ad_categories.split(","):
        train = mvtec_train(args.data_root, cat)
        train = list(rng.choice(train, min(args.ad_k_shot, len(train)), replace=False))
        test = mvtec_test(args.data_root, cat)
        labels = np.array([Path(p).parent.name != "good" for p in test], int)
        gts = np.stack([gt_mask(args.data_root, cat, p, args.image_res) for p in test])

        def feats(paths, mode):
            out = []
            for k in range(0, len(paths), 4):
                h = forward(model, prep(paths[k : k + 4]), "ann" if mode == "ann" else "snn", T=None if mode == "ann" else mode)
                out.append(h[ad_layers].mean(0)[:, n_drop:].cpu().numpy())
            return np.concatenate(out)  # (B, P, C)

        ad_res[cat] = {}
        for mode in tqdm(modes, desc=f"AD {cat}"):
            ftr = feats(train, mode)
            pca = PCA(n_components=0.99, svd_solver="full").fit(ftr.reshape(-1, ftr.shape[-1]))
            fte = feats(test, mode)
            X = fte.reshape(-1, fte.shape[-1])
            resid = np.linalg.norm(X - pca.inverse_transform(pca.transform(X)), axis=1).reshape(len(test), *grid)
            maps = np.stack([cv2.GaussianBlur(upsample(r, args.image_res), (0, 0), 4) for r in resid])
            flat = maps.reshape(len(test), -1)
            k_top = max(1, flat.shape[1] // 100)
            img_scores = np.sort(flat, 1)[:, -k_top:].mean(1)
            ad_res[cat][str(mode)] = {
                "image_auroc": float(roc_auc_score(labels, img_scores)),
                "pixel_auroc": float(roc_auc_score(gts.reshape(-1), maps.reshape(-1))),
                "n_components": int(pca.n_components_),
            }
            idx = [j for j in range(len(test)) if labels[j]][:: max(1, labels.sum() // 2)][:2]
            for j in idx:
                ad_maps_show.append((cat, test[j], str(mode), maps[j]))
    metrics["anomaly_detection"] = ad_res

    show_items = {}
    for cat, path, mode, m in ad_maps_show:
        show_items.setdefault((cat, path), {})[mode] = m
    rows = list(show_items.items())
    fig, axes = plt.subplots(len(rows), len(modes) + 1, figsize=(2.1 * (len(modes) + 1), 2.2 * len(rows)), squeeze=False)
    for r, ((cat, path), ms) in enumerate(rows):
        im = prep.display(path)
        g = gt_mask(args.data_root, cat, path, args.image_res)
        img_ax(axes[r, 0], im, "input + GT" if r == 0 else None)
        axes[r, 0].contour(g, levels=[0.5], colors=[NEG], linewidths=1.2)
        for c, mode in enumerate(modes):
            img_ax(axes[r, c + 1], ms[str(mode)], ("ANN" if mode == "ann" else f"SNN T={mode}") if r == 0 else None, cmap=SEQ)
    fig.suptitle("PCA-reconstruction anomaly maps (SubspaceAD-style) from ANN vs SNN features", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, "fig10_anomaly_maps.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for k, key in enumerate(("image_auroc", "pixel_auroc")):
        ax = axes[k]
        for ci, cat in enumerate(ad_res):
            vals = [ad_res[cat][str(T)][key] for T in Ts]
            ax.plot(Ts, vals, color=CATEGORICAL[ci], marker="o", ms=6, label=f"{cat} · SNN")
            ax.axhline(ad_res[cat]["ann"][key], color=CATEGORICAL[ci], ls="--", lw=1.2, label=f"{cat} · ANN")
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ts, [str(t) for t in Ts])
        ax.set(xlabel="timesteps T", ylabel=key.replace("_", " ").upper(), title=key.replace("_", " ").title() + f" ({args.ad_k_shot}-shot)")
        ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, args.out_dir, "fig10b_anomaly_auroc.png")

    # ================================================================ Fig 11: threshold ablation
    if not args.skip_ablation:
        configs = [
            ("per-channel p99", True, 99.0),
            ("per-channel p99.9", True, 99.9),
            ("per-channel p99.99", True, 99.99),
            ("per-channel max", True, 100.0),
            ("per-tensor p99.9", False, 99.9),
            ("per-tensor p99.99", False, 99.99),
        ]
        abl = {}
        abl_T = [t for t in (8, 32) if t in Ts] or [args.ref_T]
        for name, pc, pct in tqdm(configs, desc="ablation"):
            calibrate(per_channel=pc, percentile=pct)
            abl[name] = {}
            for T in abl_T:
                cs = []
                for i, px in enumerate(pxs):
                    h = forward(model, px, "snn", T=T)[:, 0, n_drop:]
                    cs.append(cos_rows(patch_ann[i].to(DEVICE), h).mean(1).cpu().numpy())
                abl[name][T] = np.mean(cs, 0).tolist()
        calibrate()
        metrics["threshold_ablation"] = abl
        fig, axes = plt.subplots(1, len(abl_T), figsize=(6.5 * len(abl_T), 4), squeeze=False)
        for k, T in enumerate(abl_T):
            ax = axes[0, k]
            for ci, name in enumerate(abl):
                ax.plot(L[1:], abl[name][T][1:], color=CATEGORICAL[ci], marker="o", ms=4, label=name)
            ax.set(title=f"Threshold calibration ablation · T={T}", xlabel="block", ylabel="patch cosine(ANN, SNN)")
            ax.legend(loc="lower left")
        fig.tight_layout()
        save(fig, args.out_dir, "fig11_threshold_ablation.png")

    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logging.info("done")


if __name__ == "__main__":
    main()

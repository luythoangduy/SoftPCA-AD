"""Energy estimate of the DINOv2 SNN vs the ANN with NeuroBench operation counts.

Synaptic operations are counted with NeuroBench (`SynapticOperations`'
per-layer counter `single_layer_MACs`): every call of an nn.Linear / nn.Conv
is counted, a call whose input only holds {-1, 0, +1} is spiking and costs
one accumulate (AC) per non-zero input and fan-out, any other input costs
MACs. For the SNN the linear layers fed by a spiking population are run once
per time step on the actual ternary spike tensor (thresholds folded into the
weights), so NeuroBench sees the real spikes; the unrolled result is checked
against the closed-form SNN forward.

Attention matmuls (Q K^T, A V) are not nn.Linear layers, so they are counted
analytically with the same convention (ANN: MACs; SNN: one AC per Q / A
spike and key / value element). Energy uses the 45 nm CMOS figures used
throughout the SNN literature (Horowitz, ISSCC 2014): 4.6 pJ per 32-bit FP
MAC and 0.9 pJ per AC.

A cross-check runs the complete NeuroBench `Benchmark` harness
(TorchModel + SynapticOperations + ParameterCount + Footprint) on a small
configuration and compares its counts with the per-call counting.

Usage:
    python tools/snn_energy.py --out_dir results/snn_energy
"""

import argparse
import copy
import json
import logging
import os
import random
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from neurobench.benchmarks import Benchmark
from neurobench.metrics.static import Footprint, ParameterCount
from neurobench.metrics.utils.layers import single_layer_MACs
from neurobench.metrics.workload import SynapticOperations
from neurobench.models import TorchModel
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snn_common import CATEGORICAL, DEVICE, INK_2, Preprocessor, mvtec_test, mvtec_train, plt, save  # noqa: E402
from subspacead.core.snn import (  # noqa: E402
    SpikingSelfAttention,
    configure_neurons,
    convert_dinov2_to_snn,
    layerwise_calibrate,
    set_exact_simulation,
    set_snn_mode,
    spiking_nodes,
)

E_MAC_PJ, E_AC_PJ = 4.6, 0.9  # Horowitz 2014, 45 nm, 32-bit floating point


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="datasets/mvtec-ad")
    p.add_argument("--model_ckpt", default="facebook/dinov2-with-registers-base")
    p.add_argument("--image_res", type=int, default=448)
    p.add_argument("--configs", default="T16,T32,T32-mu16", help="SNN configs: T<steps>[-mu<factor>]")
    p.add_argument("--attn_t_scale", type=float, default=4.0)
    p.add_argument("--n_images", type=int, default=8)
    p.add_argument("--out_dir", default="results/snn_energy")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ============================================================================ unrolled spiking linears


def spike_steps(node):
    """Per-step ternary spikes of `node` for its last (constant) input current,
    with the value each step's spikes carry (relative to the threshold)."""
    x, thr, steps = node.last_in, node._thr(), node.steps
    if node.mu > 0:
        count = node.spike_counts(x.clone(), thr, steps)
        sign, mag = count.sign(), count.abs()
        g = torch.tensor(1.0 + node.mu)
        for t in range(steps):
            yield sign * (mag > t), ((g ** ((t + 1) / steps) - g ** (t / steps)) / node.mu).item()
    else:
        u = torch.zeros_like(x)
        lo = -node.max_spikes if node.signed else 0
        for _ in range(steps):
            u = u + x
            s = torch.clamp(torch.floor(u / thr + 0.5), lo, node.max_spikes)
            u = u - s * thr
            yield s, 1.0 / steps


class StepLinear(nn.Module):
    """nn.Linear fed by a spiking population. In unrolled mode it runs once per
    time step on the ternary spike tensor (`step`, thresholds folded into the
    weights) and accumulates the outputs."""

    def __init__(self, lin, src):
        super().__init__()
        self.lin, self.src = lin, src
        self.step = nn.Linear(lin.in_features, lin.out_features, bias=False).to(lin.weight.device)
        self.unrolled = False
        self.max_dev = 0.0
        self.scale_muls = 0  # per-step output scaling of the mu-law code (counted as MACs)

    def forward(self, x):
        if not self.unrolled or self.src.mode != "snn":
            return self.lin(x)
        thr = self.src._thr()
        mu_law = self.src.mu > 0
        self.step.weight.data = self.lin.weight * thr * (1.0 if mu_law else 1.0 / self.src.steps)
        out = torch.zeros(*x.shape[:-1], self.lin.out_features, device=x.device)
        for s, w in spike_steps(self.src):
            y = self.step(s)
            if mu_law:
                out += w * y
                self.scale_muls += y.numel()
            else:
                out += y
        if self.lin.bias is not None:
            out += self.lin.bias
        # F.linear: the closed-form reference must not be counted by the hooks
        self.max_dev = max(self.max_dev, (out - F.linear(x, self.lin.weight, self.lin.bias)).abs().max().item())
        return out


def wrap_step_linears(model):
    nodes = spiking_nodes(model)
    wrappers = []
    for i, layer in enumerate(model.encoder.layer):
        att = next(m for m in layer.modules() if isinstance(m, SpikingSelfAttention))
        for name in ("query", "key", "value"):
            setattr(att, name, StepLinear(getattr(att, name), nodes[f"layer{i}.ln1"]))
            wrappers.append(getattr(att, name))
        if att.out_proj is not None:  # newer transformers layout: o_proj lives in the attention
            att.out_proj = StepLinear(att.out_proj, nodes[f"layer{i}.ctx"])
            wrappers.append(att.out_proj)
        else:
            layer.attention.output.dense = StepLinear(layer.attention.output.dense, nodes[f"layer{i}.ctx"])
            wrappers.append(layer.attention.output.dense)
        layer.mlp.fc1 = StepLinear(layer.mlp.fc1, nodes[f"layer{i}.ln2"])
        layer.mlp.fc2 = StepLinear(layer.mlp.fc2, nodes[f"layer{i}.gelu"])
        wrappers += [layer.mlp.fc1, layer.mlp.fc2]
    return wrappers


# ============================================================================ counting


GROUP = {
    "query": "Q/K/V proj",
    "key": "Q/K/V proj",
    "value": "Q/K/V proj",
    "dense": "attn out proj",
    "out_proj": "attn out proj",
    "fc1": "MLP fc1",
    "fc2": "MLP fc2",
    "projection": "patch embed",
}


def hook_free(mod):
    """Shallow copy of a layer sharing its parameters but without hooks, so that
    NeuroBench's deepcopy-based binary copy does not follow our hook closures
    (the NeuroBench harness removes its own hook for the same reason)."""
    sh = copy.copy(mod)
    for k, v in list(vars(sh).items()):
        if "hooks" in k and isinstance(v, dict):
            setattr(sh, k, OrderedDict())
    return sh


class OpCounter:
    """NeuroBench per-call synaptic operation counting, grouped by layer type."""

    def __init__(self, model):
        self.ops = defaultdict(lambda: {"MAC": 0, "AC": 0})
        self.handles = []
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.Linear, nn.Conv2d)):
                key = name.split(".")[-1]
                if key in ("step", "lin"):
                    key = name.split(".")[-2]
                self.handles.append(mod.register_forward_pre_hook(self._hook(GROUP.get(key, key), hook_free(mod))))

    def _hook(self, group, shadow):
        def fn(mod, inp):
            n, spiking = single_layer_MACs(inp[0], shadow)
            self.ops[group]["AC" if spiking else "MAC"] += n

        return fn

    def remove(self):
        for h in self.handles:
            h.remove()


class SpikeStats:
    """Per-node spike and membrane-update counts, computed while the SNN runs."""

    def __init__(self, model):
        self.spikes = defaultdict(float)
        self.updates = defaultdict(float)
        self.handles = [m.register_forward_hook(self._hook(n)) for n, m in spiking_nodes(model).items()]

    def _hook(self, name):
        def fn(mod, inp, _):
            if mod.mode != "snn":
                return
            x = inp[0]
            self.spikes[name] += mod.spike_counts(x.detach().clone(), mod._thr(), mod.steps).abs().sum().item()
            self.updates[name] += x.numel() * mod.steps

        return fn

    def remove(self):
        for h in self.handles:
            h.remove()


def attention_matmul_ops(model, n_tokens, stats=None):
    """Q K^T and A V operations (not nn.Linear layers, counted analytically):
    ANN dense MACs; SNN one AC per Q spike and key, per A spike and value dim."""
    cfg = model.config
    H, d = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
    if stats is None:
        return {"MAC": 2 * cfg.num_hidden_layers * H * n_tokens * n_tokens * d, "AC": 0}
    ac = sum(stats.spikes[f"layer{i}.q"] * n_tokens + stats.spikes[f"layer{i}.attn"] * d for i in range(cfg.num_hidden_layers))
    return {"MAC": 0, "AC": ac}


def analog_elementwise_ops(model, n_tokens):
    """Rough count of the non-synaptic ops both models keep analog
    (LayerNorm ~5/elem, softmax ~3/elem, GELU ~8/elem, residual + layer scale)."""
    cfg = model.config
    C, H, L = cfg.hidden_size, cfg.num_attention_heads, cfg.num_hidden_layers
    per_layer = 2 * 5 * n_tokens * C + 3 * H * n_tokens * n_tokens + 8 * n_tokens * 4 * C + 4 * n_tokens * C
    return L * per_layer + 5 * n_tokens * C


SOURCE_TYPES = ("ln1", "ctx", "ln2", "gelu")  # populations that feed nn.Linear layers


@torch.no_grad()
def measure(model, pxs, snn, wrappers):
    set_snn_mode(model, "snn" if snn else "ann", record=False)
    for n in spiking_nodes(model).values():  # StepLinear replays the spikes of these
        n.record = snn and n.type in SOURCE_TYPES
    for w in wrappers:
        w.unrolled, w.max_dev, w.scale_muls = snn, 0.0, 0
    counter = OpCounter(model)
    totals = defaultdict(lambda: {"MAC": 0, "AC": 0})
    feats, upd = [], 0
    per_node = defaultdict(lambda: [0.0, 0.0])
    for px in pxs:
        stats = SpikeStats(model) if snn else None
        hs = model(pixel_values=px, output_hidden_states=True).hidden_states
        feats.append(torch.stack(hs).cpu())
        n_tokens = hs[0].shape[1]
        mm = attention_matmul_ops(model, n_tokens, stats)
        totals["attn Q·K / A·V"]["MAC"] += mm["MAC"]
        totals["attn Q·K / A·V"]["AC"] += mm["AC"]
        if snn:
            stats.remove()
            upd += sum(stats.updates.values())
            for k in stats.spikes:
                per_node[k.split(".")[1]][0] += stats.spikes[k]
                per_node[k.split(".")[1]][1] += stats.updates[k]
    counter.remove()
    for g, v in counter.ops.items():
        totals[g]["MAC"] += v["MAC"]
        totals[g]["AC"] += v["AC"]
    n = len(pxs)
    res = {g: {k: v / n for k, v in d.items()} for g, d in totals.items()}
    if snn and any(w.scale_muls for w in wrappers):
        res["mu-law step scaling"] = {"MAC": sum(w.scale_muls for w in wrappers) / n, "AC": 0}
    extra = {
        "neuron_updates": upd / n,
        "analog_elementwise": analog_elementwise_ops(model, n_tokens),
        "max_unroll_dev": max((w.max_dev for w in wrappers), default=0.0),
        "firing_rate": {t: v[0] / v[1] for t, v in per_node.items()},
    }
    set_snn_mode(model, "ann", record=False)
    for w in wrappers:
        w.unrolled = False
    return res, extra, torch.cat(feats, 1)


def energy_uj(ops):
    mac = sum(v["MAC"] for v in ops.values())
    ac = sum(v["AC"] for v in ops.values())
    return mac, ac, (mac * E_MAC_PJ + ac * E_AC_PJ) * 1e-6


# ============================================================================ NeuroBench harness cross-check


class HFNet(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, px):
        return self.model(pixel_values=px).last_hidden_state


def harness_crosscheck(model, wrappers, px, snn):
    """Full NeuroBench Benchmark run vs per-call counting, same input."""
    set_snn_mode(model, "snn" if snn else "ann", record=snn)
    for w in wrappers:
        w.unrolled = snn
    loader = DataLoader(TensorDataset(px, torch.zeros(px.shape[0])), batch_size=px.shape[0])
    bench = Benchmark(TorchModel(HFNet(model)), loader, [], [], [[ParameterCount, Footprint], [SynapticOperations]])
    nb = bench.run(quiet=True)
    del bench
    counter = OpCounter(model)
    with torch.no_grad():
        model(pixel_values=px)
    counter.remove()
    mine = {"Effective_MACs": sum(v["MAC"] for v in counter.ops.values()) / px.shape[0], "Effective_ACs": sum(v["AC"] for v in counter.ops.values()) / px.shape[0]}
    set_snn_mode(model, "ann", record=False)
    for w in wrappers:
        w.unrolled = False
    return {k: (v if not isinstance(v, dict) else {kk: float(vv) for kk, vv in v.items()}) for k, v in nb.items()}, mine


# ============================================================================ main


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    prep = Preprocessor(args.model_ckpt, args.image_res)
    model = convert_dinov2_to_snn(AutoModel.from_pretrained(args.model_ckpt).eval().to(DEVICE))
    set_exact_simulation(model, False)
    for n in spiking_nodes(model).values():
        n.count_spikes = False
    cats = sorted(p.name for p in Path(args.data_root).iterdir() if p.is_dir())
    calib = []
    for cat in cats:
        calib += rng.sample(mvtec_train(args.data_root, cat), 2)
    calib = [prep(calib[i : i + 4]) for i in range(0, len(calib), 4)]
    imgs = [rng.choice([p for p in mvtec_test(args.data_root, c) if Path(p).parent.name != "good"]) for c in rng.sample(cats, args.n_images)]
    pxs = [prep([p]) for p in imgs]
    wrappers = wrap_step_linears(model)

    results = {}
    ann_ops, ann_extra, ann_feats = measure(model, pxs, snn=False, wrappers=wrappers)
    results["ANN"] = {"ops": ann_ops, **ann_extra}
    logging.info(f"ANN: {energy_uj(ann_ops)}")
    for cfg in args.configs.split(","):
        T = int(cfg.split("-")[0][1:])
        mu = float(cfg.split("mu")[1]) if "mu" in cfg else 0.0
        configure_neurons(model, t_scale={"attn": args.attn_t_scale}, mu=mu)
        layerwise_calibrate(model, calib, T)
        set_snn_mode(model, "ann", T=T)
        ops, extra, feats = measure(model, pxs, snn=True, wrappers=wrappers)
        # unrolled vs closed-form SNN features (same calibration)
        for w in wrappers:
            w.unrolled = False
        with torch.no_grad():
            set_snn_mode(model, "snn", T=T)
            ref = torch.cat([torch.stack(model(pixel_values=px, output_hidden_states=True).hidden_states).cpu() for px in pxs], 1)
            set_snn_mode(model, "ann")
        # mean over tokens: a ~1e-5 float difference can flip a spike at a rounding
        # boundary and propagate, so single tokens may differ more
        extra["unrolled_vs_closed_form_cos"] = torch.nn.functional.cosine_similarity(feats[-1], ref[-1], dim=-1).mean().item()
        extra["cos_to_ann_last_block"] = torch.nn.functional.cosine_similarity(feats[-1], ann_feats[-1], dim=-1).mean().item()
        results[f"SNN {cfg}"] = {"ops": ops, **extra}
        logging.info(f"SNN {cfg}: {energy_uj(ops)}, unrolled dev {extra['max_unroll_dev']:.2e}, cos(unrolled, closed form) {extra['unrolled_vs_closed_form_cos']:.6f}")

    # NeuroBench harness cross-check on a small configuration
    small = Preprocessor(args.model_ckpt, 224)([imgs[0]])
    configure_neurons(model, t_scale={"attn": 1.0}, mu=0.0)
    layerwise_calibrate(model, [small], 4)
    set_snn_mode(model, "ann", T=4)
    check = {}
    for name, snn in (("ANN", False), ("SNN T4 (224px)", True)):
        nb, mine = harness_crosscheck(model, wrappers, small, snn)
        check[name] = {"neurobench_benchmark": nb, "per_call_counting": mine}
        logging.info(f"cross-check {name}: NeuroBench {nb} | per-call {mine}")
    results["neurobench_crosscheck"] = check
    results["parameter_count_original"] = sum(p.numel() for n, p in model.named_parameters() if ".step." not in n)

    with open(os.path.join(args.out_dir, "energy.json"), "w") as f:
        json.dump({"args": vars(args), "images": imgs, "E_MAC_pJ": E_MAC_PJ, "E_AC_pJ": E_AC_PJ, "results": results}, f, indent=2, default=float)
    report(results, args)


def report(results, args):
    names = [k for k in results if k.startswith(("ANN", "SNN"))]
    rows = ["config,MACs (G),ACs (G),synaptic energy (mJ),vs ANN,neuron updates (G),energy incl. neuron updates (mJ),vs ANN"]
    base = base2 = None
    summary = {}
    for k in names:
        mac, ac, e = energy_uj(results[k]["ops"])
        upd = results[k].get("neuron_updates", 0)
        e2 = e + upd * E_AC_PJ * 1e-6
        base = base or e
        base2 = base2 or e2
        summary[k] = (mac, ac, e, e2)
        rows.append(f"{k},{mac / 1e9:.2f},{ac / 1e9:.2f},{e / 1e3:.3f},{e / base:.2f}x,{upd / 1e9:.2f},{e2 / 1e3:.3f},{e2 / base2:.2f}x")
    with open(os.path.join(args.out_dir, "energy_table.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows))
    logging.info("\n" + "\n".join(rows))

    groups = ["patch embed", "Q/K/V proj", "attn Q·K / A·V", "attn out proj", "MLP fc1", "MLP fc2", "mu-law step scaling"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    y = np.arange(len(names))[::-1]
    left = np.zeros(len(names))
    for gi, g in enumerate(groups):
        vals = np.array([(results[k]["ops"].get(g, {}).get("MAC", 0) * E_MAC_PJ + results[k]["ops"].get(g, {}).get("AC", 0) * E_AC_PJ) * 1e-9 for k in names])
        if vals.sum() == 0:
            continue
        ax.barh(y, vals, left=left, color=CATEGORICAL[gi], height=0.6, label=g, edgecolor="#fcfcfb", linewidth=1.5)
        left += vals
    upd = np.array([results[k].get("neuron_updates", 0) * E_AC_PJ * 1e-9 for k in names])
    ax.barh(y, upd, left=left, color=CATEGORICAL[7], height=0.6, label="neuron membrane updates", edgecolor="#fcfcfb", linewidth=1.5, hatch="//")
    for yi, k in zip(y, names):
        ax.text(left[list(names).index(k)] + upd[list(names).index(k)], yi, f"  {summary[k][3] / 1e3:.2f} mJ", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, names)
    ax.set_xlabel("energy per image (mJ) · 45 nm: MAC 4.6 pJ, AC 0.9 pJ")
    ax.set_title(f"Per-image energy by component ({args.image_res}px, NeuroBench op counts)", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=7)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    for k, c in zip([n for n in names if n != "ANN"], CATEGORICAL[1:]):
        fr = results[k]["firing_rate"]
        ax.plot(list(fr), list(fr.values()), marker="o", ms=5, color=c, label=k)
    ax.set(ylabel="spikes / neuron / step", title="Firing rate by node type", yscale="log")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, args.out_dir, "E1_energy_breakdown.png")


if __name__ == "__main__":
    main()

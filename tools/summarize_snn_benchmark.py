"""Summarizes main.py benchmark runs of an ANN backbone and its SNN conversions.

Reads every `<run_dir>/benchmark_results.csv` under --root, prints the
average metrics per run, and plots each SNN run's per-category difference to
the ANN run.

Usage:
    python tools/summarize_snn_benchmark.py --root results/snn_full_mvtec
"""

import argparse
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snn_common import CATEGORICAL, INK, plt, save  # noqa: E402

METRICS = ["Image AUROC", "Image AUPR", "Pixel AUROC", "AU-PRO"]


def label(run_name: str) -> str:
    m = re.search(r"_snn-(.+?)_seed", run_name)
    if not m:
        return "ANN"
    spec = m.group(1)
    T = re.match(r"T(\d+)", spec).group(1)
    if "analog_attn" in spec:
        kind = "hybrid (analog attn)"
    elif "percentile" in spec:
        kind = "naive percentile"
    else:
        kind = "layer-wise+comp" + (" · attn×4" if "attnx4" in spec else "")
    return f"SNN T={T} · {kind}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="results/snn_full_mvtec")
    args = p.parse_args()

    runs = {}
    for csv in sorted(glob.glob(os.path.join(args.root, "*", "benchmark_results.csv"))):
        df = pd.read_csv(csv).set_index("Category")
        runs[label(Path(csv).parent.name)] = df
    if "ANN" not in runs:
        raise SystemExit("No ANN run found under --root.")
    order = ["ANN"] + sorted((k for k in runs if k != "ANN"), key=lambda k: (k.split("·", 1)[1], int(re.search(r"T=(\d+)", k).group(1))))

    rows = []
    for name in order:
        avg = runs[name].loc["Average", METRICS] if "Average" in runs[name].index else runs[name][METRICS].mean()
        n_cat = len([c for c in runs[name].index if c != "Average"])
        rows.append([name, n_cat] + [avg[m] for m in METRICS])
    table = pd.DataFrame(rows, columns=["Run", "#categories"] + METRICS)
    for m in METRICS:
        table[f"Δ {m}"] = table[m] - table.loc[table["Run"] == "ANN", m].values[0]
    pd.set_option("display.width", 200)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    table.to_csv(os.path.join(args.root, "summary.csv"), index=False, float_format="%.4f")

    snn_runs = [k for k in order if k != "ANN"]
    if not snn_runs:
        return
    ann = runs["ANN"]
    cats = [c for c in ann.index if c != "Average"]
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(13, 3.0 * len(METRICS)), sharex=True)
    width = 0.8 / len(snn_runs)
    x = np.arange(len(cats))
    for ax, m in zip(axes, METRICS):
        for k, name in enumerate(snn_runs):
            df = runs[name]
            delta = [(df.loc[c, m] - ann.loc[c, m]) * 100 if c in df.index else np.nan for c in cats]
            ax.bar(x - 0.4 + width * (k + 0.5), delta, width * 0.9, color=CATEGORICAL[k], label=name)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_ylabel(f"Δ {m} (pts)")
        ax.grid(axis="x", visible=False)
    axes[-1].set_xticks(x, cats, rotation=30, ha="right")
    fig.suptitle("SNN minus ANN, per MVTec AD category (percentage points; below 0 = SNN worse)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.975), ncol=len(snn_runs), frameon=False)
    save(fig, args.root, "snn_vs_ann_per_category.png")


if __name__ == "__main__":
    main()

# Aggregates the output of scripts/stability_investigation.sh into the comparison
# tables needed to sanity-check --stable_recon before trusting it in the full benchmark:
#   1. compute-matched comparison: ours (PCA1 aug30 + PCA2 aug30) vs baseline aug60
#   2. rank check: does observed q sit above the k2/D null baseline, or is it explained
#      by PCA simply retaining too large a rank?
#   3. low-q vs high-q ablation: is detection signal actually concentrated in the
#      low-q (unstable) directions that hard PCA mishandles?
#
# Usage: python tools/analyze_stability.py results/stability_investigation

import argparse
import json
from pathlib import Path

import pandas as pd

CONDITIONS_STAGE1 = ["baseline_aug30", "baseline_aug60", "ours_stable_aug30"]
CONDITIONS_STAGE2 = ["baseline_aug30", "ablation_keep_low_q", "ablation_keep_high_q"]


def _condition_from_path(root: Path, path: Path):
    rel = path.relative_to(root)
    return rel.parts[0] if rel.parts else None


def load_results(root: Path) -> pd.DataFrame:
    rows = []
    for csv_path in root.rglob("benchmark_results.csv"):
        condition = _condition_from_path(root, csv_path)
        if condition is None:
            continue
        df = pd.read_csv(csv_path)
        df = df[df["Category"] != "Average"].copy()
        df["condition"] = condition
        df["run_dir"] = str(csv_path.parent)
        rows.append(df)
    if not rows:
        raise FileNotFoundError(f"No benchmark_results.csv found under {root}")
    return pd.concat(rows, ignore_index=True)


def load_meta(root: Path) -> pd.DataFrame:
    rows = []
    for json_path in root.rglob("*_stable_recon_meta.json"):
        condition = _condition_from_path(root, json_path)
        if condition is None:
            continue
        with open(json_path) as f:
            meta = json.load(f)
        meta["condition"] = condition
        rows.append(meta)
    return pd.DataFrame(rows)


def compute_matched_table(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    sub = results[results["condition"].isin(CONDITIONS_STAGE1)]
    return sub.pivot_table(
        index="Category", columns="condition", values=metric, aggfunc=["mean", "std", "count"]
    )


def paired_delta(results: pd.DataFrame, metric: str):
    sub = results[results["condition"].isin(["baseline_aug60", "ours_stable_aug30"])]
    wide = sub.pivot_table(index=["Category", "Seed"], columns="condition", values=metric)
    wide = wide.dropna(subset=[c for c in ("baseline_aug60", "ours_stable_aug30") if c in wide.columns])
    if "baseline_aug60" not in wide.columns or "ours_stable_aug30" not in wide.columns:
        return wide, None, None, None
    wide["delta"] = wide["ours_stable_aug30"] - wide["baseline_aug60"]

    summary = wide.groupby("Category")["delta"].agg(mean="mean", std="std", count="count")
    summary["frac_seeds_ours_wins"] = wide.groupby("Category")["delta"].apply(lambda s: (s > 0).mean())

    overall = wide["delta"].agg(["mean", "std", "count"])
    overall_win = (wide["delta"] > 0).mean()
    return wide, summary, overall, overall_win


def rank_check_table(meta: pd.DataFrame) -> pd.DataFrame:
    if meta.empty:
        return meta
    agg = meta.groupby(["condition", "category"]).agg(
        D=("D", "mean"),
        k1=("k1", "mean"),
        k2=("k2", "mean"),
        k2_over_D=("k2_over_D", "mean"),
        q_mean=("q_mean", "mean"),
        q_mean_minus_null=("q_mean_minus_null", "mean"),
        n_seeds=("seed", "nunique"),
    )
    agg["possibly_inflated"] = agg["q_mean_minus_null"] < 0.05
    return agg


def ablation_table(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    sub = results[results["condition"].isin(CONDITIONS_STAGE2)]
    return sub.pivot_table(index="Category", columns="condition", values=metric, aggfunc=["mean", "std"])


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate scripts/stability_investigation.sh output into comparison tables."
    )
    parser.add_argument(
        "root", type=Path, help="Root dir, e.g. results/stability_investigation"
    )
    parser.add_argument(
        "--metric",
        default="Image AUROC",
        choices=["Image AUROC", "Image AUPR", "Pixel AUROC", "AU-PRO", "Image F1", "Pixel F1"],
    )
    args = parser.parse_args()

    results = load_results(args.root)
    meta = load_meta(args.root)

    pd.set_option("display.width", 160)

    conditions_found = sorted(results["condition"].unique())
    print(f"\n=== Loaded {len(results)} rows across conditions: {conditions_found} ===")

    print(f"\n=== Stage 1: compute-matched comparison ({args.metric}, mean/std/count over seeds) ===")
    if set(CONDITIONS_STAGE1).issubset(set(conditions_found)):
        print(compute_matched_table(results, args.metric))

        wide, summary, overall, overall_win = paired_delta(results, args.metric)
        if summary is not None:
            print("\n--- Ours(aug30+30, stable) - Baseline(aug60, compute-matched), paired by (category, seed) ---")
            print(summary)
            print(
                f"\nOverall: mean delta={overall['mean']:.4f}, std={overall['std']:.4f}, "
                f"n={int(overall['count'])}, fraction of (category, seed) pairs where ours wins={overall_win:.2%}"
            )
    else:
        print(f"Skipping: missing conditions {set(CONDITIONS_STAGE1) - set(conditions_found)}")

    print("\n=== Rank sanity check: D, k1, k2, k2/D vs observed q (stable_recon conditions only) ===")
    rc = rank_check_table(meta)
    if not rc.empty:
        print(rc)
        print(
            "\nRule of thumb: if q_mean_minus_null (observed mean(q) minus the k2/D null "
            "baseline) is small, the measured stability is largely explained by rank alone "
            "(PCA retaining too many dimensions relative to D), not by directions that are "
            "genuinely reproducible across independent augmentation draws."
        )
    else:
        print("No *_stable_recon_meta.json files found (need --stable_recon runs).")

    print(f"\n=== Stage 2: low-q vs high-q ablation ({args.metric}, mean/std over seeds) ===")
    if set(CONDITIONS_STAGE2) & set(conditions_found):
        print(ablation_table(results, args.metric))
        print(
            "\nIf 'ablation_keep_low_q' tracks close to 'baseline_aug30' (or clearly beats "
            "chance), the low-q directions carry real detection signal that hard "
            "(all-or-nothing) PCA truncation discards or fully keeps incorrectly -- "
            "supporting the idea that low-q instability is linked to hard-PCA failure "
            "cases. If 'ablation_keep_low_q' collapses toward chance-level AUROC, the "
            "low-q subspace is mostly noise and q-weighting is just filtering it out."
        )
    else:
        print("Skipping: no ablation_keep_low_q / ablation_keep_high_q runs found.")


if __name__ == "__main__":
    main()

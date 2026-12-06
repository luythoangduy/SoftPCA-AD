#!/bin/bash
# Sanity-checks for --stable_recon before trusting it in the full benchmark.
#
# Question being tested: does --stable_recon actually help, or is the q-weighting
# just (a) an artifact of PCA retaining too large a rank (q ~= k2/D under a random-
# subspace null model), and/or (b) an illusion caused by PCA2 giving "ours" more
# effective training data (aug30 + aug30 = 60 augmentations) than the aug30 baseline?
#
# Stages (run in order, inspect results before moving to the next):
#   1. Rank sanity check + compute-matched baseline, multi-seed, on 5 categories.
#        baseline_aug30      : plain PCA, aug_count=30                 (compute ~= 2x31 img/shot)
#        baseline_aug60      : plain PCA, aug_count=60, compute-matched to "ours" (~= 2x61 img/shot)
#        ours_stable_aug30   : --stable_recon, aug_count=30 (PCA1 aug30 + PCA2 aug30, ~= 4x31 img/shot)
#      Compare: does ours_stable_aug30 beat baseline_aug60 (fair fight), not just baseline_aug30?
#      D/k1/k2/k2-over-D and q vs the k2/D null baseline are logged automatically by
#      main.py whenever --stable_recon is passed (see *_stable_recon_meta.json per run).
#   2. Ablation: is low-q direction actually where hard PCA fails, or noise?
#        ablation_keep_low_q  : reconstruction uses ONLY the bottom recon_weight_frac
#                                components by q (rest zeroed)
#        ablation_keep_high_q : reconstruction uses ONLY the top recon_weight_frac
#                                components by q (rest zeroed)
#      If keep_low_q performs close to baseline (or captures most of the true-positive
#      signal that continuous weighting recovers), low-q directions matter and hard
#      PCA's all-or-nothing truncation is plausibly the failure mode. If keep_low_q is
#      near-random noise, q is just down-weighting garbage that was never informative.
#
# Only after reviewing stages 1-2 should you move to scripts/benchmark_few_shot.sh
# (K=1/2/4) and scripts/benchmark_full_shot.sh with --stable_recon added.

set -euo pipefail
mkdir -p logs

# --- Config (override via env, e.g. `MVTEC_PATH=/data/mvtec bash scripts/stability_investigation.sh`) ---
MVTEC_PATH="${MVTEC_PATH:-../datasets/mvtec-ad}"
MODEL_CKPT="${MODEL_CKPT:-facebook/dinov3-vitb16-pretrain-lvd1689m}"
IMAGE_RES="${IMAGE_RES:-512}"
K_SHOT="${K_SHOT:-1}"
PCA_EV="${PCA_EV:-0.99}"
# ViT-B/16 only has 12 transformer blocks; the repo-wide --layers default
# (-12..-18) is tuned for DINOv2-giant (many more blocks) and will IndexError
# here. Matches kaggle_notebooks/dinov3_stable_recon.ipynb's ViT-B/16 config.
LAYERS="${LAYERS:--4,-5}"
CATEGORIES="capsule screw wood cable pill"
SEEDS="0 1 2 3 4"
OUTROOT="results/stability_investigation"

# facebook/dinov3-* checkpoints are gated on HuggingFace; export HF_TOKEN (or set the
# Kaggle Secret HF_TOKEN) before running, or override MODEL_CKPT with an ungated
# checkpoint such as facebook/dinov2-with-registers-large.

run() {
    local outdir="$1"; local seed="$2"; shift 2
    # Resumable: main.py only writes benchmark_results.csv after ALL categories in a
    # run finish, so its presence for this (outdir, seed) means this exact condition
    # already completed (e.g. after the process got killed partway through the sweep
    # and we're restarting) — skip it instead of recomputing.
    if compgen -G "$outdir"/*_seed"$seed"/benchmark_results.csv > /dev/null 2>&1; then
        echo "--- $outdir seed=$seed (already done, skipping) ---"
        return 0
    fi
    echo "--- $outdir seed=$seed ---"
    # A single failing run (e.g. a transient OOM on one category) shouldn't kill an
    # unattended multi-hour sweep; report it and keep going instead of `set -e` exiting.
    if ! python -u main.py \
        --dataset_name mvtec_ad \
        --dataset_path "$MVTEC_PATH" \
        --categories $CATEGORIES \
        --image_res "$IMAGE_RES" \
        --k_shot "$K_SHOT" \
        --model_ckpt "$MODEL_CKPT" \
        --layers="$LAYERS" \
        --pca_ev "$PCA_EV" \
        --outdir "$outdir" \
        --seed "$seed" \
        "$@"; then
        echo "!!! FAILED: $outdir seed=$seed $* (continuing)" >&2
    fi
}

echo "=== Stage 1: rank check + compute-matched baseline, seeds: $SEEDS ==="
for seed in $SEEDS; do
    run "$OUTROOT/baseline_aug30"    "$seed" --aug_count 30
    run "$OUTROOT/baseline_aug60"    "$seed" --aug_count 60
    run "$OUTROOT/ours_stable_aug30" "$seed" --aug_count 30 --stable_recon
done

# Per-category variant: same as run() but one category per invocation, so a kill
# mid-sweep only loses the current category's progress instead of all 5.
run_cat() {
    local outdir="$1"; local seed="$2"; local cat="$3"; shift 3
    local cat_outdir="$outdir/$cat"
    if compgen -G "$cat_outdir"/*_seed"$seed"/benchmark_results.csv > /dev/null 2>&1; then
        echo "--- $cat_outdir seed=$seed (already done, skipping) ---"
        return 0
    fi
    echo "--- $cat_outdir seed=$seed ---"
    if ! python -u main.py \
        --dataset_name mvtec_ad \
        --dataset_path "$MVTEC_PATH" \
        --categories "$cat" \
        --image_res "$IMAGE_RES" \
        --k_shot "$K_SHOT" \
        --model_ckpt "$MODEL_CKPT" \
        --layers="$LAYERS" \
        --pca_ev "$PCA_EV" \
        --outdir "$cat_outdir" \
        --seed "$seed" \
        "$@"; then
        echo "!!! FAILED: $cat_outdir seed=$seed $* (continuing)" >&2
    fi
}

echo "=== Stage 2: low-q vs high-q ablation, seeds: $SEEDS ==="
for seed in $SEEDS; do
    for cat in $CATEGORIES; do
        run_cat "$OUTROOT/ablation_keep_low_q"  "$seed" "$cat" --aug_count 30 --stable_recon --recon_weight_mode keep_low_q
        run_cat "$OUTROOT/ablation_keep_high_q" "$seed" "$cat" --aug_count 30 --stable_recon --recon_weight_mode keep_high_q
    done
done

echo "=== Done. Aggregate with: python tools/analyze_stability.py $OUTROOT ==="

"""Shared helpers for the SNN analysis tools: data paths, preprocessing,
feature-similarity metrics and the figure style."""

import glob
import logging
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoImageProcessor  # noqa: E402

# Make `subspacead` importable from every tool.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------------- figure style

# Validated palette (dataviz reference palette): ordinal blue ramp for T,
# categorical slots for series, blue/red poles for spike polarity.
T_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
POS, NEG, NEUTRAL = "#2a78d6", "#e34948", "#f0efec"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])
SEQ.set_bad("#e4e3df")

plt.rcParams.update(
    {
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb",
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2,
        "font.size": 9,
    }
)


def save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"saved {path}")


# ----------------------------------------------------------------------------- data


def mvtec_train(root, cat):
    return sorted(glob.glob(os.path.join(root, cat, "train", "good", "*.png")))


def mvtec_test(root, cat):
    return sorted(glob.glob(os.path.join(root, cat, "test", "*", "*.png")))


def gt_mask(root, cat, path, res):
    """(res, res) uint8 ground-truth mask of a test image (zeros for good ones)."""
    p = Path(path)
    if p.parent.name == "good":
        return np.zeros((res, res), np.uint8)
    m = Image.open(os.path.join(root, cat, "ground_truth", p.parent.name, f"{p.stem}_mask.png"))
    return (np.array(m.convert("L").resize((res, res), Image.Resampling.NEAREST)) > 0).astype(np.uint8)


class Preprocessor:
    """Hugging Face image processor at a fixed square resolution (no crop),
    matching FeatureExtractor._hf_preprocess with docrop=False."""

    def __init__(self, ckpt, res):
        self.proc = AutoImageProcessor.from_pretrained(ckpt)
        self.res = res

    def load(self, path):
        return Image.open(path).convert("RGB")

    def __call__(self, paths):
        imgs = [self.load(p) for p in paths]
        size = {"height": self.res, "width": self.res}
        px = self.proc(images=imgs, return_tensors="pt", do_resize=True, size=size, do_center_crop=False)
        return px.pixel_values.to(DEVICE)

    def display(self, path):
        return np.array(self.load(path).resize((self.res, self.res), Image.Resampling.BICUBIC))


# ----------------------------------------------------------------------------- feature similarity


def cos_rows(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1, eps=1e-8)


def rel_l2(a, b):
    return (a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-8)


def linear_cka(x, y):
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    hsic = (x.T @ y).norm() ** 2
    return (hsic / ((x.T @ x).norm() * (y.T @ y).norm())).item()

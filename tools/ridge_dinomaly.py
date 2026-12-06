"""Few-shot (or full) Dinomaly with ridge attention instead of linear attention.

Frozen DINOv2-reg ViT-B/14 encoder -> noisy bottleneck -> 8-block decoder that is
trained by reverse distillation (see src/subspacead/core/ridge_dinomaly.py).

A method is `<attention>[+bal]`:
    linear       Dinomaly's linear attention (baseline)
    ridge        ridge attention, context = the tokens of the same image
    linear_knn   linear attention, context = k nearest normal patches of every patch
    ridge_knn    ridge attention, context = k nearest normal patches of every patch
    +bal         feature balancing: every teacher channel is divided by its RMS on the
                 normal images, so that a few large channels do not dominate the loss
                 and the score
linear_knn separates the effect of the kNN context from that of the ridge regression.

While training, a patch may not retrieve itself: its whole image is excluded from
the bank, or, with 1 shot, the patches within --knn_exclude cells around it.

Every method shares the data, seed, schedule and scoring; only the part named
above changes. The test set is used for evaluation only, after the last iteration.

Settings: "unified" trains one model on the k shots of all categories (Dinomaly's
multi-class setting); "per_class" trains one model per category.

Usage:
    python tools/ridge_dinomaly.py --shots 1,2,4 --seeds 0 --methods linear,ridge,ridge+bal
    python tools/ridge_dinomaly.py --shots 0 --iters 10000      # 0 = all normal images
"""

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import kornia
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import compute_aupro  # noqa: E402  (same AU-PRO as the benchmark)
from ridge_rd_fewshot import ALL_CATEGORIES, rank_auc  # noqa: E402
from snn_common import CATEGORICAL, DEVICE, INK, mvtec_test, mvtec_train, plt, save  # noqa: E402

from subspacead.core.ridge_dinomaly import KINDS, ClippedAdamW, RidgeDinomaly, hard_mining_cosine_loss  # noqa: E402

PIX = 256  # resolution of the maps used for the metrics, as in Dinomaly
AMP = DEVICE.type == "cuda"  # fp16 for the MLPs; attention, solves and loss stay in fp32
SMALL_GPU = AMP and torch.cuda.get_device_properties(0).total_memory < 12e9  # recompute activations to save memory
MAX_CACHED = 128  # up to this many training images, the encoder features are kept on the GPU; also the bank size


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="datasets/mvtec-ad")
    p.add_argument("--categories", default=ALL_CATEGORIES)
    p.add_argument("--setting", choices=["unified", "per_class"], default="unified")
    p.add_argument("--shots", default="1,2,4", help="normal images per category; 0 = all of them")
    p.add_argument("--seeds", default="0")
    p.add_argument("--methods", default="linear,ridge,linear_knn,ridge_knn,ridge_knn+bal")
    p.add_argument("--lam", type=float, default=0.1, help="ridge strength relative to the mean eigenvalue of K^T K")
    p.add_argument("--knn", type=int, default=16, help="normal patches in the context of every patch")
    p.add_argument("--knn_exclude", type=int, default=3, help="1-shot training: radius (patches) that a patch may not retrieve from")
    p.add_argument("--knn_patches", type=int, default=256,
                   help="knn methods: random patches per image and training step (patches are independent there); 0 = all")
    p.add_argument("--iters", type=int, default=1000, help="Dinomaly uses 10000 on the full training set")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--drop", type=float, default=0.2, help="dropout of the noisy bottleneck")
    p.add_argument("--model_ckpt", default="facebook/dinov2-with-registers-base")
    p.add_argument("--target_layers", default="2,3,4,5,6,7,8,9", help="0-based encoder blocks to reconstruct")
    p.add_argument("--resize", type=int, default=448)
    p.add_argument("--crop", type=int, default=392)
    p.add_argument("--aupro", action="store_true")
    p.add_argument("--resume", action="store_true", help="skip runs already in out_dir/results.csv")
    p.add_argument("--out_dir", default="results/ridge_dinomaly")
    args = p.parse_args()
    for m in args.methods.split(","):
        if m.removesuffix("+bal") not in KINDS:
            p.error(f"unknown method: {m}")
    return args


# ============================================================================ data


def load_image(path, args, mode="RGB"):
    """Resize + centre crop (as Dinomaly), uint8."""
    off = (args.resize - args.crop) // 2
    img = Image.open(path).convert(mode).resize((args.resize, args.resize), Image.Resampling.BILINEAR)
    return np.array(img.crop((off, off, off + args.crop, off + args.crop)))


def load_images(paths, args):
    with ThreadPoolExecutor(8) as ex:
        return torch.from_numpy(np.stack(list(ex.map(lambda p: load_image(p, args), paths)))).permute(0, 3, 1, 2)


def load_mask(cat, path, args):
    p = Path(path)
    if p.parent.name == "good":
        return np.zeros((PIX, PIX), np.uint8)
    m = load_image(os.path.join(args.data_root, cat, "ground_truth", p.parent.name, f"{p.stem}_mask.png"), args, "L")
    return F.interpolate(torch.from_numpy((m > 0).astype(np.uint8))[None, None], size=PIX, mode="nearest")[0, 0].numpy()


class Encoder:
    """Frozen DINOv2: uint8 images -> fused tokens and the two teacher feature groups."""

    def __init__(self, args):
        self.model = AutoModel.from_pretrained(args.model_ckpt).eval().requires_grad_(False).to(DEVICE)
        cfg = self.model.config
        self.dim, self.heads = cfg.hidden_size, cfg.num_attention_heads
        self.n_prefix = 1 + getattr(cfg, "num_register_tokens", 0)
        self.grid = args.crop // cfg.patch_size
        self.layers = [int(x) + 1 for x in args.target_layers.split(",")]  # hidden_states[0] is the embedding
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, images):
        x = (images.to(DEVICE).float() / 255 - self.mean) / self.std
        with torch.autocast(DEVICE.type, torch.float16, enabled=AMP):
            hs = self.model(pixel_values=x, output_hidden_states=True).hidden_states
        hs = torch.stack([hs[i].float() for i in self.layers])
        half = len(hs) // 2
        teacher = torch.stack([hs[:half].mean(0), hs[half:].mean(0)])[:, :, self.n_prefix :]
        return hs.mean(0), teacher  # (B, 1 + R + P, C), (2, B, P, C)


class TrainSet:
    """Normal images; the encoder features are cached when there are few of them."""

    def __init__(self, images, encoder):
        self.images, self.encoder, self.cache = images, encoder, None
        if len(images) <= MAX_CACHED:
            parts = [[t.half() for t in encoder(images[i : i + 8])] for i in range(0, len(images), 8)]
            self.cache = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts], dim=1)

    def get(self, idx):
        if self.cache is None:
            return self.encoder(self.images[idx])
        idx = idx.to(DEVICE)
        return self.cache[0][idx].float(), self.cache[1][:, idx].float()

    def channel_rms(self):
        sq, n = 0.0, 0
        for idx in torch.arange(len(self.images)).split(16):
            sq, n = sq + self.get(idx)[1].square().mean(2, keepdim=True).sum(1, keepdim=True), n + len(idx)
        return (sq / n).sqrt().clamp_min(1e-6)  # (2, 1, 1, C)


class NormalBank:
    """Patches of the normal images, searched by cosine similarity of the fused encoder features."""

    def __init__(self, data, exclude_image, args):
        n = len(data.images)
        self.ids = torch.linspace(0, n - 1, min(n, MAX_CACHED)).round().long()  # evenly over the categories
        enc = data.encoder
        tokens = torch.cat([data.get(i)[0][:, enc.n_prefix :].half() for i in self.ids.split(8)])
        self.per_image = tokens.shape[1]
        self.tokens = tokens.flatten(0, 1)
        self.unit = F.normalize(self.tokens.float(), dim=-1).half()
        self.k, self.n_prefix = args.knn, enc.n_prefix
        yx = torch.cartesian_prod(torch.arange(enc.grid), torch.arange(enc.grid)).to(DEVICE)
        near = (yx[:, None] - yx[None]).abs().amax(-1) <= args.knn_exclude
        self.blocked = torch.ones_like(near) if exclude_image else near  # within the query's own image
        self.cache = {}

    @torch.no_grad()
    def neighbours(self, fused, image_ids=None):
        """(B, P, k) bank indices; image_ids = training images whose own patches are excluded."""
        out = []
        for b, x in enumerate(fused[:, self.n_prefix :]):
            i = None if image_ids is None else int(image_ids[b])
            if i is None or i not in self.cache:
                sim = F.normalize(x, dim=-1).half() @ self.unit.T
                if i is not None:
                    for pos in (self.ids == i).nonzero().flatten().tolist():
                        sim[:, pos * self.per_image : (pos + 1) * self.per_image].masked_fill_(self.blocked, -2)
                idx = sim.topk(self.k, dim=-1).indices
                if i is not None:
                    self.cache[i] = idx
            else:
                idx = self.cache[i]
            out.append(idx)
        return torch.stack(out)

    def context(self, fused, image_ids=None, patches=slice(None)):
        """Only the retrieved tokens are passed on: (M, C) and (B, P, k) indices into them."""
        used, idx = self.neighbours(fused, image_ids)[:, patches].unique(return_inverse=True)
        return self.tokens[used].float(), idx


# ============================================================================ training and evaluation


def batches(n, batch_size, generator):
    """Endless shuffled batches; sets smaller than a batch are repeated (dropout noise differs)."""
    pool = torch.empty(0, dtype=torch.long)
    while True:
        while len(pool) < batch_size:
            pool = torch.cat([pool, torch.randperm(n, generator=generator)])
        yield pool[:batch_size]
        pool = pool[batch_size:]


def train(data, bank, method, seed, args):
    torch.manual_seed(seed)
    enc = data.encoder
    model = RidgeDinomaly(enc.dim, enc.heads, kind=method.removesuffix("+bal"), lam=args.lam, drop=args.drop, n_prefix=enc.n_prefix,
                          checkpointing=SMALL_GPU).to(DEVICE)
    if method.endswith("+bal"):
        model.channel_rms.copy_(data.channel_rms())
    opt = ClippedAdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=AMP)
    warmup, final = min(100, args.iters // 10), args.lr / 10
    it_batches = batches(len(data.images), args.batch_size, torch.Generator().manual_seed(seed))
    ramp = min(1000, max(1, args.iters // 2))  # iterations until hard mining reaches p = 0.9
    t0 = time.time()
    for it in range(args.iters):
        if it < warmup:
            lr = args.lr * it / warmup
        else:
            lr = final + 0.5 * (args.lr - final) * (1 + math.cos(math.pi * (it - warmup) / (args.iters - warmup)))
        opt.param_groups[0]["lr"] = lr
        ids = next(it_batches)
        fused, teacher = data.get(ids)
        context = ()
        if model.knn:
            sel = torch.randperm(teacher.shape[2], device=DEVICE)[: args.knn_patches or None]
            context = bank.context(fused, ids, sel)
            fused, teacher = torch.cat([fused[:, : enc.n_prefix], fused[:, enc.n_prefix + sel]], 1), teacher[:, :, sel]
        with torch.autocast(DEVICE.type, torch.float16, enabled=AMP):
            pred = model(fused, *context)
        loss = hard_mining_cosine_loss(model.target(teacher), pred.float(), p=min(0.9 * it / ramp, 0.9))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        scaler.step(opt)
        scaler.update()
        if (it + 1) % 500 == 0 or it + 1 == args.iters:
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError(f"{method}: loss is {value} at iteration {it + 1}")
            logging.info(f"  {method} iter {it + 1}/{args.iters} loss {value:.4f} ({(it + 1) / (time.time() - t0):.1f} it/s)")
    return model.eval()


@torch.no_grad()
def anomaly_maps(model, bank, encoder, images, args):
    maps = []
    for i in range(0, len(images), 8):
        fused, teacher = encoder(images[i : i + 8])
        context = bank.context(fused) if model.knn else ()
        dist = 1 - F.cosine_similarity(model.target(teacher), model(fused, *context), dim=-1)  # (2, B, P)
        dist = dist.transpose(0, 1).unflatten(-1, (encoder.grid, encoder.grid))
        big = F.interpolate(dist, size=args.crop, mode="bilinear", align_corners=True).mean(1, keepdim=True)
        big = F.interpolate(big, size=PIX, mode="bilinear", align_corners=False)
        maps.append(kornia.filters.gaussian_blur2d(big, (5, 5), (4.0, 4.0))[:, 0])
    return torch.cat(maps)


def evaluate(model, bank, encoder, test, args):
    maps = anomaly_maps(model, bank, encoder, test["images"], args)
    img = maps.flatten(1).topk(PIX * PIX // 100, dim=1).values.mean(1).cpu().numpy()
    row = {"image_auroc": roc_auc_score(test["labels"], img),
           "pixel_auroc": rank_auc(maps.flatten(), torch.from_numpy(test["masks"]).to(DEVICE).flatten())}
    if args.aupro:
        row["aupro"] = compute_aupro(maps.cpu().numpy(), test["masks"])
    return row


def load_test(cat, args):
    paths = mvtec_test(args.data_root, cat)
    if not paths:
        raise FileNotFoundError(f"no test images for '{cat}' in {args.data_root}")
    return {"images": load_images(paths, args),
            "labels": np.array([Path(p).parent.name != "good" for p in paths], int),
            "masks": np.stack([load_mask(cat, p, args) for p in paths])}


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.makedirs(args.out_dir, exist_ok=True)
    cats, methods = args.categories.split(","), args.methods.split(",")
    shots, seeds = [int(s) for s in args.shots.split(",")], [int(s) for s in args.seeds.split(",")]
    csv, cfg_path = os.path.join(args.out_dir, "results.csv"), os.path.join(args.out_dir, "args.json")

    # Runs may only be merged when everything except the run list is identical.
    free = {"shots", "seeds", "methods", "resume", "out_dir", "data_root"}
    cfg = {k: v for k, v in vars(args).items() if k not in free}
    rows = []
    if args.resume and os.path.exists(csv):
        with open(cfg_path) as f:
            old = {k: v for k, v in json.load(f).items() if k not in free}
        if old != cfg:
            raise SystemExit(f"--resume: {args.out_dir} was made with other settings; use another --out_dir")
        rows = pd.read_csv(csv).to_dict("records")
    with open(cfg_path, "w") as f:
        json.dump(vars(args), f, indent=2)
    done = {(r["shots"], r["seed"], r["method"], r["category"]) for r in rows}

    encoder = Encoder(args)
    logging.info("loading test images")
    tests = {c: load_test(c, args) for c in cats}
    groups = [cats] if args.setting == "unified" else [[c] for c in cats]
    for k in shots:
        for seed in seeds:
            for group in groups:
                todo = [m for m in methods if any((k, seed, m, c) not in done for c in group)]
                if not todo:
                    continue
                paths = []
                for c in group:
                    normal = mvtec_train(args.data_root, c)
                    paths += normal if k == 0 else random.Random(seed).sample(normal, k)
                data = TrainSet(load_images(paths, args), encoder)
                bank = NormalBank(data, exclude_image=k != 1, args=args) if any("_knn" in m for m in todo) else None
                for m in todo:
                    logging.info(f"{m}: {k or 'all'} shot(s), seed {seed}, {len(paths)} images, {group[0] if len(group) == 1 else 'unified'}")
                    model = train(data, bank, m, seed, args)
                    new = [{"category": c, "shots": k, "seed": seed, "method": m, **evaluate(model, bank, encoder, tests[c], args)} for c in group]
                    keys = {(r["shots"], r["seed"], r["method"], r["category"]) for r in new}
                    rows = [r for r in rows if (r["shots"], r["seed"], r["method"], r["category"]) not in keys] + new
                    pd.DataFrame(rows).to_csv(csv, index=False)
                    mean = pd.DataFrame(new).drop(columns=["category", "shots", "seed", "method"]).mean()
                    logging.info("  -> " + ", ".join(f"{n} {v:.4f}" for n, v in mean.items()))
                    del model
                    torch.cuda.empty_cache()
    report(pd.DataFrame(rows), args)


def report(df, args):
    metrics = [m for m in ("image_auroc", "pixel_auroc", "aupro") if m in df]
    methods, shots = list(dict.fromkeys(df.method)), sorted(df.shots.unique(), key=lambda k: k or math.inf)
    table = df.groupby(["shots", "method"])[metrics].mean()
    table.reset_index().to_csv(os.path.join(args.out_dir, "summary.csv"), index=False, float_format="%.4f")
    logging.info("\n" + table.to_string(float_format=lambda x: f"{x:.4f}"))

    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 3.8), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for i, m in enumerate(methods):
            vals = [table[metric].get((k, m), np.nan) for k in shots]
            ax.plot(range(len(shots)), vals, "o-", color=CATEGORICAL[i], label=m)
        ax.set(xticks=range(len(shots)), xticklabels=[f"{k}-shot" if k else "full" for k in shots], title=metric.replace("_", " "))
    axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(f"Dinomaly decoder attention, {args.setting} ({df.category.nunique()} categories, {df.seed.nunique()} seed(s))",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, args.out_dir, "summary.png")


if __name__ == "__main__":
    main()

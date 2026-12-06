"""Dinomaly-style reverse distillation with a ridge-attention decoder.

A frozen DINOv2 encoder is the teacher. Its middle features are fused, passed
through a noisy (dropout) bottleneck and reconstructed by a trainable ViT
decoder; the anomaly score is the cosine distance between teacher and decoder.
This follows Dinomaly (Guo et al., CVPR 2025). Only the attention of the decoder
blocks changes, along two independent axes. With phi(x) = elu(x) + 1, per head:

Attention rule
    linear (Dinomaly)  y(q) = phi(q)^T  sum_i phi(k_i) v_i^T  /  phi(q)^T sum_i phi(k_i)
    ridge              y(q) = phi(q)^T W,
                       W = argmin_W ||phi(K) W - V||^2 + lam ||W||^2
                         = (phi(K)^T phi(K) + lam I)^-1 phi(K)^T V
                         = phi(K)^T (phi(K) phi(K)^T + lam I)^-1 V

Context (the tokens that K and V come from)
    self               all tokens of the same image, as in Dinomaly
    knn                for every patch, its k nearest patches in a bank of NORMAL
                       images, retrieved with the frozen encoder features. The
                       regression then never sees the test image, so a defect is
                       not part of the context that reconstructs it.

The regression is solved in closed form in every forward pass, while the
projections that produce Q, K, V are trained by the distillation loss, whose
gradient flows through the solve. All variants have the same parameters.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

KINDS = ("linear", "ridge", "linear_knn", "ridge_knn")


def spd_inverse(A):
    """Batched inverse of small symmetric positive definite matrices (Gauss-Jordan,
    which needs no pivoting for them). Plain tensor operations on purpose: the batched
    torch.linalg.solve crashed on Colab with an illegal memory access inside MAGMA
    (magma_sgetrf_batched)."""
    A = A.clone()
    for i in range(A.shape[-1]):
        pivot = A[..., i, i].clone().unsqueeze(-1)
        row, col = A[..., i, :] / pivot, A[..., :, i].clone()
        A.addcmul_(col.unsqueeze(-1), row.unsqueeze(-2), value=-1)
        A[..., i, :] = row
        A[..., :, i] = -col / pivot
        A[..., i, i] = 1 / pivot.squeeze(-1)
    return A


class SPDSolve(torch.autograd.Function):
    """X = A^-1 B with the implicit gradient dB = A^-1 dX, dA = -dB X^T."""

    @staticmethod
    def forward(ctx, A, B):
        inv = spd_inverse(A)
        X = inv @ B
        ctx.save_for_backward(inv, X)
        return X

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        inv, X = ctx.saved_tensors
        grad_B = inv @ grad
        return -grad_B @ X.transpose(-2, -1), grad_B


def ridge_solve(gram, rhs, lam):
    """(gram + lam * mean eigenvalue * I)^-1 rhs, batched."""
    ridge = lam * gram.diagonal(dim1=-2, dim2=-1).mean(-1)
    eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
    return SPDSolve.apply(gram + ridge[..., None, None] * eye, rhs)


class DecoderAttention(nn.Module):
    def __init__(self, dim, num_heads, kind="linear", lam=0.1):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown attention kind: {kind}")
        self.num_heads, self.lam = num_heads, lam
        self.ridge, self.knn = kind.startswith("ridge"), kind.endswith("_knn")
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def project(self, x):
        q, k, v = self.qkv(x).unflatten(-1, (3, self.num_heads, -1)).unbind(-3)  # (..., heads, d)
        return F.elu(q) + 1, F.elu(k) + 1, v

    def forward(self, x, context=None, idx=None):
        """x (B, N, C); for knn also context tokens (M, C) and neighbours idx (B, N, k) into them."""
        with torch.autocast(x.device.type, enabled=False):  # sums over tokens and solves need full precision
            return self.attend(x if x.dtype == torch.float64 else x.float(), context, idx)

    def attend(self, x, context, idx):
        q, k, v = self.project(x)
        if not self.knn:
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, heads, N, d)
            kv = k.transpose(-2, -1) @ v
            if self.ridge:
                y = q @ ridge_solve(k.transpose(-2, -1) @ k, kv, self.lam)
            else:
                y = q @ kv / (q @ k.sum(-2).unsqueeze(-1))
            return self.proj(y.transpose(1, 2).flatten(2))
        _, k, v = self.project(context.to(x.dtype))
        k, v = (t[idx].transpose(2, 3) for t in (k, v))  # (B, N, heads, k, d)
        a = k @ q.unsqueeze(-1)  # (B, N, heads, k, 1)
        if self.ridge:
            a = ridge_solve(k @ k.transpose(-2, -1), a, self.lam)
        else:
            a = a / a.sum(-2, keepdim=True)
        return self.proj((a * v).sum(-2).flatten(2))


class DecoderBlock(nn.Module):
    def __init__(self, dim, num_heads, kind, lam):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-8)
        self.attn = DecoderAttention(dim, num_heads, kind, lam)
        self.norm2 = nn.LayerNorm(dim, eps=1e-8)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x, context=None, idx=None):
        x = x + self.attn(self.norm1(x), None if context is None else self.norm1(context), idx)
        return x + self.mlp(self.norm2(x))


class RidgeDinomaly(nn.Module):
    """Trainable part (bottleneck + decoder). The frozen encoder stays outside.

    forward: fused encoder tokens (B, 1 + R + P, C) -> two decoder feature
    groups (2, B, P, C), matching the encoder groups [shallow, deep]. The knn
    kinds also take the normal context: fused tokens (M, C) and the neighbours
    (B, P, k) of every patch. Their context passes through the same bottleneck
    and is shared by all blocks, like the memory of a Transformer decoder.
    """

    def __init__(self, dim=768, num_heads=12, depth=8, kind="linear", lam=0.1, drop=0.2, n_prefix=5, checkpointing=False):
        super().__init__()
        self.n_prefix, self.knn = n_prefix, kind.endswith("_knn")
        self.checkpointing = checkpointing and self.knn  # the gathered (B, P, k, C) neighbours are large
        self.bottleneck = nn.Sequential(
            nn.Dropout(drop), nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(drop), nn.Linear(dim * 4, dim), nn.Dropout(drop)
        )
        self.decoder = nn.ModuleList(DecoderBlock(dim, num_heads, kind, lam) for _ in range(depth))
        # RMS of every teacher channel on the normal images; ones = balancing off.
        self.register_buffer("channel_rms", torch.ones(2, 1, 1, dim))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
                nn.init.zeros_(m.bias)

    def forward(self, x, context=None, idx=None):
        if self.knn:  # CLS and registers have no neighbours and would not interact with the patches
            x, context = x[:, self.n_prefix :], self.bottleneck(context)
        x = self.bottleneck(x)
        outs = []
        for blk in self.decoder:
            if self.checkpointing and torch.is_grad_enabled():
                x = checkpoint(blk, x, context, idx, use_reentrant=False)
            else:
                x = blk(x, context, idx)
            outs.append(x)
        outs = torch.stack(outs[::-1])  # the last decoder blocks reconstruct the shallow encoder blocks
        half = len(outs) // 2
        out = torch.stack([outs[:half].mean(0), outs[half:].mean(0)])
        return out if self.knn else out[:, :, self.n_prefix :]

    def target(self, teacher):
        """Teacher groups (2, B, P, C) with every channel brought to the same scale."""
        return teacher / self.channel_rms


def hard_mining_cosine_loss(target, pred, p, factor=0.1):
    """Dinomaly's loss: image-level cosine distance per group, with the gradient
    of the fraction p of best reconstructed patches scaled by `factor`."""
    loss = 0.0
    for t, s in zip(target.detach(), pred):
        with torch.no_grad():
            dist = 1 - F.cosine_similarity(t, s, dim=-1)
            thresh = dist.flatten().topk(max(1, int(dist.numel() * (1 - p)))).values[-1]
            scale = torch.where(dist < thresh, factor, 1.0).unsqueeze(-1)
        s = s * scale + (s * (1 - scale)).detach()  # value unchanged, gradient scaled
        loss = loss + (1 - F.cosine_similarity(t.flatten(1), s.flatten(1), dim=-1)).mean()
    return loss / len(pred)


class ClippedAdamW(torch.optim.Optimizer):
    """AMSGrad AdamW whose per-tensor step is shrunk when RMS(grad / denom) > 1
    (the update rule of the "StableAdamW" optimizer that Dinomaly trains with)."""

    def __init__(self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-10, weight_decay=1e-4):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st.update(t=0, m=torch.zeros_like(p), v=torch.zeros_like(p), vmax=torch.zeros_like(p))
                st["t"] += 1
                p.mul_(1 - g["lr"] * g["weight_decay"])
                st["m"].lerp_(p.grad, 1 - b1)
                st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                torch.maximum(st["vmax"], st["v"], out=st["vmax"])
                denom = (st["vmax"] / (1 - b2 ** st["t"])).sqrt_().add_(g["eps"])
                shrink = (p.grad / denom).square().mean().sqrt().clamp_min(1.0)
                p.sub_(st["m"] / denom / shrink * (g["lr"] / (1 - b1 ** st["t"])))

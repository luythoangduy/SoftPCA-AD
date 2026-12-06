"""Training-free ANN-to-SNN conversion of a Hugging Face DINOv2 backbone.

Every input of a matrix multiplication (LN1 -> Q/K/V, Q, K, V, softmax
attention, attention context -> out-proj, LN2 -> fc1, GELU -> fc2) is replaced
by a population of integrate-and-fire (IF) neurons simulated for T time steps.
Each neuron receives its (constant) analog input as current, emits signed
spikes with reset by subtraction, and the downstream layer sees the value the
spike count encodes:

- linear rate code:  x_hat = count * threshold / T
- mu-law code (mu > 0): log-spaced levels, i.e. an IF neuron whose threshold
  grows geometrically with every spike; small inputs keep a fine resolution
  and large ones are compressed instead of clipped.

The residual stream, LayerNorm, softmax and GELU stay analog, as in most
training-free transformer conversions.

Calibration:
- `calibrate_thresholds`: per-channel percentile of the ANN activations
  (robust normalization, Rueckauer et al. 2017).
- `layerwise_calibrate`: sequential, T-specific calibration. Each threshold
  minimizes the quantization error on the activations of the already
  converted SNN upstream of it (output-aware for the attention map), and every
  block gets an expectation compensation that cancels the mean drift of its
  output against the ANN.
"""

import torch
import torch.nn as nn

NODE_NAMES = ["ln1", "q", "k", "v", "attn", "ctx", "ln2", "gelu"]
# Per-batch sample sizes kept during layer-wise calibration.
COLLECT_ROWS = 2048
COLLECT_QUERIES = 64


class _StopForward(Exception):
    """Aborts a forward pass once the node being calibrated has its input."""


# ============================================================================ neuron


class IFNeuron(nn.Module):
    """Signed integrate-and-fire neuron population with reset by subtraction.

    Configuration (set through `configure_neurons` / `set_snn_mode`):
        T, t_scale   the node runs round(T * t_scale) time steps
        mu           0 = linear rate code, > 0 = mu-law (log) code
        max_spikes   spikes a neuron may emit per step (D > 1: integer IF)

    Modes:
        "ann"      identity (the original network)
        "calib"    identity, while collecting activation percentiles
        "collect"  store a sample of the input, then abort the forward pass
        "snn"      simulate the time steps and return the decoded value
    """

    def __init__(self, name: str, signed: bool = True, per_channel: bool = True):
        super().__init__()
        self.name = name
        self.type = name.split(".")[-1]
        self.signed = signed
        self.per_channel = per_channel
        self.mode = "ann"
        self.T = 16
        self.t_scale = 1.0
        self.mu = 0.0
        self.max_spikes = 1
        self.register_buffer("threshold", None)
        # exact=True runs the step-by-step membrane loop; otherwise its closed
        # form (identical for a constant input current) is used for speed.
        self.exact = True
        self.count_spikes = True  # spike statistics force a GPU sync per call
        self.spike_count = 0.0
        self.neuron_steps = 0.0
        # calibration state
        self.percentile = 99.9
        self._calib = []
        self.collected = None
        # analysis: when `record` is set, the last input/output (and a slice of
        # the spike train) are kept for visualization
        self.record = False
        self.raster_slice = None  # (token_idx, list_of_channels)
        self.last_in = None
        self.last_out = None
        self.last_raster = None

    @property
    def steps(self) -> int:
        return max(1, round(self.T * self.t_scale))

    def _channel_view(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(-1, x.shape[-1]) if self.per_channel else x.reshape(-1, 1)

    def _thr(self) -> torch.Tensor:
        return self.threshold if self.per_channel else self.threshold.reshape(())

    # ---------------------------------------------------------------- coding

    def spike_counts(self, x: torch.Tensor, thr: torch.Tensor, steps: int) -> torch.Tensor:
        """Net spike count per neuron after `steps` steps of constant input x
        (closed form of `_simulate`); computed in place on one new tensor."""
        hi = steps * self.max_spikes
        lo = -hi if self.signed else 0
        if self.mu > 0:
            u = x / thr
            y = u.abs().mul_(self.mu).log1p_().div_(torch.log1p(torch.tensor(self.mu))).mul_(u.sign())
            return y.mul_(steps).add_(0.5).floor_().clamp_(lo, hi)
        return (x * (steps / thr)).add_(0.5).floor_().clamp_(lo, hi)

    def decode(self, count: torch.Tensor, thr: torch.Tensor, steps: int) -> torch.Tensor:
        """Value represented by a spike count (in place)."""
        if self.mu > 0:
            y = count.div_(steps)
            mag = torch.pow(1.0 + self.mu, y.abs()).sub_(1.0).div_(self.mu)
            return mag.mul_(y.sign()).mul_(thr)
        return count.mul_(thr / steps)

    def quantize(self, x: torch.Tensor, thr: torch.Tensor, steps: int) -> torch.Tensor:
        """Closed form of `_simulate` for a constant input current."""
        return self.decode(self.spike_counts(x, thr, steps), thr, steps)

    def _simulate(self, x: torch.Tensor) -> torch.Tensor:
        thr = self._thr()
        steps, D = self.steps, self.max_spikes
        if not self.exact or self.mu > 0:  # the mu-law neuron is only simulated in closed form
            count = self.spike_counts(x, thr, steps)
            if self.count_spikes:
                self.spike_count += torch.linalg.vector_norm(count, 1).item()
                self.neuron_steps += x.numel() * steps
            return self.decode(count, thr, steps)
        # Membrane starts at 0 and fires at +/- thr/2: equivalent to the
        # half-threshold initialization that turns floor into round.
        u = torch.zeros_like(x)
        count = torch.zeros_like(x)
        raster = []
        for _ in range(steps):
            u = u + x
            s = torch.clamp(torch.floor(u / thr + 0.5), -D if self.signed else 0, D)
            u = u - s * thr
            count = count + s
            if self.record and self.raster_slice is not None:
                tok, chans = self.raster_slice
                raster.append(s[0, tok, chans].detach().cpu())
        self.spike_count += count.abs().sum().item()
        self.neuron_steps += x.numel() * steps
        if raster:
            self.last_raster = torch.stack(raster)  # (steps, n_channels)
        return count * thr / steps

    # ---------------------------------------------------------------- calibration

    @torch.no_grad()
    def _collect_percentile(self, x: torch.Tensor):
        flat = self._channel_view(x.float()).abs()
        if flat.shape[0] > 200_000:
            flat = flat[torch.randint(0, flat.shape[0], (200_000,), device=flat.device)]
        self._calib.append(torch.quantile(flat, self.percentile / 100.0, dim=0))

    @torch.no_grad()
    def finalize_calibration(self):
        self.threshold = torch.stack(self._calib).mean(0).clamp_min(1e-4)
        self._calib = []

    # ---------------------------------------------------------------- forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "collect":
            rows = self._channel_view(x.detach().float())
            if rows.shape[0] > COLLECT_ROWS:  # bound calibration memory
                rows = rows[torch.randperm(rows.shape[0], device=rows.device)[:COLLECT_ROWS]]
            self.collected.append(rows)
            raise _StopForward
        if self.mode == "calib":
            self._collect_percentile(x)
            out = x
        elif self.mode == "snn":
            out = self._simulate(x)
        else:
            out = x
        if self.record:
            self.last_in = x.detach().float()
            self.last_out = out.detach().float()
        return out


# ============================================================================ spiking DINOv2 blocks


class SpikingSelfAttention(nn.Module):
    """DINOv2 self-attention with spiking Q, K, V, attention map and context.

    Handles both Hugging Face layouts: the older Dinov2SelfAttention
    (query/key/value; the output projection is applied by the parent's
    `output.dense`) and the newer attention module (q_proj/k_proj/v_proj/o_proj,
    transformers >= 5.2x), whose output projection is applied here.
    """

    def __init__(self, orig: nn.Module, layer_idx: int):
        super().__init__()
        if hasattr(orig, "q_proj"):
            self.query, self.key, self.value = orig.q_proj, orig.k_proj, orig.v_proj
            self.out_proj = orig.o_proj
            self.head_dim = orig.head_dim
        else:
            self.query, self.key, self.value = orig.query, orig.key, orig.value
            self.out_proj = None
            self.head_dim = orig.attention_head_size
        self.num_heads = orig.num_attention_heads
        self.scaling = orig.scaling
        p = f"layer{layer_idx}"
        self.sn_q = IFNeuron(f"{p}.q")
        self.sn_k = IFNeuron(f"{p}.k")
        self.sn_v = IFNeuron(f"{p}.v")
        # Softmax output is non-negative; a single threshold for the map.
        self.sn_attn = IFNeuron(f"{p}.attn", signed=False, per_channel=False)
        self.sn_ctx = IFNeuron(f"{p}.ctx")

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        return x.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, **kwargs):
        q = self._heads(self.sn_q(self.query(hidden_states)))
        k = self._heads(self.sn_k(self.key(hidden_states)))
        v = self._heads(self.sn_v(self.value(hidden_states)))
        probs = torch.softmax(q @ k.transpose(-1, -2) * self.scaling, dim=-1)
        if self.sn_attn.mode == "collect":
            # Output-aware calibration needs the values the map multiplies;
            # a random subset of query rows bounds the memory.
            rows = torch.randperm(probs.shape[2], device=probs.device)[:COLLECT_QUERIES]
            self.sn_attn.collected.append((probs[:, :, rows].detach(), v.detach()))
            raise _StopForward
        probs = self.sn_attn(probs)
        ctx = self.sn_ctx((probs @ v).transpose(1, 2).reshape(hidden_states.shape))
        return (ctx if self.out_proj is None else self.out_proj(ctx)), probs


class SpikingMLP(nn.Module):
    """Dinov2MLP with a spiking GELU output feeding fc2.

    `bias_comp` holds the block's expectation compensation (in fc2 output
    space); it is only applied while the model runs as an SNN.
    """

    def __init__(self, orig: nn.Module, layer_idx: int):
        super().__init__()
        self.fc1, self.fc2 = orig.fc1, orig.fc2
        # `activation` in older transformers releases, `activation_fn` in newer ones
        self.activation = orig.activation_fn if hasattr(orig, "activation_fn") else orig.activation
        self.sn_gelu = IFNeuron(f"layer{layer_idx}.gelu")
        self.register_buffer("bias_comp", None)
        self.apply_comp = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc2(self.sn_gelu(self.activation(self.fc1(x))))
        if self.apply_comp and self.bias_comp is not None:
            out = out + self.bias_comp
        return out


def convert_dinov2_to_snn(model: nn.Module) -> nn.Module:
    """Inserts IF neurons into a Hugging Face Dinov2Model in place."""
    for i, layer in enumerate(model.encoder.layer):
        if not hasattr(layer.mlp, "fc1"):
            raise NotImplementedError("SwiGLU DINOv2 variants are not supported.")
        layer.norm1 = nn.Sequential(layer.norm1, IFNeuron(f"layer{i}.ln1"))
        layer.norm2 = nn.Sequential(layer.norm2, IFNeuron(f"layer{i}.ln2"))
        if hasattr(layer.attention, "q_proj"):  # transformers >= 5.2x layout
            layer.attention = SpikingSelfAttention(layer.attention, i)
        else:
            layer.attention.attention = SpikingSelfAttention(layer.attention.attention, i)
        layer.mlp = SpikingMLP(layer.mlp, i)
    return model


# ============================================================================ model-level helpers


def spiking_nodes(model: nn.Module) -> dict:
    """All IF populations, in forward (execution) order."""
    return {m.name: m for m in model.modules() if isinstance(m, IFNeuron)}


def set_snn_mode(model: nn.Module, mode: str, T: int = None, record: bool = None):
    for node in spiking_nodes(model).values():
        node.mode = mode
        if T is not None:
            node.T = T
        if record is not None:
            node.record = record
    for m in model.modules():
        if isinstance(m, SpikingMLP):
            m.apply_comp = mode == "snn"


def configure_neurons(model: nn.Module, max_spikes: int = 1, t_scale: dict = None, mu: float = 0.0):
    """Sets the integer-spike budget D, per-node-type timestep multipliers
    (e.g. {"attn": 4}) and the mu-law factor (0 = linear rate code)."""
    for node in spiking_nodes(model).values():
        node.max_spikes = max_spikes
        node.mu = mu
        node.t_scale = (t_scale or {}).get(node.type, 1.0)


def set_exact_simulation(model: nn.Module, exact: bool):
    for node in spiking_nodes(model).values():
        node.exact = exact


def reset_spike_stats(model: nn.Module):
    for node in spiking_nodes(model).values():
        node.spike_count, node.neuron_steps = 0.0, 0.0


def get_snn_state(model: nn.Module) -> dict:
    """Thresholds and compensation biases (everything calibration produces)."""
    state = {f"thr.{n}": m.threshold.clone() for n, m in spiking_nodes(model).items()}
    for i, layer in enumerate(model.encoder.layer):
        comp = layer.mlp.bias_comp
        state[f"comp.{i}"] = None if comp is None else comp.clone()
    return state


def load_snn_state(model: nn.Module, state: dict):
    for n, m in spiking_nodes(model).items():
        m.threshold = state[f"thr.{n}"].clone()
    for i, layer in enumerate(model.encoder.layer):
        comp = state[f"comp.{i}"]
        layer.mlp.bias_comp = None if comp is None else comp.clone()


# ============================================================================ calibration


@torch.no_grad()
def calibrate_thresholds(model: nn.Module, pixel_batches, percentile: float = 99.9, attn_percentile=None):
    """Runs the ANN on calibration batches and fixes every neuron's threshold
    at a percentile of its (per-channel) absolute activation."""
    nodes = spiking_nodes(model)
    for node in nodes.values():
        node.percentile = percentile
        if node.type == "attn" and attn_percentile is not None:
            node.percentile = attn_percentile
    set_snn_mode(model, "calib", record=False)
    for pixel_values in pixel_batches:
        model(pixel_values=pixel_values)
    for node in nodes.values():
        node.finalize_calibration()
    for layer in model.encoder.layer:
        layer.mlp.bias_comp = None
    set_snn_mode(model, "ann")


@torch.no_grad()
def _attn_output_threshold(node: IFNeuron, pairs: list, n_grid: int):
    """Picks the attention-map threshold minimizing ||(q(A) - A) V||^2.

    Plain MSE on A is dominated by a few large (attention-sink) weights and
    zeroes out the many small ones whose total probability mass matters; the
    output error weighs every entry by the value vector it gates.
    """
    steps = node.steps
    amax = max(a.amax().item() for a, _ in pairs)
    best_err, best_thr = float("inf"), amax / node.max_spikes
    for alpha in torch.logspace(-2.5, 0, n_grid).tolist():
        thr = torch.tensor(alpha * amax / node.max_spikes, device=pairs[0][0].device)
        err = sum(((node.quantize(a, thr, steps) - a) @ v).pow(2).sum().item() for a, v in pairs)
        if err < best_err:
            best_err, best_thr = err, thr.item()
    return torch.tensor([best_thr], device=pairs[0][0].device)


@torch.no_grad()
def _mse_threshold(node: IFNeuron, X: torch.Tensor, n_grid: int, max_rows: int):
    """Grid-searches the per-channel clipping level that minimizes the
    quantization MSE."""
    if X.shape[0] > max_rows:
        X = X[torch.randint(0, X.shape[0], (max_rows,), device=X.device)]
    steps, D = node.steps, node.max_spikes
    xmax = X.abs().amax(0).clamp_min(1e-6)
    best_err = torch.full_like(xmax, float("inf"))
    best_thr = xmax / D
    for alpha in torch.logspace(-1.7, 0, n_grid).tolist():  # clip level 2%..100% of max
        thr = alpha * xmax / D
        err = (node.quantize(X, thr, steps) - X).pow(2).sum(0)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_thr = torch.where(better, thr, best_thr)
    return best_thr.clamp_min(1e-6)


@torch.no_grad()
def layerwise_calibrate(
    model: nn.Module,
    pixel_batches: list,
    T: int,
    bias_correction: bool = True,
    n_grid: int = 40,
    max_rows: int = 16384,
    analog_types=(),
):
    """Sequential T-specific calibration (thresholds + expectation compensation).

    Blocks are processed one at a time on cached residual-stream inputs, and
    nodes in execution order; each one sees the activations produced by the
    already-converted SNN upstream of it, so the thresholds absorb the
    distribution shift accumulated in earlier blocks. After each block, the
    per-channel mean drift of its output w.r.t. the ANN is folded into a
    compensation bias. Node types in `analog_types` stay analog.
    """
    nodes = spiking_nodes(model)
    set_snn_mode(model, "ann", T=T, record=False)
    for layer in model.encoder.layer:
        layer.mlp.bias_comp = None
        layer.mlp.apply_comp = True
    exact = {n: m.exact for n, m in nodes.items()}
    set_exact_simulation(model, False)  # identical result, much faster

    # Residual-stream inputs of the current block, as produced by the SNN.
    hs = [model.embeddings(px) for px in pixel_batches]
    hs_ann = hs

    for i, layer in enumerate(model.encoder.layer):
        for node in [nodes[f"layer{i}.{t}"] for t in NODE_NAMES]:
            if node.type in analog_types:
                continue
            node.mode, node.collected = "collect", []
            for h in hs:
                try:
                    layer(h)
                except _StopForward:
                    pass
            if node.type == "attn":
                node.threshold = _attn_output_threshold(node, node.collected, n_grid)
            else:
                thr = _mse_threshold(node, torch.cat(node.collected), n_grid, max_rows)
                node.threshold = thr if node.per_channel else thr.reshape(1)
            node.collected = None
            node.mode = "snn"

        hs = [layer(h) for h in hs]
        if bias_correction:
            for t in NODE_NAMES:
                nodes[f"layer{i}.{t}"].mode = "ann"
            hs_ann = [layer(h) for h in hs_ann]
            for t in NODE_NAMES:
                nodes[f"layer{i}.{t}"].mode = "ann" if t in analog_types else "snn"
            drift = (torch.cat(hs_ann) - torch.cat(hs)).mean((0, 1))
            layer.mlp.bias_comp = drift / layer.layer_scale2.lambda1
            hs = [h + drift for h in hs]

    for n, m in nodes.items():
        m.exact = exact[n]
    set_snn_mode(model, "ann")

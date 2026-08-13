import contextlib
import io
import logging
import os
import torch
import torchvision.transforms as T
from transformers import AutoImageProcessor, AutoModel
import cv2
import numpy as np
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet stats used by the official DINOv3 README's `make_transform` for the
# LVD-1689M-pretrained backbones (facebookresearch/dinov3, torch.hub path).
_DINOV3_HUB_MEAN = (0.485, 0.456, 0.406)
_DINOV3_HUB_STD = (0.229, 0.224, 0.225)


def _get_hf_token():
    """Resolves an HF_TOKEN from the environment, falling back to a Kaggle Secret.

    Never logs or returns the token in any exception message.
    """
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        token = None
    if token:
        os.environ["HF_TOKEN"] = token
    return token


def _get_dinov3_weights():
    """Resolves a Meta DINOv3 gated-download credential (a presigned URL or local
    checkpoint path, obtained from https://ai.meta.com after requesting access)
    from the environment or a Kaggle Secret named DINOV3_WEIGHTS_URL.

    This is a separate access system from Hugging Face gating. Never logs or
    returns the credential in any exception message.
    """
    weights = os.environ.get("DINOV3_WEIGHTS_URL")
    if weights:
        return weights
    try:
        from kaggle_secrets import UserSecretsClient

        weights = UserSecretsClient().get_secret("DINOV3_WEIGHTS_URL")
    except Exception:
        weights = None
    if weights:
        os.environ["DINOV3_WEIGHTS_URL"] = weights
    return weights


def _dinov3_hub_entrypoint(model_ckpt: str) -> str:
    """Maps an HF-style DINOv3 checkpoint id to its facebookresearch/dinov3
    torch.hub entrypoint name, e.g.
    'facebook/dinov3-vitb16-pretrain-lvd1689m' -> 'dinov3_vitb16'.
    """
    parts = model_ckpt.split("/")[-1].split("-")
    if len(parts) >= 2 and parts[0] == "dinov3":
        return f"{parts[0]}_{parts[1]}"
    return "_".join(parts)


class FeatureExtractor:
    """Encapsulates the feature extraction model and logic."""

    def __init__(self, model_ckpt: str):
        logging.info(f"Loading feature extraction model: {model_ckpt}...")
        is_dinov3 = "dinov3" in model_ckpt.lower()
        hf_token = _get_hf_token()
        dinov3_weights = _get_dinov3_weights() if is_dinov3 else None

        if is_dinov3 and not hf_token and dinov3_weights:
            # No HF access, but a Meta gated-download credential is available:
            # fall back to loading the raw checkpoint via facebookresearch/dinov3's
            # torch.hub entrypoint instead of the Hugging Face Hub.
            self.backend = "dinov3_hub"
            hub_entrypoint = _dinov3_hub_entrypoint(model_ckpt)
            logging.info(
                f"No HF_TOKEN found; loading '{hub_entrypoint}' via torch.hub using "
                "the Meta DINOv3 gated-download credential instead."
            )
            self.processor = None
            # torch.hub prints the weights URL verbatim (it embeds the download
            # credential as a query string) via sys.stdout.write(...); suppress
            # stdout/stderr for this call, and never chain the raw exception
            # (its message/traceback may also contain the URL).
            _null_out, _null_err = io.StringIO(), io.StringIO()
            try:
                with contextlib.redirect_stdout(_null_out), contextlib.redirect_stderr(
                    _null_err
                ):
                    self.model = (
                        torch.hub.load(
                            "facebookresearch/dinov3",
                            hub_entrypoint,
                            source="github",
                            weights=dinov3_weights,
                        )
                        .eval()
                        .to(DEVICE)
                    )
            except Exception:
                raise RuntimeError(
                    f"Failed to load DINOv3 via torch.hub (entrypoint "
                    f"'{hub_entrypoint}'). Check that the DINOV3_WEIGHTS_URL "
                    "Kaggle Secret holds a valid, unexpired presigned URL (or "
                    "local checkpoint path)."
                ) from None
        else:
            if is_dinov3 and not hf_token:
                raise RuntimeError(
                    "DINOv3 requires gated-model access. Provide one of:\n"
                    "  - a Hugging Face token: add a Kaggle Secret named HF_TOKEN "
                    "(after requesting access on the model's Hugging Face page), or\n"
                    "  - a Meta DINOv3 download credential: add a Kaggle Secret "
                    "named DINOV3_WEIGHTS_URL with the presigned URL (or local "
                    "checkpoint path) obtained from https://ai.meta.com."
                )
            self.backend = "hf"
            self.processor = AutoImageProcessor.from_pretrained(
                model_ckpt, token=hf_token
            )
            self.model = (
                AutoModel.from_pretrained(model_ckpt, token=hf_token).eval().to(DEVICE)
            )
            try:
                self.model.set_attn_implementation("eager")
                logging.info("Set model attention implementation to 'eager'.")
            except AttributeError:
                logging.warning(
                    "Could not set attention implementation. Saliency masking might fail."
                )
        logging.info("Model loaded successfully.")

    def _hub_preprocess(self, pil_imgs: list, res: int, docrop: bool) -> torch.Tensor:
        """Resizes/normalizes images for the raw torch.hub DINOv3 backbone, matching
        the official DINOv3 README's `make_transform` (ImageNet mean/std)."""
        if docrop:
            resize_res = int(res / 0.875)
            tf = T.Compose(
                [
                    T.Resize((resize_res, resize_res)),
                    T.CenterCrop((res, res)),
                    T.ToTensor(),
                    T.Normalize(_DINOV3_HUB_MEAN, _DINOV3_HUB_STD),
                ]
            )
        else:
            tf = T.Compose(
                [
                    T.Resize((res, res)),
                    T.ToTensor(),
                    T.Normalize(_DINOV3_HUB_MEAN, _DINOV3_HUB_STD),
                ]
            )
        return torch.stack([tf(img.convert("RGB")) for img in pil_imgs]).to(DEVICE)

    def _apply_clahe(self, pil_imgs: list) -> list:
        """Applies CLAHE to a list of PIL images."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed_imgs = []
        for img in pil_imgs:
            img_np = np.array(img)
            img_lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            l_, a, b = cv2.split(img_lab)
            l_clahe = clahe.apply(l_)
            img_lab_clahe = cv2.merge((l_clahe, a, b))
            img_rgb_clahe = cv2.cvtColor(img_lab_clahe, cv2.COLOR_LAB2RGB)
            processed_imgs.append(Image.fromarray(img_rgb_clahe))
        return processed_imgs

    def _spatial_from_seq(
        self,
        seq_tokens: torch.Tensor,
        drop_front: int,
        n_expected: int,
        h_p: int,
        w_p: int,
    ) -> torch.Tensor:
        """Converts a sequence of tokens to a spatial (grid) format."""
        B, N, C = seq_tokens.shape
        tokens = seq_tokens[:, drop_front : drop_front + n_expected, :]
        return tokens.reshape(B, h_p, w_p, C)

    def _get_saliency_mask(
        self,
        attentions: tuple,
        dino_saliency_layer: int,
        num_reg: int,
        drop_front: int,
        n_expected: int,
        batch_size: int,
        h_p: int,
        w_p: int,
    ) -> np.ndarray:
        """Extracts the DINO saliency mask from attention weights."""
        if dino_saliency_layer < 0:
            dino_saliency_layer = len(attentions) + dino_saliency_layer

        if dino_saliency_layer >= len(attentions):
            logging.warning(
                f"DINO saliency layer {dino_saliency_layer} is out of bounds (0-{len(attentions)-1}). Defaulting to 0."
            )
            dino_saliency_layer = 0

        attn_map = attentions[dino_saliency_layer]
        if num_reg > 0:
            reg_attn_to_patches = attn_map[
                :, :, 1:drop_front, drop_front : drop_front + n_expected
            ]
            saliency_mask = reg_attn_to_patches.mean(dim=(1, 2))
        else:
            logging.info("No register tokens found. Using CLS token for saliency mask.")
            cls_attn_to_patches = attn_map[
                :, :, 0, drop_front : drop_front + n_expected
            ]
            saliency_mask = cls_attn_to_patches.mean(dim=1)

        return saliency_mask.reshape(batch_size, h_p, w_p).cpu().numpy()

    def _aggregate_layers(
        self,
        hidden_states: tuple,
        layers: list,
        grouped_layers: list,
        agg_method: str,
        drop_front: int,
        n_expected: int,
        h_p: int,
        w_p: int,
    ) -> np.ndarray:
        """Aggregates features from specified layers."""

        _spatial_converter = lambda x: self._spatial_from_seq(
            x, drop_front, n_expected, h_p, w_p
        )

        if agg_method == "group":
            if not grouped_layers:
                raise ValueError(
                    "Grouped layers must be provided for 'group' aggregation."
                )

            all_layer_indices = sorted(
                list(set(idx for group in grouped_layers for idx in group))
            )
            layer_tensors = {
                li: _spatial_converter(hidden_states[li]) for li in all_layer_indices
            }
            fused_groups = [
                torch.stack([layer_tensors[li] for li in group], dim=0).mean(dim=0)
                for group in grouped_layers
            ]
            fused = torch.cat(fused_groups, dim=-1)

        else:
            feats = [_spatial_converter(hidden_states[li]) for li in layers]
            if agg_method == "concat":
                fused = torch.cat(feats, dim=-1)
            elif agg_method == "mean":
                fused = torch.stack(feats, dim=0).mean(dim=0)
            else:
                raise ValueError(f"Unknown aggregation method: '{agg_method}'")

        return fused.cpu().numpy()

    @torch.no_grad()
    def extract_tokens(
        self,
        pil_imgs: list,
        res: int,
        layers: list,
        agg_method: str,
        grouped_layers: list = [],
        docrop: bool = False,
        use_clahe: bool = False,
        dino_saliency_layer: int = 0,
        bg_mask_method: str = None,
    ):
        """
        Extracts, aggregates features, and computes saliency from a batch of images.

        Returns:
            - fused_tokens (np.ndarray): The aggregated patch features.
            - grid_size (tuple): The (height, width) of the patch grid.
            - saliency_mask (np.ndarray): The DINO saliency mask.
        """

        # 1. Preprocessing
        if use_clahe:
            pil_imgs = self._apply_clahe(pil_imgs)

        need_attentions = bg_mask_method == "dino_saliency"

        if self.backend == "dinov3_hub":
            if need_attentions:
                raise ValueError(
                    "bg_mask_method='dino_saliency' is not supported with the Meta "
                    "torch.hub DINOv3 backend (no attention outputs available). "
                    "Use the Hugging Face backend (set HF_TOKEN) or omit "
                    "--bg_mask_method."
                )

            # 2. Model Inference (raw torch.hub backbone)
            pixel_values = self._hub_preprocess(pil_imgs, res, docrop)
            ps = self.model.patch_size
            h_p, w_p = res // ps, res // ps
            n_expected = h_p * w_p
            batch_size = pixel_values.shape[0]
            drop_front = 0  # get_intermediate_layers already strips CLS/storage tokens

            # Fetch every block's (already CLS/storage-token-free) patch tokens so
            # negative --layers indices select the same blocks as the HF backend.
            hidden_states = self.model.get_intermediate_layers(
                pixel_values, n=list(range(len(self.model.blocks)))
            )

            # 4. Saliency Mask Extraction (unsupported for this backend)
            saliency_mask = np.zeros((batch_size, h_p, w_p), dtype=np.float32)
        else:
            if docrop:
                resize_res = int(res / 0.875)
                size = {"height": resize_res, "width": resize_res}
                crop_size = {"height": res, "width": res}
            else:
                size = {"height": res, "width": res}
                crop_size = {"height": res, "width": res}

            inputs = self.processor(
                images=pil_imgs,
                return_tensors="pt",
                do_resize=True,
                size=size,
                do_center_crop=docrop,
                crop_size=crop_size,
            ).to(DEVICE)

            # 2. Model Inference
            outputs = self.model(
                **inputs, output_hidden_states=True, output_attentions=need_attentions
            )
            hidden_states = outputs.hidden_states
            attentions = outputs.attentions if need_attentions else None

            if need_attentions and attentions is None:
                raise ValueError(
                    "Attention weights are None. Model may be using Flash Attention. "
                    "Check transformers version or model compatibility."
                )

            # 3. Setup Parameters
            cfg = self.model.config
            ps = cfg.patch_size
            num_reg = getattr(cfg, "num_register_tokens", 0)
            drop_front = 1 + num_reg  # CLS token + register tokens
            h_p, w_p = res // ps, res // ps
            n_expected = h_p * w_p
            batch_size = inputs.pixel_values.shape[0]

            # 4. Saliency Mask Extraction
            if need_attentions:
                saliency_mask = self._get_saliency_mask(
                    attentions,
                    dino_saliency_layer,
                    num_reg,
                    drop_front,
                    n_expected,
                    batch_size,
                    h_p,
                    w_p,
                )
            else:
                saliency_mask = np.zeros((batch_size, h_p, w_p), dtype=np.float32)

        # 5. Feature Aggregation
        fused_tokens = self._aggregate_layers(
            hidden_states,
            layers,
            grouped_layers,
            agg_method,
            drop_front,
            n_expected,
            h_p,
            w_p,
        )

        return fused_tokens, (h_p, w_p), saliency_mask

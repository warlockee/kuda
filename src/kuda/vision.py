"""Reusable FP16 ViT classifier for a fixed image batch shape."""

import torch

from ._replay import Replay
from .sdpa import sdpa_kernel


class ViTSession:
    """Single-stream, eval-only adapter for Transformers ViT."""

    def __init__(self, model, *, graph=True, native=True):
        if (
            model.training
            or model.config.model_type != "vit"
            or model.dtype != torch.float16
            or model.device.type != "cuda"
            or model.config._attn_implementation != "sdpa"
        ):
            raise ValueError("Use a CUDA FP16 ViTForImageClassification in eval and SDPA mode")
        self.model = model
        self.graph = Replay(graph)
        self.native = native

    def _forward(self, pixels):
        if not self.native:
            return self.model(pixels).logits
        with sdpa_kernel(strict=True) as mode:
            result = self.model(pixels).logits
        self.calls = mode.counts["kuda_flash"]
        if self.calls != self.model.config.num_hidden_layers:
            raise RuntimeError("ViT bypassed KUDA attention")
        return result

    @torch.inference_mode()
    def __call__(self, pixels):
        if pixels.device != self.model.device or pixels.dtype != self.model.dtype:
            raise ValueError("Provide FP16 pixel_values on the model device")
        y = self.graph(self._forward, pixels)
        return y.clone() if self.graph.enabled else y

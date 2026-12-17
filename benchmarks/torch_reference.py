"""Ablation: materialize FP16 weights before each PyTorch projection.

This is an intentionally unfused baseline on the same checkpoint. It uses
only KUDA's GGUF format conversion and unpack operations. It does not claim
that stock PyTorch provides a quantized GGUF loader.
"""

import torch
from torch.nn import functional as F

from kuda.model import Session
from kuda.quant import PackedWeight


def project(x, w, bias=None):
    if isinstance(w, PackedWeight):
        w = w.dequantize()
    return F.linear(x, w, bias.half() if bias is not None else None)


def norm(x, weight, eps):
    return F.rms_norm(x.float(), (x.size(-1),), weight, eps).half()


def rotate(x, cs):
    a, b = x.float().chunk(2, -1)
    c, s = cs.chunk(2, -1)
    return torch.cat((a * c - b * s, a * s + b * c), -1).half()


class TorchReference(Session):
    def __init__(self, model, capacity, graph):
        super().__init__(model, capacity, 1, graph=graph, fused=False, prefill_graph=graph)
        # SDPA computes scores on the physical cache before masking. An
        # uninitialized tail can contain NaNs, and zero times NaN is NaN.
        self.cache.zero_()
        self.indices = torch.arange(capacity, device=model.device)

    def _embed(self, ids):
        w = self.model.embedding
        if not isinstance(w, PackedWeight):
            return F.embedding(ids, w)
        rows = ids.reshape(-1).long()
        group = PackedWeight(
            w.codes.index_select(0, rows), w.scales.index_select(0, rows), w.format, w.k
        )
        return group.dequantize().view(*ids.shape, w.k)

    def _prompt(self, ids):
        return self._layers(self._embed(ids), True)

    def _decode(self):
        return self._layers(self._embed(self.token[:, None]), False)

    def _layers(self, x, prompt):
        cfg = self.model.cfg
        m = x.size(1)
        pos = self.position.long()
        cs = self.cs[:m] if prompt else self.cs.index_select(0, pos)
        mask = None if prompt else (self.indices <= pos).view(1, 1, 1, -1)
        kv = cfg.kv_heads * cfg.dim
        for layer, (cache_k, cache_v) in zip(self.model.blocks, self.cache):
            z = norm(x, layer.norm, cfg.eps)
            if len(layer.qkv) == 1:
                proj = project(z, layer.qkv[0], layer.bias)
                q, k, v = proj.split([cfg.attn_width, kv, kv], dim=-1)
            else:
                biases = (
                    (None,) * 3
                    if layer.bias is None
                    else layer.bias.split([cfg.attn_width, kv, kv])
                )
                q, k, v = [project(z, w, b) for w, b in zip(layer.qkv, biases)]
            q, k = [t.view(1, m, -1, cfg.dim).transpose(1, 2) for t in (q, k)]
            if layer.qk_norm:
                q, k = [norm(t, w, cfg.eps) for t, w in zip((q, k), layer.qk_norm)]
            q, k = rotate(q, cs), rotate(k, cs)
            v = v.view(1, m, -1, cfg.dim).transpose(1, 2)
            if prompt:
                cache_k[:, :, :m].copy_(k)
                cache_v[:, :, :m].copy_(v)
            else:
                cache_k.index_copy_(2, pos, k)
                cache_v.index_copy_(2, pos, v)
                k, v = cache_k, cache_v
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=prompt, enable_gqa=cfg.heads != cfg.kv_heads
            )
            x = x + project(attn.transpose(1, 2).reshape(1, m, -1), layer.output)
            z = norm(x, layer.post_norm, cfg.eps)
            if isinstance(layer.gate_up, tuple):
                a, b = (project(z, w) for w in layer.gate_up)
            else:
                a, b = project(z, layer.gate_up).chunk(2, -1)
            x = x + project(F.silu(a) * b, layer.down)
        return project(norm(x[:, -1], self.model.final_norm, cfg.eps), self.model.head)

"""Bound prompt attention workspace for a single decoder stage."""

import torch

from .attention import _fa3_prefill
from .fusion import rope_cache


class PromptChunks:
    def __init__(self, session, n):
        self.session = session
        cfg = session.model.cfg
        self.b, self.g, self.d = session.batch, cfg.kv_heads, cfg.dim
        self.fa3 = session._attention is _fa3_prefill
        self.prefix = torch.empty(
            (2, self.b, n, self.g, self.d), dtype=torch.float16, device=session.device
        )
        self.scratch = self.prefix.new_empty(
            2 * self.b * self.g * session.prefill_chunk_size * self.d
        )

    def __call__(self, packed, layer, cache, start, end):
        session = self.session
        count = end - start
        # Narrow a flat buffer before reshaping. A partial last chunk must
        # still give RoPE contiguous [B, G, count, D] key and value buffers.
        width = 2 * self.b * self.g * self.d
        chunk = self.scratch[: count * width].view(2, self.b, self.g, count, self.d)
        q = rope_cache(
            packed,
            session.cs[start:end],
            *chunk,
            qk_norm=layer.qk_norm,
            eps=session.model.cfg.eps,
        )
        if cache.dtype == torch.float8_e4m3fn:
            from ._fa3_decode import _pack

            cache[..., start:end, :].copy_(_pack(chunk))
        else:
            cache[..., start:end, :].copy_(chunk)

        if not self.fa3:
            # The original attention kernel needs consecutive head-major KV.
            kv = self.prefix.view(-1)[: end * width].view(2, self.b, self.g, end, self.d)
            kv.copy_(cache[..., :end, :])
            return session._attention(q, *kv, causal=True, offset=start)

        # Keep a sequence-major prefix. Calling .contiguous() on every
        # growing KV slice would reserve a new pair of ever larger buffers.
        # One request at a time keeps every prefix contiguous even for B>1.
        self.prefix[:, :, start:end].copy_(chunk.transpose(2, 3))
        k, v = self.prefix[:, :, :end].transpose(2, 3).unbind()
        outputs = [
            session._attention(q[b : b + 1], k[b : b + 1], v[b : b + 1], causal=True, offset=start)
            for b in range(self.b)
        ]
        return outputs[0] if self.b == 1 else torch.cat(outputs)

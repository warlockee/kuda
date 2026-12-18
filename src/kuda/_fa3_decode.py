"""Optional FA3 decoding for Decoder sessions with uniform, graph-resident positions."""

import torch

from . import _fa3


def _pack(x):
    # Saturate out-of-range finite values before the E4M3FN cast would turn
    # them into NaNs. Inputs to this opt-in path use unit descales.
    return x.clamp(-448, 448).to(_fa3.FP8)


class DecodeStep:
    """One prompt, append or verification step shared by all layers on a device."""

    def __init__(self, session, count, prompt):
        cfg = session.model.cfg
        b, g, n, d = session.cache.shape[2:]
        port = session.position
        self.count, self.prompt = count, prompt
        self.cs, self.position = session.cs, port
        self.scratch = None
        self.lengths = None if prompt else port + count
        if session.cache.dtype == _fa3.FP8:
            # Rotate at the real positions but write just this step's K/V into
            # a reusable FP16 buffer. No layer holds a second full-size cache.
            self.scratch = torch.empty((2, b, g, count, d), device=port.device, dtype=torch.float16)
            if prompt:
                self.cs = self.cs[:count]
            else:
                # Equal-length sessions advance all sequences together. Never
                # read a position on the CPU, including when capturing a graph.
                self.slots = port[:1].long()
                if count > 1:
                    self.slots = self.slots + torch.arange(count, device=port.device)
                self.cs = self.cs.index_select(0, self.slots)
                self.position = torch.zeros_like(port)
        if not prompt:
            self.options = _fa3.options(
                True, (-1, -1), 0, 0.0, session.fa3_kv_splits, None, False, 0
            )
            self.plan = self.options.cache_plan(port.device, b, count, n, cfg.heads, g, d, d)

    def write(self, cache):
        if self.scratch is None:
            return
        packed = _pack(self.scratch)
        if self.prompt:
            cache[:, :, :, : self.count].copy_(packed)
        else:
            # Index the byte representation. This avoids requiring FP8 scatter
            # arithmetic in PyTorch or an architecture-specific FP8 instruction.
            cache.view(torch.uint8).index_copy_(3, self.slots, packed.view(torch.uint8))

    def read(self, q, cache):
        m = self.count
        if q.ndim == 4:
            q = q.transpose(1, 2).contiguous()
        b, h, d = q.size(0), q.size(-2), q.size(-1)
        query = q.view(b * m, h, d)
        if cache.dtype == _fa3.FP8:
            query = _pack(query)
        k, v = cache.transpose(2, 3).unbind()
        group = _fa3._cache_group(query, k, v, None, b, m, self.plan)
        if not group:
            raise ValueError("Invalid grouped FA3 decoder geometry or alignment")
        result = _fa3._rows(
            query,
            k,
            v,
            None,
            (None,) * 3,
            d**-0.5,
            self.options,
            self.plan,
            False,
            (None, None, self.lengths, None, m),
            group=group,
        )[0]
        x = result.to(torch.float16).view(b, m, h, d)
        return x.transpose(1, 2)

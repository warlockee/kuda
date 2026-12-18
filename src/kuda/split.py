"""Sequential layer sharding over two local GPUs, without requiring peer access."""

from copy import copy
from dataclasses import replace

import torch

from ._replay import Replay
from .model import Session


def _part(model, start, end, device):
    stage = copy(model)
    stage.blocks = model.blocks[start:end]
    stage.cfg = replace(model.cfg, layers=len(stage.blocks))
    stage.device = device
    return stage


class SplitSession(Session):
    """Use two device-local caches and two graph captures per operation.

    Embeddings and the output head live on the primary GPU. Only hidden
    states and small position vectors cross the device boundary. A host
    staging copy may occur on machines without CUDA peer access.
    """

    @torch.inference_mode()
    def __init__(
        self,
        model,
        capacity,
        batch,
        *,
        graph,
        fused,
        prefill_graph,
        fa3=False,
        fa3_kv=None,
        fa3_kv_splits=0,
        prefill_chunk_size=None,
    ):
        cut, other = model.split
        front = _part(model, 0, cut, model.device)
        back = _part(model, cut, model.cfg.layers, other)
        # The outer step and prefill are eager. Capturing a graph across
        # the two devices would also capture the potentially staged copy.
        opts = {
            "graph": False,
            "fused": fused,
            "fa3": fa3,
            "fa3_kv": fa3_kv,
            "fa3_kv_splits": fa3_kv_splits,
            "prefill_chunk_size": prefill_chunk_size,
        }
        super().__init__(front, capacity, batch, **opts)
        self.back = Session(back, capacity, batch, **opts)
        self.stages = {
            "prompt": (Replay(prefill_graph), Replay(prefill_graph)),
            "decode": (Replay(graph), Replay(graph)),
            "verify": (Replay(graph), Replay(graph)),
        }

    def _chunked_prompt(self, ids):
        x = self._chunked_blocks(self.model.embed(ids))
        y = self.back._chunked_blocks(x.to(self.back.device))
        return self._finish(y[:, -1].contiguous().to(self.device))

    def _layers(self, x, prompt, verify=False):
        first, second = self.stages["prompt" if prompt else "verify" if verify else "decode"]

        def stage_one(a):
            return self._blocks(a, prompt, verify)

        def stage_two(a):
            y = self.back._blocks(a, prompt, verify)
            return y[:, -1].contiguous() if prompt else y

        x = first(stage_one, x)
        if not prompt:
            self.back.position.copy_(self.position)
        x = second(stage_two, x.to(self.back.device))
        return self._finish(x.to(self.device))

"""Optional startup barriers for the vLLM 0.35.0 single-GPU worker.

The normal scheduler consumes an output before reusing its staging storage.
Some synthetic warmup sequences discard several asynchronous outputs in a row.
Bound the lifetime of each such step, without changing sample results, modifying
vLLM's modules, forcing launch blocking or synchronizing graph replays.
"""

import torch
import vllm
from vllm.v1.worker.gpu_worker import Worker

from . import _hip


class WarmupWorker(Worker):
    """Keep the barriers scoped to compile_or_warm_up_model, including failures."""

    _kuda_warming = False

    def compile_or_warm_up_model(self):
        if vllm.__version__.split("+", 1)[0] != "0.35.0":
            raise RuntimeError("The scoped HIP warmup worker was tested on vLLM 0.35.0 only")
        if self.parallel_config.world_size != 1:
            raise RuntimeError("The scoped HIP warmup worker requires a single GPU")
        _hip.device_info(torch.cuda.current_device())
        self._kuda_steps = 0
        self._kuda_warming = True
        try:
            result = super().compile_or_warm_up_model()
        finally:
            self._kuda_warming = False
        if not self._kuda_steps:
            raise RuntimeError("vLLM did not run any synchronous warmup steps")
        print(f"KUDA HIP warmup complete, synchronized steps={self._kuda_steps}", flush=True)
        return result

    def sample_tokens(self, grammar_output):
        if not self._kuda_warming or torch.cuda.is_current_stream_capturing():
            return super().sample_tokens(grammar_output)
        # Avoid releasing the temporary async output while a copy is pending.
        torch.accelerator.synchronize()
        output = super().sample_tokens(grammar_output)
        torch.accelerator.synchronize()
        self._kuda_steps += 1
        return output

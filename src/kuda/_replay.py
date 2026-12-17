"""Single-shape CUDA graph helper for deterministic inference subgraphs."""

import torch


class Replay:
    """Borrowed outputs until the next call. Use one Replay per callable.

    Capture is shape-specific. The callable must be safe to execute repeatedly
    on identical inputs, including the two uncaptured warmups. A session is
    private to one stream and one set of weights.
    """

    def __init__(self, enabled):
        self.enabled = enabled
        self.key = None
        self.graph = None
        self.captures = 0

    def __call__(self, fn, *args):
        if not self.enabled:
            return fn(*args)
        key = tuple((x.shape, x.device, x.dtype) for x in args)
        if self.key != key:
            with torch.cuda.device(args[0].device):
                self.key = self.graph = self.out = None
                self.inputs = tuple(x.contiguous().clone() for x in args)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        fn(*self.inputs)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self.out = fn(*self.inputs)
                self.graph = graph
                self.key = key
                self.captures += 1
        else:
            for dst, src in zip(self.inputs, args):
                dst.copy_(src)
        self.graph.replay()
        return self.out

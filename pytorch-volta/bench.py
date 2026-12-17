#!/usr/bin/env python3
"""Short, single-card CUDA graph timing. No profiler, telemetry or external calls."""
import argparse
import json
from pathlib import Path
import random
from statistics import median

import torch
import torch.nn.functional as F
import volta_ops as kv


@torch.inference_mode()
def benchmark(device):
    # Graphs contain a fixed number of ops to exclude dispatch and allocator overhead.
    count, launches, rounds = 2**21, 16, 17
    torch.manual_seed(1305)
    rng = random.Random(1907)
    stream = torch.cuda.Stream(device=device)
    results = {"torch":str(torch.__version__), "device":torch.cuda.get_device_name(device),
               "elements":count, "calls_per_replay":launches, "samples":rounds, "timing":{}}
    for dt in [torch.float16,torch.float32]:
        with torch.cuda.stream(stream):
            x,up = torch.randn((2,count),dtype=dt,device=device)
            ops = {"gelu":lambda: F.gelu(x), "silu":lambda: F.silu(x),
                   "threshold":lambda: F.threshold(x,0.0,0.0),
                   "swiglu_unfused":lambda: F.silu(x)*up,
                   "swiglu_kvcc":lambda: kv.swiglu(x,up)}
            jobs = list(ops)
            graphs, anchors, samples = {}, {}, {k:[] for k in jobs}
            for name,op in ops.items():
                for _ in range(5):
                    value = op()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    for _ in range(launches):
                        last = op()
                graph.replay()
                torch.testing.assert_close(last,value)
                graphs[name], anchors[name] = graph,last
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for _ in range(6):
                for name in jobs:
                    graphs[name].replay()
            stream.synchronize()
            for _ in range(rounds):
                rng.shuffle(jobs)
                for name in jobs:
                    start.record(stream)
                    graphs[name].replay()
                    end.record(stream)
                    end.synchronize()
                    samples[name].append(1000*start.elapsed_time(end)/launches)
            for name in sorted(samples):
                vals = sorted(samples[name])
                stats = {k: round(v,3) for k,v in
                         [("p25_us",vals[4]),("median_us",median(vals)),("p75_us",vals[12])]}
                key = str(dt).replace("torch.","")+"/"+name
                results["timing"][key]=stats
                print(key, stats, flush=True)
            del x,up,graphs,anchors
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("file",type=Path)
    opts=parser.parse_args()
    idx=next(i for i in range(torch.cuda.device_count()) if "TITAN V" in torch.cuda.get_device_name(i))
    with torch.cuda.device(idx):
        data=benchmark(idx)
    opts.file.write_text(json.dumps(data,indent=2)+"\n")


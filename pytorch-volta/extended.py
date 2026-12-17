#!/usr/bin/env python3
"""Exercise NVRTC, CUDA graphs and torch.compile(AOTAutograd), independently."""
import sys
import torch
import torch.nn.functional as F
import volta_ops as kv


def runtime_compile(dev):
    from torch.cuda.jiterator import _create_jit_fn
    fn = _create_jit_fn("template <typename T> T kvpoly(T x, T y) { return x*x + y; }")
    x,y = torch.randn(2,1025,device=dev)
    torch.testing.assert_close(fn(x,y),x*x+y)
    print("PASS",dev,"NVRTC via PyTorch Jiterator",flush=True)


def efficient_attention(dev):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    n=128
    source = [torch.randn(2,4,n,64,dtype=torch.float16) for _ in range(4)]
    q,k,v = [x.double().requires_grad_() for x in source[:3]]
    grad = source[3]
    score = (q @ k.transpose(-1,-2))/8
    score = score.masked_fill(torch.ones(n,n,dtype=torch.bool).triu(1),float("-inf"))
    ref = score.softmax(dim=-1) @ v
    grads = torch.autograd.grad(ref,(q,k,v),grad.double())
    gpu = [t.to(dev).requires_grad_() for t in source[:3]]
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        result = F.scaled_dot_product_attention(*gpu,is_causal=True)
        gg = torch.autograd.grad(result,gpu,grad.to(dev))
    deltas=[]
    for val,target in zip((result,*gg),(ref,*grads)):
        actual=val.detach().double().cpu()
        deltas.append(float((actual-target).abs().max()))
        torch.testing.assert_close(actual,target,rtol=0.01,atol=0.004)
    print("PASS",dev,"forced efficient FP16 causal attention + backward vs FP64",
          [round(v,6) for v in deltas],flush=True)


def cuda_graph(dev):
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        a,b = torch.randn(2,512,device=dev)
        for _ in range(3):
            z = kv.vec_add(kv.swiglu(F.gelu(a),b),b)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            z = kv.vec_add(kv.swiglu(F.gelu(a),b),b)
        for _ in range(4):
            a.normal_()
            b.normal_()
            graph.replay()
            torch.testing.assert_close(z,F.silu(F.gelu(a))*b + b)
    stream.synchronize()
    print("PASS",dev,"CUDA graph capture and replay 4 times",flush=True)


def aot(dev):
    def model(a,b):
        return kv.vec_add(kv.swiglu(F.gelu(a),b),a).sum()
    a,b = [torch.randn(47,80,device=dev,requires_grad=True) for _ in range(2)]
    compiled = torch.compile(model,fullgraph=True,backend="aot_eager")
    got = compiled(a,b)
    ref = (F.silu(F.gelu(a))*b+a).sum()
    torch.testing.assert_close(got,ref)
    for x,y in zip(torch.autograd.grad(got,(a,b)),torch.autograd.grad(ref,(a,b))):
        torch.testing.assert_close(x,y)
    print("PASS",dev,"torch.compile backend=aot_eager fullgraph forward + gradients",flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.manual_seed(616)
    funcs = {"nvrtc":runtime_compile, "attention":efficient_attention, "graph":cuda_graph, "aot":aot}
    for name in (sys.argv[1:] or funcs):
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                funcs[name](torch.device("cuda",i))
                torch.cuda.synchronize(i)


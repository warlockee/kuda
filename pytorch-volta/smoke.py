#!/usr/bin/env python3
"""Compact check that runs a GPU optimizer step on every visible supported card."""
import torch
from torch.nn import functional as F
import volta_ops as kv

print("torch",torch.__version__, "CUDA",torch.version.cuda, "cuDNN",torch.backends.cudnn.version())
torch.manual_seed(123)
count = 0
for i in range(torch.cuda.device_count()):
    if torch.cuda.get_device_capability(i) not in [(7,0),(7,5),(8,0),(8,6),(8,7),(8,9)]:
        continue
    dev = torch.device("cuda",i)
    x = torch.randn(128,64,device=dev)
    w = torch.nn.Parameter(torch.randn(64,128,device=dev)*0.1)
    opt = torch.optim.SGD([w],lr=0.1)
    gate,up = (x @ w).chunk(2,dim=1)
    prod = kv.swiglu(F.gelu(gate),up)
    torch.testing.assert_close(prod,F.silu(F.gelu(gate))*up)
    loss = prod.square().mean()
    loss.backward()
    before=w.detach().clone()
    opt.step()
    torch.cuda.synchronize(dev)
    assert torch.isfinite(w).all() and torch.isfinite(w.grad).all() and (w!=before).any()
    meta = kv.device_metadata(dev)
    print(f"PASS {dev} {torch.cuda.get_device_name(i)} sm_{meta['arch']//10} training step, loss={loss.item():.6f}")
    count+=1
assert count, "No supported GPU is visible"

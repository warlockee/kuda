#!/usr/bin/env python3
"""Acceptance checks for this source build. Run outside the PyTorch checkout."""
from pathlib import Path
import argparse
import os
import re
import sys

import torch
from torch import nn
from torch.nn import functional as F
import volta_ops as kv

PIN = "27e20e8715c941909a0fabc8d9efb408936a04b1"


def setup():
    torch.set_num_threads(2)
    torch.manual_seed(1712)
    print("PyTorch", torch.__version__, "git", torch.version.git_version)
    print("Toolkit",torch.version.cuda, "cuDNN",torch.backends.cudnn.version(),
          "NCCL",torch.cuda.nccl.version(), "GPU targets", torch.cuda.get_arch_list())
    assert Path(torch.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    version = os.environ.get("VOLTATORCH_VERSION", "2.16.0+ku129.volta")
    assert str(torch.__version__) in (version, version+".kv135")
    assert torch.version.git_version == PIN and torch.version.cuda == "12.9"
    assert torch.cuda.is_available() and torch.backends.cudnn.is_available()
    assert torch.backends.cudnn.version() == 91002
    required = {"sm_70","sm_75"}
    if os.environ.get("VOLTATORCH_TARGETS") == "all":
        required.update({"sm_80","sm_86","sm_87","sm_89"})
    assert required <= set(torch.cuda.get_arch_list())
    assert torch.distributed.is_available() and torch.distributed.is_nccl_available()
    assert torch.cuda.nccl.version()[:3] == (2,30,7)


def compare(actual, reference, rtol=2e-4, atol=2e-5):
    assert actual.is_cuda and reference.device.type=="cpu"
    torch.testing.assert_close(actual.detach().cpu().float(),reference.detach().float(),
                               rtol=rtol,atol=atol)
    return float((actual.detach().cpu().float() - reference.detach().float()).abs().max()) if actual.numel() else 0.


def gemm(dev):
    for dtype in (torch.float32,torch.float16):
        a = (torch.randn(256,384)/20).to(dtype)
        b = (torch.randn(384,192)/10).to(dtype)
        result = a.to(dev) @ b.to(dev)
        ref = a.float() @ b.float()
        tol = 0.001 if dtype==torch.float16 else 2e-5
        err = compare(result,ref,tol,tol)
        print("PASS GEMM",dtype, "max abs", f"{err:.3g}")


def conv(dev):
    x = torch.randn(3,8,21,23,requires_grad=True)
    w = (torch.randn(12,8,3,3)*0.12).requires_grad_()
    y = F.conv2d(x,w,padding=1)
    v = torch.randn_like(y)*0.05
    cpu = torch.autograd.grad(y, (x,w),v)
    a,b = [t.detach().to(dev).requires_grad_() for t in (x,w)]
    direct = torch.ops.aten.cudnn_convolution(a.detach(),b.detach(),[1,1],[1,1],[1,1],1,False,True,False)
    err = compare(direct,y)
    z = F.conv2d(a,b,padding=1)
    compare(z,y)
    gpu = torch.autograd.grad(z,(a,b),v.to(dev))
    errs = [compare(g,c,rtol=3e-4,atol=5e-5) for g,c in zip(gpu,cpu)]
    print("PASS cuDNN direct convolution, Conv2d input + weight gradients, max abs",
          [float(f"{e:.3g}") for e in (err,*errs)])


def attention(dev):
    cpu = [torch.randn(2,4,48,32,requires_grad=True) for _ in range(3)]
    a = F.scaled_dot_product_attention(*cpu, is_causal=True)
    grad = torch.randn_like(a)
    expected = torch.autograd.grad(a,cpu,grad)
    gpu = [t.detach().to(dev).requires_grad_() for t in cpu]
    z = F.scaled_dot_product_attention(*gpu,is_causal=True)
    compare(z,a)
    for g,c in zip(torch.autograd.grad(z,gpu,grad.to(dev)),expected):
        compare(g,c,rtol=0.0004,atol=8e-5)
    print("PASS causal scaled dot product attention + Q/K/V gradients")


def libraries(dev):
    data = torch.randn(18,512)
    y = torch.fft.rfft(data.to(dev))
    torch.testing.assert_close(y.cpu(),torch.fft.rfft(data), rtol=0.0002,atol=2e-5)
    a = torch.randn(64,64)*0.01+torch.eye(64)
    b = torch.randn(64,2)
    compare(torch.linalg.solve(a.to(dev),b.to(dev)),torch.linalg.solve(a,b))
    c = torch.diag(torch.arange(1.,65.)).to(dev).to_sparse()
    compare(torch.sparse.mm(c,b.to(dev)),torch.arange(1.,65.)[:,None]*b)
    print("PASS FFT, dense solve, sparse-dense matrix product")


def addon(dev,sm):
    meta = kv.device_metadata(dev)
    assert meta == dict(arch=100*sm[0]+10*sm[1],device_headers=13050,cccl=3005000,pi_x_1e6=3141592),meta
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        for dtype in [torch.float32,torch.float16]:
            for shape in [(19,31),(64,64),(0,3),()]:
                raw = [torch.randn(shape,dtype=dtype) for _ in range(3)]
                a,b,d = [t.to(dev).t() for t in raw]
                a.requires_grad_()
                b.requires_grad_()
                x,y = [t.t().float().requires_grad_() for t in raw[:2]]
                c = kv.swiglu(a,b)
                ref = F.silu(x)*y
                tol = 0.001 if dtype==torch.float16 else 4e-6
                compare(c,ref,tol,tol)
                da,db = torch.autograd.grad(c,(a,b),d)
                dx,dy = torch.autograd.grad(ref,(x,y),raw[2].t().float())
                compare(da,dx,tol,tol)
                compare(db,dy,tol,tol)
                if dtype==torch.float32:
                    z = kv.vec_add(a,b)
                    compare(z,x+y,0,0)
                    ga,gb = torch.autograd.grad(z,(a,b),d)
                    torch.testing.assert_close(ga,d)
                    torch.testing.assert_close(gb,d)
        for n in (262149,262144):
            a,b = torch.randn((2,n),device=dev)
            torch.testing.assert_close(kv.vec_add(a,b),a+b,atol=0,rtol=0)
        for bad in (lambda:kv.swiglu(a,b[:-1]),lambda:kv.vec_add(a.half(),b.half()),
                    lambda:kv.swiglu(a,b.half()),lambda:kv.swiglu(a,b.cpu())):
            try:
                bad()
            except (ValueError,TypeError,RuntimeError):
                pass
            else:
                raise AssertionError("Invalid input accepted")
    stream.synchronize()
    print("PASS KUDA vec_add and kvcc SwiGLU on non-default stream, autograd, input checks", meta)


def tensor_cores(dev):
    stream = torch.cuda.Stream(device=dev)
    worst = 0.
    with torch.cuda.stream(stream):
        for m,n,k in [(16,16,16),(48,80,32),(128,144,64),(64,64,0),(16,0,16)]:
            # Offset storage by one half and transpose the second input.
            x = torch.randn(m*k+1, dtype=torch.float16, device=dev)[1:].view(m,k)
            y = torch.randn(n,k, dtype=torch.float16, device=dev).T
            x.requires_grad_()
            y.requires_grad_()
            out = kv.wmma_mm(x,y)
            assert out.dtype==torch.float32
            dy = torch.randn_like(out)
            gx,gy = torch.autograd.grad(out,(x,y),dy)
            a,b = x.detach().float().cpu(), y.detach().float().cpu()
            worst = max(worst,compare(out,a@b,rtol=5e-5,atol=5e-5))
            compare(gx,dy.cpu()@b.T,rtol=1e-3,atol=1e-3)
            compare(gy,a.T@dy.cpu(),rtol=1e-3,atol=1e-3)
        bad = torch.ones((17,16),dtype=torch.float16,device=dev)
        try:
            kv.wmma_mm(bad,bad.T)
        except ValueError:
            pass
        else:
            raise AssertionError("Unsupported WMMA shape accepted")
    stream.synchronize()
    print(f"PASS KUDA Tensor Core FP16 x FP16 -> FP32 and gradients, max abs {worst:.3g}")


def train(dev):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(48,128)
            self.out = nn.Linear(64,8)

        def forward(self,x):
            gate,up = self.proj(x).chunk(2,dim=-1)
            return self.out(kv.swiglu(F.gelu(gate),up))

    torch.manual_seed(123)
    model = Net().to(dev)
    x = torch.randn(256,48,device=dev)
    y = x @ (torch.randn(48,8,device=dev)/7)
    optimizer = torch.optim.AdamW(model.parameters(),lr=0.015)
    losses = []
    for step in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x),y)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    series = torch.stack(losses).cpu()
    assert series.isfinite().all() and series[-1]<series[0]*0.1,series
    assert all(p.is_cuda and p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    print(f"PASS 40 AdamW updates, GELU + kvcc SwiGLU, MSE {series[0]:.6f} -> {series[-1]:.6f}")
    # One real mixed-precision update with FP32 master weights.
    scaler = torch.amp.GradScaler("cuda",init_scale=128.)
    before = model.out.weight.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.float16):
        pred = model(x)
        assert pred.dtype==torch.float16
        loss = F.mse_loss(pred,y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    assert (model.out.weight != before).any() and model.out.weight.isfinite().all()
    print("PASS AMP FP16 parameter update")


def loaded():
    allowed = Path(sys.prefix).resolve().parent
    names = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        if "/" not in line:
            continue
        path = Path(line.split()[-1])
        if re.match(r"lib(cudart|cublas|cudnn|cufft|curand|cusolver|cusparse|nvrtc|nvJitLink|nccl|cupti|torch_cuda|c10_cuda|openblas).*\.so",path.name):
            if not path.resolve().is_relative_to(allowed):
                raise RuntimeError(f"Unexpected library: {path}")
            names.add(path.name)
    for item in ["libcudart","libcudnn","libcublas","libcufft","libcusparse","libtorch_cuda","libnccl"]:
        assert any(name.startswith(item) for name in names),(item,names)
    print("PASS isolated user-space libraries", " ".join(sorted(names)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--both",action="store_true",help="require both SM70 and SM75")
    args = parser.parse_args()
    setup()
    found = set()
    for i in range(torch.cuda.device_count()):
        dev = torch.device("cuda",i)
        sm = torch.cuda.get_device_capability(i)
        if sm not in ((7,0),(7,5),(8,0),(8,6),(8,7),(8,9)):
            continue
        found.add(sm)
        with torch.cuda.device(i):
            print("GPU",i,torch.cuda.get_device_name(i),f"sm_{sm[0]}{sm[1]}",flush=True)
            gemm(dev)
            conv(dev)
            attention(dev)
            libraries(dev)
            addon(dev,sm)
            tensor_cores(dev)
            train(dev)
            torch.cuda.synchronize(i)
    assert found and (not args.both or {(7,0),(7,5)} <= found)
    loaded()
    print("PASS source build verification")


if __name__=="__main__":
    main()

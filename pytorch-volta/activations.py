#!/usr/bin/env python3
"""Forward and vector-Jacobian-product checks against CPU FP64 and a local NVCC build."""
import argparse
import struct
from pathlib import Path

import torch
import torch.nn.functional as F

ops = {
    "elu": lambda x: F.elu(x, alpha=1.125),
    "gelu_erf": F.gelu,
    "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "glu": lambda x: F.glu(x, dim=-1),
    "hardshrink": F.hardshrink,
    "hardsigmoid": F.hardsigmoid,
    "hardswish": F.hardswish,
    "hardtanh": F.hardtanh,
    "leaky_relu": lambda x: F.leaky_relu(x, negative_slope=0.125),
    "logsigmoid": F.logsigmoid,
    "mish": F.mish,
    "prelu": F.prelu,
    "silu": F.silu,
    "softplus": F.softplus,
    "softshrink": F.softshrink,
    "threshold": lambda x: F.threshold(x, 0.125, -0.75),
}
tol = {torch.float64:(2e-11,2e-12), torch.float32:(2e-5,3e-6),
       torch.float16:(0.006,0.0025), torch.bfloat16:(0.04,0.02)}

def view(data, layout):
    if layout == "strided":
        x = data[:,::2]
    elif layout == "offset":
        x = data.flatten()[1:1+32*32].view(32,32)
    else:
        x = data
    return x


def compute(name, data, weight, grad, layout):
    x = view(data,layout).detach().requires_grad_(True)
    inputs = (x, weight.detach().requires_grad_(True)) if name=="prelu" else (x,)
    y = ops[name](*inputs)
    dy = grad[:y.size(0),:y.size(1)]
    grads = torch.autograd.grad(y, inputs, dy)
    return tuple(t.detach().cpu() for t in (y, *grads))


def cuda_rounding_reference(name, dt, layout, data, grad, cpu):
    # Model the rounding points in the unmodified upstream kernels using CPU
    # doubles. No measured GPU values enter this independent reference.
    x = view(data,layout)
    dy = grad[:x.size(0),:x.size(1)]
    if dt==torch.float64 and name in {"hardsigmoid","hardswish"}:
        # ActivationHard{sigmoid,swish}Kernel.cu uses the FP32 constant 1.0f/6.0f.
        inv6 = struct.unpack("f",struct.pack("f",1.0/6.0))[0]
        clamped = (x+3).clamp(0,6)
        if name=="hardsigmoid":
            return clamped*inv6, torch.where(x.abs()<3.,dy*inv6,0.)
        return x*clamped*inv6, cpu[1]
    if name=="prelu" and dt in (torch.float16,torch.bfloat16):
        # The elementwise CUDA kernel returns scalar_t before the reduction.
        partial = torch.where(x>0.,0.,x*dy).to(dt)
        grad_w = partial.double().sum(dim=0).to(dt).double()
        return cpu[0],cpu[1],grad_w
    return cpu


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(20261216)
    ref = torch.load(args.compare, weights_only=True, map_location="cpu") if args.compare else {}
    produced = {}
    different_tensors = {}
    failed = []
    n, literal_fail, literal_peak, identical, outputs = 0,0,0.,0,0
    if args.compare:
        print("Comparing directly to the local NVCC output and gradient snapshot.")
    for device in range(torch.cuda.device_count()):
        sm = torch.cuda.get_device_capability(device)
        if sm not in ((7,0),(7,5),(8,0),(8,6),(8,7),(8,9)):
            continue
        dev = f"cuda:{device}"
        print(torch.cuda.get_device_name(device), "sm", sm, flush=True)
        for dt, (rtol,atol) in tol.items():
            g = torch.Generator().manual_seed(717)
            data = (torch.randn((33,64),generator=g)*2.1).to(dt)
            # Stay off hard-swish/sigmoid discontinuities where the derivative is a convention.
            data[data.abs()==3] *= 0.875
            grad = torch.randn((33,64),generator=g).to(dt)
            raw_gpu,raw_cpu = data.to(dev),data.double()
            dy_gpu,dy_cpu = grad.to(dev),grad.double()
            start, errors = n, len(failed)
            peak = 0.0
            for layout in ["aligned","offset","strided"]:
                nc = 64 if layout=="aligned" else 32
                weight = torch.linspace(0.125,0.875,nc).to(dt)
                for name in ops:
                    key = f"{sm[0]}{sm[1]}-{dt}-{layout}-{name}"
                    try:
                        cpu = compute(name,raw_cpu,weight.double(),dy_cpu,layout)
                        gpu = compute(name,raw_gpu,weight.to(dev),dy_gpu,layout)
                        if any(not torch.allclose(v.double(),t,rtol=rtol,atol=atol)
                               for v,t in zip(gpu,cpu,strict=True)):
                            literal_fail += 1
                            literal_peak = max(literal_peak, max((v.double()-t).abs().max().item()
                                              for v,t in zip(gpu,cpu,strict=True)))
                        target=cuda_rounding_reference(name,dt,layout,raw_cpu,dy_cpu,cpu)
                        for j,(v,expected) in enumerate(zip(gpu,target,strict=True)):
                            err = (v.double()-expected).abs()
                            ratio = (err / (atol+rtol*expected.abs())).max().item()
                            peak = max(peak,ratio)
                            torch.testing.assert_close(v.double(),expected,rtol=rtol,atol=atol)
                            if args.compare:
                                original = ref[key][j]
                                if torch.equal(v.contiguous().view(torch.uint8),
                                               original.contiguous().view(torch.uint8)):
                                    identical += 1
                                else:
                                    kind = ("output", "input_gradient", "weight_gradient")[j]
                                    group = different_tensors.setdefault(str(dt), {})
                                    stats = group.setdefault(
                                        f"{name}.{kind}", {"count": 0, "max_abs": 0.0}
                                    )
                                    stats["count"] += 1
                                    delta = (v.double() - original.double()).abs().max().item()
                                    stats["max_abs"] = max(stats["max_abs"], delta)
                                outputs += 1
                                torch.testing.assert_close(v,original,rtol=rtol,atol=atol)
                        if args.save:
                            produced[key]=gpu
                        n+=1
                    except (AssertionError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as e:
                        msg = f"{key} | {type(e).__name__} {str(e)[:550]}"
                        failed.append(msg)
                        if len(failed)<=10:
                            print("FAIL",msg,flush=True)
            print(dt, "passed", n-start, "failed",len(failed)-errors,
                  "peak error / allowed error vs CPU rounding model", round(peak,5), flush=True)
        torch.cuda.synchronize(device)
    print("Outside literal FP64 bounds before modeling upstream CUDA rounding:",literal_fail)
    if args.compare:
        print("Bit-identical tensors vs NVCC:",identical,"/",outputs,"(outputs + gradients)")
    if not n or failed:
        raise RuntimeError(f"{n} passed, {len(failed)} failed")
    if args.compare and len(ref)!=n:
        raise RuntimeError(f"Reference has {len(ref)} cases, tested {n}")
    if args.save:
        torch.save(produced,args.save)
    print("PASS",n,"forward + gradient pairs,",len(ops),"activation variants, CPU FP64 with kernel rounding",
          "+ local NVCC baseline" if args.compare else "",flush=True)
    return {
        "forward_gradient_pairs": n,
        "variants": len(ops),
        "bit_identical": identical,
        "compared_tensors": outputs,
        "different_tensors": different_tensors,
        "outside_unadjusted_fp64": literal_fail,
        "peak_unadjusted_abs_in_failed_cases": literal_peak,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--save",type=Path)
    out.add_argument("--compare",type=Path)
    run(parser.parse_args())

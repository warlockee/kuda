"""Build the same native LibTorch operator through either supported compiler."""
import argparse
import os
import subprocess as sp
import tempfile
from pathlib import Path

import torch
from torch.nn.functional import rms_norm


def build(compiler,work):
    src = Path(__file__).with_name("rmsnorm.cu").resolve()
    torch_root = Path(torch.__file__).resolve().parent
    if compiler=="kvcc":
        lib = work/"rmsnorm_kvcc.so"
        targets = os.environ.get("VOLTATORCH_TARGETS", "both")
        sp.check_call(["kvcc",f"--arch={targets}","-O3","-std=c++20","-shared","-fPIC",
            "-I"+str(torch_root/"include"),"-I"+str(torch_root/"include/torch/csrc/api/include"),
            "-D_GLIBCXX_USE_CXX11_ABI="+str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
            str(src),"-L"+str(torch_root/"lib"),"-ltorch_cpu","-lc10_cuda","-lc10","-o",str(lib)])
        torch.ops.load_library(str(lib))
    else:
        from torch.utils.cpp_extension import load
        load(name="kv_nvcc_rmsnorm",sources=[str(src)],
             extra_cuda_cflags=["-O3","-Wno-deprecated-gpu-targets"],
             is_python_module=False,build_directory=str(work),verbose=False)

def check(compiler):
    torch.manual_seed(71)
    count=0
    for i in range(torch.cuda.device_count()):
        dev=torch.device("cuda",i)
        with torch.cuda.stream(torch.cuda.Stream(device=dev)):
            for rows,width in [(0,16),(1,3),(31,257),(32,2048),(7,4097)]:
                x=torch.randn((width,rows),device=dev).T
                w=torch.randn(width*2,device=dev)[::2]
                actual=torch.ops.kv_example.rmsnorm(x,w,1e-5)
                expected=rms_norm(x,(width,),w,1e-5)
                torch.testing.assert_close(actual,expected,rtol=1e-5,atol=2e-6)
        torch.cuda.synchronize(dev)
        print("PASS",compiler,torch.cuda.get_device_name(i), "native LibTorch RMSNorm, five input shapes")
        count+=1
    assert count

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("compiler",choices=["kvcc","nvcc"])
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="kv-rms-") as tmp:
        build(args.compiler,Path(tmp))
        check(args.compiler)

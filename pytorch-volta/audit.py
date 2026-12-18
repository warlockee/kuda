#!/usr/bin/env python3
"""Audit the CUDA objects, their CMake inputs and the wheel actually installed."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import re
import subprocess as sp

TARGETS = [70,75,80,86,87,89] if os.environ.get("VOLTATORCH_TARGETS") == "all" else [70,75]
HERE = Path(__file__).resolve().parent
SRC = HERE/"pytorch"
NATIVE = SRC/"aten/src/ATen/native/cuda"
EXPECTED = "27e20e8715c941909a0fabc8d9efb408936a04b1"

def digest(buf):
    return sha256(buf).hexdigest()

def section(obj, name):
    headers = sp.check_output(["readelf", "-SW", obj], text=True)
    m = re.search(r"\]\s+"+re.escape(name)+r"\s+PROGBITS\s+\S+\s+(\S+)\s+(\S+)", headers)
    if not m:
        raise RuntimeError(f"Missing {name} in {obj}")
    start, size = (int(x,16) for x in m.groups())
    with obj.open("rb") as f:
        f.seek(start)
        return f.read(size)

def inspect(src):
    obj = HERE / (src.name + ".kv.o")
    cuobjdump = str(Path(os.environ["CUDA_HOME"])/"bin/cuobjdump")
    images = sp.check_output([cuobjdump,"--list-elf",obj],text=True)
    if sorted(re.findall(r"\.sm_(\d+)\.cubin",images)) != list(map(str,TARGETS)):
        raise RuntimeError("Unexpected device code in "+obj.name)
    names = set(section(obj, ".rodata.str1.1").split(b"\0"))
    lines = sp.check_output([cuobjdump,"--dump-elf-symbols",obj]).splitlines()
    gpu = Counter(row.split()[-1] for row in lines if b"STO_ENTRY" in row)
    if not gpu or set(gpu.values()) != {len(TARGETS)} or set(gpu) - names:
        raise RuntimeError(f"Host and device disagree in {obj.name}")
    fatbin = section(obj, ".nv_fatbin")
    return {"source": str(src.relative_to(SRC)), "source_sha256": digest(src.read_bytes()),
            "object_sha256": digest(obj.read_bytes()), "entries_per_sm": len(gpu),
            "fatbin_sha256": digest(fatbin), "bytes": len(fatbin)}

def generate(partial):
    if sp.check_output(["git","rev-parse","HEAD"],cwd=SRC,text=True).strip() != EXPECTED:
        raise RuntimeError("Unexpected PyTorch checkout")
    files = sorted(NATIVE.glob("Activation*Kernel.cu"))
    if len(files)!=15:
        raise RuntimeError("Unexpected activation set")
    sp.check_call(["git","diff","--exit-code","HEAD","--",*files],cwd=SRC)
    if partial:
        files = [s for s in files if (HERE/(s.name+".kv.o")).is_file()]
    data = [inspect(f) for f in files]
    for row in data:
        print(Path(row["source"]).name, row["entries_per_sm"], "entries per GPU architecture")
    print("Verified",len(data),"source files,",sum(r["entries_per_sm"] for r in data),"entry points per architecture")
    if partial:
        return
    overlays = []
    for src in ("aten/src/ATen/native/cuda/Loops.cuh","c10/util/C++17.h"):
        original = (SRC/src).read_bytes()
        changed = (HERE/"threshold-include"/src.removeprefix("aten/src/")).read_bytes()
        key = b"#if defined(__HIP__)"
        if changed != original.replace(key,key+b" || (defined(__clang__) && defined(KUDA_VOLTA_SPLIT))"):
            raise RuntimeError("Unexpected compatibility header: "+src)
        overlays.append({"source":src, "original_sha256":digest(original),
                         "overlay_sha256":digest(changed), "applies_to":"ActivationThresholdKernel.cu"})
    manifest = {"pytorch_git":EXPECTED, "sm":TARGETS, "kernels":data,
                "threshold_headers":overlays}
    (HERE/"kv-objects.json").write_text(json.dumps(manifest, indent=2)+"\n")
    rows = [f'  "{d["source"]}|{d["source_sha256"]}|{d["object_sha256"]}"' for d in data]
    (HERE/"kv-objects.cmake").write_text("set(KV_UNITS\n"+"\n".join(rows)+"\n)\n")

def verify(image):
    import torch
    if torch.version.git_version != EXPECTED:
        raise RuntimeError(f"Expected {EXPECTED}, got {torch.version.git_version}")
    lib = Path(torch.__file__).resolve().parent/"lib/libtorch_cuda.so"
    data = json.loads((HERE/"kv-objects.json").read_text())
    total = 0
    with lib.open("rb") as file, mmap.mmap(file.fileno(),0,access=mmap.ACCESS_READ) as mapped:
        for row in data["kernels"]:
            name = Path(row["source"]).name
            fat = section(HERE/(name+".kv.o"), ".nv_fatbin")
            if digest(fat) != row["fatbin_sha256"]:
                raise RuntimeError(f"{name}: object has changed")
            offset = mapped.find(fat)
            if (offset >= 0) != (image=="hybrid"):
                raise RuntimeError(f"{name} offset {offset} is inconsistent with {image}")
            total += offset >= 0
            row["offset"] = offset
        data["libtorch_cuda_sha256"] = digest(mapped)
    data["torch"] = str(torch.__version__)
    print("Verified",image,torch.__version__,"matching kvcc fatbins",total,"of",len(data["kernels"]))
    print("libtorch_cuda.so SHA-256",data["libtorch_cuda_sha256"])
    (HERE/f"attestation-{image}.json").write_text(json.dumps(data,indent=2)+"\n")

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--image",choices=["hybrid","reference"])
    args=parser.parse_args()
    if args.image:
        verify(args.image)
    else:
        generate(args.partial)

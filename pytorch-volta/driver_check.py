#!/usr/bin/env python3
"""Have the actual driver load every activation image and resolve each kernel symbol."""
import ctypes as c
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from audit import HERE, section
sys.path.insert(0,str(Path(os.environ["KUDA_HOME"])/"python"))
import kuda_volta as ku

for fn,args in {"ModuleLoadData":[ku.P,ku.P], "ModuleUnload":[ku.P],
                "FuncGetAttribute":[ku.P,ku.I,ku.P], "DeviceGetCount":[ku.P]}.items():
    call = getattr(ku.lib, "ku"+fn)
    call.argtypes, call.restype = args, ku.I


def run():
    data = json.loads((HERE/"kv-objects.json").read_text())
    images = []
    for entry in data["kernels"]:
        obj = HERE/(Path(entry["source"]).name+".kv.o")
        raw = sp.check_output([os.environ["CUDA_HOME"]+"/bin/cuobjdump","--dump-elf-symbols",obj])
        kernels = {row.split()[-1] for row in raw.splitlines() if b"STO_ENTRY" in row}
        images.append((c.create_string_buffer(section(obj,".nv_fatbin")),sorted(kernels)))
    ku._ku("Init",0)
    count = ku.I()
    ku._ku("DeviceGetCount", c.byref(count))
    assert count.value
    for index in range(count.value):
        with ku.Session(index) as session:
            found = 0
            for image,names in images:
                mod = ku.P()
                ku._ku("ModuleLoadData",c.byref(mod),image)
                try:
                    for name in names:
                        func,version = ku.P(),ku.I()
                        ku._ku("ModuleGetFunction",c.byref(func),mod,name)
                        # CU_FUNC_ATTRIBUTE_BINARY_VERSION = 6 in cuda.h.
                        ku._ku("FuncGetAttribute",c.byref(version),6,func)
                        assert version.value==session.sm, (version.value, session.sm, name)
                        found += 1
                finally:
                    ku._ku("ModuleUnload",mod)
            print("PASS",session.name, "sm_"+str(session.sm),len(images),"modules,",found,
                  "symbols loaded and binary architecture checked",flush=True)


if __name__=="__main__":
    run()


"""Compile selected, upstream ATen kernels with the dual-version kvcc path."""
import json, shlex, sys, subprocess, os
from pathlib import Path
base = Path(__file__).resolve().parent
p = Path(os.environ["P"])
sdk = p/'cuda/include'
includes = base/'kv_includes'
includes.mkdir(exist_ok=True)
for x in sdk.iterdir():
    if x.is_symlink() and not (includes/x.name).exists():
        (includes/x.name).symlink_to(x)
d = json.loads((base/'pytorch/build/compile_commands.json').read_text())
available = {Path(e["file"]).name:e for e in d if "/aten/src/ATen/native/cuda/Activation" in e["file"] and e["file"].endswith("Kernel.cu")}
if len(available)!=15:
    raise RuntimeError("Configure the reference build first, including all 15 activation sources")
for name in (sys.argv[1:] or sorted(available)):
    if name not in available:
        raise ValueError("Unknown activation source "+name)
    obj = base/f'{name}.kv.o'
    log = base/f'{name}.kv.log'
    unit = available[name]
    raw = shlex.split(unit['command'])
    args = [a for a in raw if a.startswith(('-I','-D','-U'))]
    for k,v in enumerate(raw):
        if v == '-isystem':
            inc = Path(raw[k+1])
            if inc.is_dir() and inc != sdk:
                args.append('-I'+str(inc))
    args.append('-I'+str(includes))
    if name == 'ActivationThresholdKernel.cu':
        # Select the existing host/device tuple apply for Clang's device-only functors.
        # Neither define __HIP__ globally nor edit upstream files.
        shadow = base/'threshold-include'
        for prefix, relative in [('aten/src','ATen/native/cuda/Loops.cuh'),('.','c10/util/C++17.h')]:
            header = (base/'pytorch'/prefix/relative).read_text()
            token = '#if defined(__HIP__)'
            if header.count(token)!=1:
                raise RuntimeError("Unsupported PyTorch revision for "+relative)
            path = shadow / relative
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(header.replace(token,token+' || (defined(__clang__) && defined(KUDA_VOLTA_SPLIT))'))
        args.insert(0,'-I'+str(shadow))
    cmd = ['kvcc','--arch='+os.environ.get('VOLTATORCH_TARGETS','both'),'-O3','-std=c++20','-fPIC','-c',*args,unit['file'],'-o',str(obj)]
    with log.open('w') as fp:
        ret = subprocess.run(cmd,cwd=unit['directory'],stdout=fp,stderr=subprocess.STDOUT)
    print(name,'kvcc',ret.returncode,'log',log.stat().st_size)
    if ret.returncode:
        msgs=[l for l in log.read_text().splitlines() if 'error:' in l]
        for m in (msgs or log.read_text().splitlines()[-3:])[:5]:
            print(m.replace(str(base/'pytorch')+'/','').replace(str(p),'DEV')[:225])
        sys.exit(ret.returncode)

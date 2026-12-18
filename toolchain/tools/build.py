#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
import concurrent.futures
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'toolchain/12.9.2'
os.chdir(ROOT)
env = dict(os.environ,PATH=str(OLD/'bin')+os.pathsep+os.environ['PATH'])
def run(*cmd):
    sp.run(cmd,check=True,env=env)

def output(*cmd):
    return sp.check_output(cmd,env=env,text=True)

def kernel(arch,tmp):
    print(f'Building native sm_{arch} KUDA operators',flush=True)
    ptx=tmp/f'ops.{arch}.ptx'
    cubin=tmp/f'ops.sm_{arch}.cubin'
    params=tmp/f'ops.{arch}.json'
    run('bin/kvcc',f'-arch=sm_{arch}','--cubin','--keep-ptx',ptx,'-O3','src/ops.cu','-o',cubin)
    run(sys.executable,'-B','tools/manifest.py',ptx,params)
    sass=output(OLD/'bin/cuobjdump','--dump-sass','-fun','wmma_gemm',cubin)
    if 'HMMA.' not in sass:
        raise RuntimeError('WMMA Tensor Core instructions missing')
    if arch==70:
        q=output(OLD/'bin/cuobjdump','--dump-sass','-fun','q4k_gemv',cubin)
        if 'IDP.4A.U8.S8' not in q:
            raise RuntimeError('mixed-sign integer dot product instructions missing')
    print(f"sm_{arch}: 86 entry points, {len(re.findall('HMMA[.]',sass))} HMMA opcodes in wmma_gemm",flush=True)
    return cubin,params

def exported(path,flag):
    return {line.split()[-1] for line in output('nm','-D',flag,path).splitlines()
            if re.match(r'^ku[A-Z]',line.split()[-1])}

def build(tmp):
    (ROOT/'lib').mkdir(exist_ok=True)
    (ROOT/'share').mkdir(exist_ok=True)
    opts = ['-O2','-Wall','-Wextra','-Werror','-Iinclude']
    lib = tmp/'libkuda.so'
    driver = tmp/'kuda-driver-test'
    run('gcc','-std=c11',*opts,'-isystem',OLD/'include','-fPIC','-shared','src/kuda.c',
        '-Wl,-z,defs,-soname,libkuda.so','-L/usr/lib/wsl/lib','-l:libcuda.so.1','-o',lib)
    run('g++','-std=c++17',*opts,'tests/driver.cpp','-L'+str(tmp),
        '-Wl,-rpath,$ORIGIN/../lib','-lkuda','-o',driver)
    for name, file in [('kuda-opseq','tests/opseq.c'),('kuda-packed-test','tests/packed_ops.c')]:
        run('gcc','-std=c11',*opts,file,'-L'+str(tmp),
            '-Wl,-rpath,$ORIGIN/../lib','-lkuda','-lm','-o',tmp/name)
    api=set(re.findall(r'^CUresult (ku\w+)\(',Path('include/kuda.h').read_text(),re.M))
    if not (len(api)==60 and api==exported(lib,'--defined-only')==exported(driver,'--undefined-only')):
        raise RuntimeError('KUDA API coverage mismatch')
    print(f'KUDA driver: {len(api)} public calls matched and linked',flush=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        images=list(pool.map(lambda a:kernel(a,tmp),(70,75,80,86,87,89)))
    if len({manifest.read_bytes() for _,manifest in images}) != 1:
        raise RuntimeError('diverging PTX argument layouts')
    for image,_ in images:
        image.replace(ROOT/'share'/image.name)
    images[0][1].replace(ROOT/'share/ops.json')
    for file in (driver,tmp/'kuda-opseq',tmp/'kuda-packed-test'):
        file.replace(ROOT/'bin'/file.name)
    lib.replace(ROOT/'lib'/lib.name)

if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='.build-') as temp:
        build(Path(temp))

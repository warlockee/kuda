#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild with NVCC, compare all 86 production entry points on a real GPU."""
import concurrent.futures
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
from cross import cases

root=Path(__file__).resolve().parents[1]
os.chdir(root)
def verify(dev,sm,tmp):
    tmp=tmp/str(dev)
    tmp.mkdir()
    ref, test_a, test_b = (tmp/x for x in ('nvcc.cubin','probes-a.cubin','probes-b.cubin'))
    args=['-arch=sm_'+sm,'-std=c++20','-O3','--cubin']
    sp.run(['bin/nvcc-volta',*args,'src/ops.cu','-o',ref],check=True)
    sp.run(['bin/nvcc-volta',*args,'tests/probes.cu','-o',test_a],check=True)
    sp.run(['bin/kvcc',*args,'tests/probes.cu','-o',test_b],check=True)
    log=sp.run(['bin/kuda-opseq',ref,f'share/ops.sm_{sm}.cubin',dev,test_a,test_b],
               text=True,stdout=sp.PIPE,stderr=sp.STDOUT)
    if log.returncode:
        raise RuntimeError(f'opseq on {dev} failed\n{log.stdout}')
    lines=log.stdout.splitlines()
    checks=[s.split()[-1] for s in lines if ' OK (bit-exact)' in s]
    extra={'sh2test','scaletest','bptest','htest','red_test','mma_test'}
    primary=set(checks)-extra
    other=set(cases())
    expected=set((root/'src/ops.txt').read_text().splitlines())
    if (len(checks)!=92 or not extra <= set(checks) or primary & other or
        len(expected)!=86 or len(primary)!=36 or primary | other != expected):
        raise RuntimeError('unexpected test coverage\n'+log.stdout)
    repeat=sp.run([sys.executable,'-B','tests/cross.py',dev,ref],
                  text=True,stdout=sp.PIPE,stderr=sp.STDOUT)
    if repeat.returncode:
        raise RuntimeError(f'additional comparison on {dev} failed\n{repeat.stdout}')
    checked={s[5:] for s in repeat.stdout.splitlines() if s.startswith('PASS ')}
    if not other<=checked:
        raise RuntimeError('incomplete comparison')
    return (f'GPU {dev} sm_{sm} | {lines[-1]}\n'
            f'PASS {len(primary)} KUDA operators in opseq + {len(other)} more with canaries. '
            'All 86 byte-identical to NVCC on these inputs. Six test-only kernels counted separately.')

if __name__=='__main__':
    pairs=[pair.split(':') for pair in sys.argv[1:]]
    if not pairs: raise SystemExit('run kuda-check --full instead')
    print('Recompiling the reference cubins with NVIDIA nvcc 12.9 ...',flush=True)
    with tempfile.TemporaryDirectory(prefix='ku-parity-') as tmp:
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            for result in pool.map(lambda p: verify(*p,Path(tmp)),pairs):
                print(result,flush=True)

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch locked packages into a private cache. Never invoke apt or dpkg -i."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT/'dependencies.json').read_text())

def valid(path, item):
    if not path.is_file() or path.stat().st_size != item['size']:
        return False
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest() == item['sha256']

def download(cache, name, offline):
    item = LOCK[name]
    url = item['url']
    target = cache/url.rsplit('/',1)[1]
    if not valid(target,item):
        if offline:
            raise SystemExit(f'Offline cache file missing or invalid: {target}')
        if not url.startswith(('https://developer.download.nvidia.com/','https://apt.llvm.org/',
                               'https://archive.ubuntu.com/')):
            raise ValueError('untrusted package URL')
        print(f'Fetching {name} ...',flush=True)
        with tempfile.TemporaryDirectory(dir=cache,prefix='.download-') as tmp:
            file = Path(tmp)/'package'
            curl = ['curl','--proto','=https','--proto-redir','=https','-fsSL',
                    '--retry','3','--retry-all-errors','--connect-timeout','25','--max-time','360']
            # Ranged requests avoid partial transfers on long downloads.
            if item['size'] > 16_000_000 and 'nvidia.com/' in url:
                def segment(start):
                    end = min(item['size'],start+2_000_000)-1
                    part = Path(tmp)/str(start)
                    sp.run(curl+['--range',f'{start}-{end}','--max-filesize',str(end-start+1),
                                 url,'-o',part],check=True)
                    if part.stat().st_size!=end-start+1:
                        raise ValueError('bad HTTP range')
                    return part
                try:
                    with concurrent.futures.ThreadPoolExecutor(4) as pool, file.open('wb') as out:
                        for part in pool.map(segment,range(0,item['size'],2_000_000)):
                            out.write(part.read_bytes())
                except (ValueError,sp.CalledProcessError):
                    pass
            if not valid(file,item):
                sp.run(curl+[url,'-o',file],check=True)
            if not valid(file,item):
                raise SystemExit(f'SHA-256 verification failed: {name}')
            os.replace(file,target)
    print(f'SHA-256 OK  {name}',flush=True)
    return target

def install_tools(toolchain,cache,offline=False):
    cache.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        files = list(pool.map(lambda k: download(cache,k,offline),LOCK))
    for name,package in zip(LOCK,files):
        folder = LOCK[name]['folder']
        dst = toolchain/folder
        dst.mkdir(parents=True,exist_ok=True)
        if folder=='llvm':
            sp.run(['dpkg-deb','-x',package,dst],check=True)
        else:
            cmd = ['tar','-xf',package,'-C',dst,'--strip-components=1',
                   '--no-same-owner','--no-same-permissions']
            if name.endswith('-libnvvm'):
                cmd += ['--wildcards','*/nvvm/libdevice/*']
            elif folder=='13.5.1' or name.endswith('-libcurand'):
                cmd += ['--wildcards','*/include/*']
            sp.run(cmd,check=True)
    (toolchain/'13.5.1/bin').mkdir(exist_ok=True)
    (toolchain/'12.9.2/lib64').symlink_to('lib',target_is_directory=True)

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build an isolated, user-owned installation on Linux x86-64."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess as sp
import sys
import tempfile
sys.dont_write_bytecode = True
from tools.fetch import install_tools, ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix',type=Path,default=Path.home()/'.local/opt/kuda-volta')
    p.add_argument('--cache',type=Path,default=Path.home()/'.cache/kuda-volta')
    p.add_argument('--offline',action='store_true',help='verify and use cached archives only')
    a=p.parse_args()
    dest=a.prefix.expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        p.error(f'{dest} already exists. Select a fresh --prefix.')
    if any(c in str(dest) for c in (',',':','\n')):
        p.error('prefix contains separators used by the linker')
    if sys.version_info < (3,11) or platform.system()!='Linux' or platform.machine()!='x86_64':
        p.error('requires Linux x86_64 with Python 3.11 or newer')
    if os.geteuid()==0:
        p.error('run as your WSL user, e.g. wsl -d Ubuntu -u YOUR_LINUX_USER')
    for name in ['bash','gcc','g++','dpkg-deb','tar','xz','nm']+([] if a.offline else ['curl']):
        if not shutil.which(name):
            p.error(f'missing program: {name}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.kv-build-') as tmp:
        stage=Path(tmp)/'kuda-volta'
        stage.mkdir()
        for name in ['bin','include','ops','src','examples','tests','tools','python']:
            shutil.copytree(ROOT/name,stage/name,ignore=shutil.ignore_patterns('__pycache__'))
        for name in ['NOTICE','README.md','LICENSE','dependencies.json','env.sh','install.py']:
            shutil.copy2(ROOT/name,stage/name)
        for item in (stage/'bin').iterdir():
            item.chmod(0o755)
        install_tools(stage/'toolchain',a.cache.expanduser().resolve(),a.offline)
        sp.run([sys.executable,'-B',stage/'tools/build.py'],cwd=stage,check=True)
        if dest.exists() or dest.is_symlink():
            p.error('destination appeared during build')
        stage.rename(dest)
    print('Installed:',dest)
    print('Bash: source "'+str(dest/'env.sh')+'"')
    print('Check: kuda-check --full')

if __name__=='__main__':
    main()

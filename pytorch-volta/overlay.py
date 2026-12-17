import os,shutil,re,sys
from pathlib import Path
prefix=Path(os.environ['P']); ku=Path(os.environ['KUDA_HOME'])/'toolchain/12.9.2'
sdk=prefix/'cuda'
if not sdk.exists():
    shutil.copytree(ku,sdk,symlinks=True,copy_function=os.link)
nv=prefix/'venv/lib/python3.12/site-packages/nvidia'
def sym(target,link):
 if link.is_symlink() or link.exists():return
 link.symlink_to(target)
for folder in sorted(nv.iterdir()):
 if (folder/'include').is_dir():
  for child in sorted((folder/'include').iterdir()):
   if child.name.startswith('__'):continue
   sym(child,sdk/'include'/child.name)
 if (folder/'lib').is_dir():
  for lib in sorted((folder/'lib').glob('lib*.so*')):
   sym(lib,sdk/'lib'/lib.name)
   sym(lib.name,sdk/'lib'/re.split(r'\.so(?:\.|$)',lib.name)[0].__add__('.so'))
deps=prefix/'deps/usr'
lib=deps/'lib/x86_64-linux-gnu'
sym('/usr/lib/x86_64-linux-gnu/libpython3.12.so.1',lib/'libpython3.12.so.1')
sym('/usr/lib/x86_64-linux-gnu/libnuma.so.1',lib/'libnuma.so.1.0.0')
bindir=prefix/'bin';bindir.mkdir(exist_ok=True)
sym(deps/'bin/ld.lld-20',bindir/'ld.lld')
sym(sdk/'lib',sdk/'lib64')
for k in ('cublas','cudnn','cusparse','curand','nvrtc','cupti','cufft','cusolver','nccl','nvJitLink','cudart'):
 l=sdk/'lib'/('lib'+k+'.so')
 print(k,l.resolve())
 assert l.is_file()
assert (sdk/'include/cudnn.h').is_file()
assert (sdk/'include/cublas_v2.h').is_file()
assert (lib/'libpython3.12.so').is_file()
assert (bindir/'ld.lld').is_file()

#!/usr/bin/env python3
"""Unpack the pinned Ubuntu development packages into the private prefix."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess as sp

base = Path(__file__).resolve().parent
prefix = Path(os.environ["P"])
records = json.loads((base/"debs.lock.json").read_text())

def valid(path, sha):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()==sha

def fetch(record):
    name,version,url,sha = record
    if not url.startswith("https://archive.ubuntu.com/ubuntu/pool/"):
        raise ValueError(name)
    cache = base / url.split("/")[-1]
    if not valid(cache,sha):
        tmp = cache.with_suffix(".deb.partial")
        sp.run(["curl","--retry","4","--retry-all-errors","--proto","=https","-fsSL",url,"-o",tmp],check=True)
        if not valid(tmp,sha):
            raise RuntimeError("Ubuntu SHA256 mismatch for "+name)
        tmp.replace(cache)
    print("Verified", name,version,flush=True)
    return cache

def main():
    (prefix/"deps").mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(fetch,records))
    for pkg in paths:
        sp.run(["dpkg-deb","-x",pkg,prefix/"deps"],check=True)


if __name__=="__main__":
    main()


#!/usr/bin/env python3
"""Validate GPU kernels and record their parameter layout for ctypes callers."""
import json
import re
import sys
from pathlib import Path

def signatures(ptx):
    result = {}
    kinds = {'u64 .ptr':'p', 'u32':'i', 'f32':'f'}
    for name, args in re.findall(r'\.visible\s+\.entry\s+(\w+)\s*\((.*?)\)', ptx, re.S):
        types = []
        for arg in args.split(',') if args.strip() else ():
            m = re.match(r'\s*\.param\s+\.(\w+(?: \.ptr)?)\s+', arg)
            if not m or m.group(1) not in kinds:
                raise ValueError(f"unsupported PTX parameter of {name}: {arg}")
            types.append(kinds[m.group(1)])
        result[name] = ''.join(types)
    return dict(sorted(result.items()))

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    entries = signatures(Path(sys.argv[1]).read_text())
    if sorted(entries) != (root/'src/ops.txt').read_text().splitlines():
        raise SystemExit('KUDA kernel list changed. Check src/ops.txt.')
    Path(sys.argv[2]).write_text(json.dumps(entries, indent=2)+'\n')

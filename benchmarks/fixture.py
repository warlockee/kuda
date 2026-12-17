"""Deterministic tokenizer-specific prompt and continuation. No datasets."""

import argparse
import hashlib
from pathlib import Path

from tokenizers import Tokenizer

TEXT = """Write a Python function that accepts a list of customer records and returns an index
by account id. Discard incomplete rows. If several records share a key, keep the most
recent update and preserve its original data. Explain the computational complexity.
Start with a small example containing a duplicate account and a missing timestamp.

A dictionary is a useful starting point. We can update the entry in a single pass
while checking whether the timestamp is newer than the one in the current record.

def build_index(records):
    result = {}
    for item in records:
        key = item.get("id")
        ts = item.get("updated_at")
        if key is None or ts is None:
            continue
        if key not in result or result[key]["updated_at"] < ts:
            result[key] = item
    return result

The loop visits each row once. For a well-distributed hash function, expected time
is linear in the input size and space is linear in the number of distinct accounts.
"""


def make(tokenizer, count):
    enc = Tokenizer.from_file(str(tokenizer)).encode(TEXT, add_special_tokens=False).ids
    if not enc or not 2 <= count <= 4096:
        raise ValueError("Invalid token count or tokenizer")
    return (enc * ((count + len(enc) - 1) // len(enc)))[:count]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=192)
    args = parser.parse_args()
    data = (" ".join(map(str, make(args.tokenizer, args.count))) + "\n").encode()
    args.output.write_bytes(data)
    print(hashlib.sha256(data).hexdigest())

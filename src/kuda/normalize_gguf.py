"""Copy a dense Qwen GGUF, trimming singleton tensor dimensions for vLLM.

Some llama.cpp writers emit four dimensions even for vectors. Older
vLLM loaders interpret [1,1,vocab,bytes] as a batch of embedding tables.
This tool changes the directory ranks only. It never requantizes weights.
"""

import argparse
import hashlib
import os
import struct
import tempfile
from pathlib import Path

from kuda._index import ModelReader


def _payload(path, offset, out=None):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        src.seek(offset)
        while block := src.read(8 << 20):
            digest.update(block)
            if out is not None:
                out.write(block)
    return digest.hexdigest()


def normalize(source, dest):
    if dest.exists():
        raise FileExistsError(dest)
    data = ModelReader(str(source))
    if (
        data.byte_order != "I"
        or not data.tensors
        or data.fields["general.architecture"].contents() not in ("qwen2", "qwen3")
    ):
        raise ValueError("Expected a little-endian dense Qwen2 or Qwen3 GGUF")
    alignment = int(data.alignment)
    if alignment < 1 or alignment > 65536 or alignment & (alignment - 1):
        raise ValueError("Invalid GGUF alignment")
    changed = 0
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        path = Path(temp) / "model.gguf"
        with path.open("xb") as out:
            out.write(memoryview(data.data)[: int(data.tensors[0].field.offset)])
            for tensor in data.tensors:
                size, name, _, dims, kind, offset = tensor.field.parts
                shape = list(map(int, dims))
                if not 1 <= len(shape) <= 4 or any(x != 1 for x in shape[2:]):
                    raise ValueError(f"Unexpected tensor rank for {tensor.name}")
                while len(shape) > 1 and shape[-1] == 1:
                    shape.pop()
                changed += int(len(shape) != len(dims))
                out.write(size.tobytes() + name.tobytes())
                out.write(struct.pack("<I" + "Q" * len(shape), len(shape), *shape))
                out.write(kind.tobytes() + offset.tobytes())
            out.write(bytes(-out.tell() % alignment))
            sha = _payload(source, int(data.data_offset), out)
        verify = ModelReader(str(path))

        def signature(reader):
            return [
                (t.name, t.tensor_type, t.data_offset - reader.data_offset, t.n_bytes)
                for t in reader.tensors
            ]

        if signature(data) != signature(verify) or sha != _payload(path, int(verify.data_offset)):
            raise ValueError("GGUF payload verification failed")
        os.link(path, dest)
    return changed, sha


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    count, sha = normalize(args.source, args.dest)
    print(f"Changed {count} ranks. Verified tensor payload SHA-256 {sha}")

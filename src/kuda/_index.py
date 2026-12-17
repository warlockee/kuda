"""Read model metadata without creating Python objects for unused tokenizer arrays.

KUDA takes a separate tokenizer.json for Qwen text input. Let gguf-py parse
all architecture fields, the tensor directory, alignment and the tensor
views. Skip only flat tokenizer arrays known to be irrelevant to the CUDA
decoder. This adapter targets gguf-py 0.19.0 and the pinned llama.cpp tree.
"""

import sys
from struct import Struct

import gguf

_SKIP = frozenset(
    {
        b"tokenizer.ggml.tokens",
        b"tokenizer.ggml.merges",
        b"tokenizer.ggml.scores",
        b"tokenizer.ggml.token_type",
    }
)
# Bound reads even when the installed gguf-py predates its own length checks.
_MAX = 1 << 30
_U64 = Struct("<Q")
_HEADER = Struct("<IIQ")
_TYPE = gguf.GGUFValueType


def _end(data, start, length):
    if length > _MAX or start + length > len(data):
        raise ValueError("Oversized or truncated GGUF tokenizer field")
    return start + length


def _array_end(data, pos):
    """Return the first byte after a flat tokenizer array, or None for other types."""
    if pos + _HEADER.size > len(data):
        return None
    kind, element, count = _HEADER.unpack_from(data, pos)
    if kind != _TYPE.ARRAY:
        return None
    if count > _MAX:
        raise ValueError("Oversized GGUF tokenizer array")
    pos += _HEADER.size
    if element in (_TYPE.INT32, _TYPE.UINT32, _TYPE.FLOAT32):
        return _end(data, pos, count * 4)
    if element != _TYPE.STRING:
        return None
    if count > (len(data) - pos) // _U64.size:
        raise ValueError("Truncated GGUF tokenizer string table")
    for _ in range(count):
        if pos + _U64.size > len(data):
            raise ValueError("Truncated GGUF tokenizer string length")
        size = _U64.unpack_from(data, pos)[0]
        pos = _end(data, pos + _U64.size, size)
    return pos


class ModelReader(gguf.GGUFReader):
    """Model-only reader. Use gguf.GGUFReader directly for tokenizer metadata."""

    def _build_fields(self, offs, count):
        if self.byte_order != "I" or sys.byteorder != "little":
            return super()._build_fields(offs, count)
        buf = memoryview(self.data)
        seen = set()
        for _ in range(count):
            pos = int(offs)
            if pos < 0 or pos + _U64.size > len(buf):
                raise ValueError("Truncated GGUF key")
            length = _U64.unpack_from(buf, pos)[0]
            start = pos + _U64.size
            end = _end(buf, start, length)
            if length <= 32 and (key := bytes(buf[start:end])) in _SKIP:
                if key in seen:
                    raise ValueError("Duplicate GGUF tokenizer field")
                seen.add(key)
                nxt = _array_end(buf, end)
                if nxt is not None:
                    offs = nxt
                    continue
            offs = super()._build_fields(offs, 1)
        return offs

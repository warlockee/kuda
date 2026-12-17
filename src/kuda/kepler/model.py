"""Single-request, FP32-accumulating decoder for dense local GGUFs."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from operator import index

import numpy as np

from .._index import ModelReader
from . import FORMATS


@dataclass(frozen=True)
class Matrix:
    data: int
    kind: int
    rows: int
    cols: int


def _positive(x, limit, label):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or not 1 <= x <= limit:
        raise ValueError(f"Expected {label} in 1..{limit}, found {x!r}")
    return int(x)


def _shape(t, rank):
    dims = tuple(map(int, t.shape))
    if not rank <= len(dims) <= 4 or any(x != 1 for x in dims[rank:]):
        raise ValueError(f"Invalid shape for {t.name}")
    return dims[:rank]


class Model:
    """Read shape and storage requirements before opening a CUDA context."""

    def __init__(self, path):
        self.reader = r = ModelReader(str(path))
        if r.byte_order != "I" or sys.byteorder != "little":
            raise ValueError("Little-endian GGUF required")
        tensors = {t.name: t for t in r.tensors}
        self.matrices = {}
        self.vectors = {}

        def get(key, default=None):
            return r.fields[key].contents() if key in r.fields else default

        family = self.family = get("general.architecture")
        if family not in ("qwen2", "qwen3", "llama"):
            raise ValueError(f"Unsupported architecture {family!r}")

        def field(key, default=None):
            return get(f"{family}.{key}", default)

        if (
            field("attention.sliding_window", 0)
            or field("expert_count", 0)
            or field("rope.scaling.type", "none") not in ("", "none")
            or field("rope.scaling.factor", 1) != 1
            or field("rope.scale_linear", 1) != 1
            or get("split.count", 1) != 1
            or "rope_freqs.weight" in tensors
        ):
            raise ValueError(
                "Need a dense, single-file model without sliding windows or RoPE scaling"
            )
        self.context = _positive(field("context_length"), 1 << 30, "context")
        w = self.width = _positive(field("embedding_length"), 1 << 20, "width")
        f = self.ffn = _positive(field("feed_forward_length"), 1 << 20, "feed forward width")
        self.layers = _positive(field("block_count"), 1024, "layers")
        h = self.heads = _positive(field("attention.head_count"), 4096, "query heads")
        g = self.groups = _positive(field("attention.head_count_kv", h), h, "KV heads")
        if h % g or (w % h and field("attention.key_length") is None):
            raise ValueError("Invalid grouped-query dimensions")
        d = self.dim = _positive(field("attention.key_length", w // h), 128, "head dimension")
        self.theta = float(field("rope.freq_base", 10000))
        self.eps = float(field("attention.layer_norm_rms_epsilon", 1e-6))
        if (
            d % 2
            or field("rope.dimension_count", d) != d
            or field("attention.value_length", d) != d
        ):
            raise ValueError("Expected equal key, value and full even rotary dimensions")
        if not (1 <= self.theta <= 1e30 and 1e-30 <= self.eps <= 1):
            raise ValueError("Invalid rotary base or RMS epsilon")
        for name in (
            "attention.scale",
            "embedding_scale",
            "residual_scale",
            "logit_scale",
            "attention.output_scale",
            "attention.logit_softcap",
            "final_logit_softcap",
        ):
            if field(name) is not None:
                raise ValueError(f"Unsupported custom {name}")

        def tensor(name):
            if name not in tensors:
                raise ValueError(f"Missing GGUF tensor {name}")
            return tensors[name]

        def matrix(name, rows, cols):
            t = tensor(name)
            fmt = t.tensor_type.name
            if fmt not in FORMATS:
                raise ValueError(f"Unsupported GGUF weight {name} ({fmt})")
            code, group, size = FORMATS[fmt]
            if (
                _shape(t, 2) != (cols, rows)
                or int(t.tensor_type) != code
                or cols % group
                or t.data.nbytes != rows * (cols // group) * size
                or not t.data.flags.c_contiguous
            ):
                raise ValueError(f"Invalid shape or block layout for {name}")
            self.matrices[name] = t

        def vector(name, length):
            t = tensor(name)
            if _shape(t, 1) != (length,) or t.tensor_type.name not in ("F32", "F16", "BF16"):
                raise ValueError(f"Expected floating vector {name} of length {length}")
            self.vectors[name] = t

        emb = tensor("token_embd.weight")
        self.vocab = _positive(_shape(emb, 2)[1], 1 << 24, "vocabulary")
        matrix("token_embd.weight", self.vocab, w)
        if "output.weight" in tensors:
            matrix("output.weight", self.vocab, w)
        vector("output_norm.weight", w)
        for i in range(self.layers):
            p = f"blk.{i}."
            vector(p + "attn_norm.weight", w)
            vector(p + "ffn_norm.weight", w)
            for name, rows, cols in (
                ("attn_q", h * d, w),
                ("attn_k", g * d, w),
                ("attn_v", g * d, w),
                ("attn_output", w, h * d),
                ("ffn_gate", f, w),
                ("ffn_up", f, w),
                ("ffn_down", w, f),
            ):
                matrix(p + name + ".weight", rows, cols)
                if p + name + ".bias" in tensors:
                    vector(p + name + ".bias", rows)
            if family == "qwen3":
                vector(p + "attn_q_norm.weight", d)
                vector(p + "attn_k_norm.weight", d)
        if "output.bias" in tensors:
            vector("output.bias", self.vocab)
        unknown = set(tensors) - self.matrices.keys() - self.vectors.keys()
        if unknown:
            raise ValueError(f"Unsupported extra tensor {min(unknown)}")
        self.weight_bytes = sum(t.data.nbytes for t in self.matrices.values()) + sum(
            4 * int(t.shape[0]) for t in self.vectors.values()
        )
        self.scratch = {
            "x": w,
            "norm": w,
            "q": h * d,
            "k": g * d,
            "v": g * d,
            "attn": h * d,
            "gate": f,
            "up": f,
            "logits": self.vocab,
        }

    def required_bytes(self, capacity):
        """Buffer payload only, excluding CUDA context and allocator overhead."""
        capacity = _positive(capacity, min(self.context, 1 << 24), "capacity")
        cache = 2 * self.layers * self.groups * self.dim * capacity
        return self.weight_bytes + 4 * (cache + sum(self.scratch.values()))

    def session(self, device, capacity):
        return Session(self, device, capacity)


class Session:
    """Single sequence. Reuse with reset(). Keep the Device alive for the session."""

    def __init__(self, model, device, capacity):
        self.model, self.device = model, device
        required = model.required_bytes(capacity)
        self.capacity = int(capacity)
        available = device.free_memory()
        if required > available:
            raise MemoryError(f"Need at least {required} free bytes, have {available}")
        self.weights = {
            name: Matrix(
                device.upload(t.data),
                FORMATS[t.tensor_type.name][0],
                int(t.shape[1]),
                int(t.shape[0]),
            )
            for name, t in model.matrices.items()
        }
        self.vectors = {}
        for name, t in model.vectors.items():
            if t.tensor_type.name == "BF16":
                values = (t.data.view(np.uint16).reshape(-1).astype(np.uint32) << 16).view(
                    np.float32
                )
            else:
                values = np.ascontiguousarray(t.data, dtype=np.float32)
            if values.size != int(t.shape[0]) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name}")
            self.vectors[name] = device.upload(values)
        self.buffers = {name: device.empty(4 * size) for name, size in model.scratch.items()}
        cache = self.capacity * model.groups * model.dim * 4
        self.kv = [(device.empty(cache), device.empty(cache)) for _ in range(model.layers)]
        self.reset()

    def reset(self):
        self.position = 0
        self._last_hidden = None

    def _project(self, name, x, out, residual=False):
        weight_name = name + ".weight"
        if name == "output" and weight_name not in self.weights:
            weight_name = "token_embd.weight"
        a = self.weights[weight_name]
        self.device._launch(
            "kp_gemv",
            a.rows,
            a.data,
            x,
            self.vectors.get(name + ".bias", 0),
            out,
            a.kind,
            a.rows,
            a.cols,
            int(residual),
        )

    def _rms(self, name, x, out, rows, width):
        self.device._launch(
            "kp_rms", rows, x, self.vectors[name + ".weight"], out, rows, width, self.model.eps
        )

    def _gather(self, token):
        token = index(token)
        if not 0 <= token < self.model.vocab:
            raise ValueError("Token outside model vocabulary")
        emb = self.weights["token_embd.weight"]
        w = self.model.width
        self.device._launch("kp_gather", w, emb.data, self.buffers["x"], emb.kind, token, w)

    def embedding(self, token):
        """Read a single token's embedding without advancing the KV cache."""
        self._gather(token)
        return self.device.read(self.buffers["x"], self.model.width)

    def _normalized(self):
        b = self.buffers
        self._rms("output_norm", b["x"], b["norm"], 1, self.model.width)
        return b["norm"]

    def _logits(self, hidden):
        out = self.buffers["logits"]
        self._project("output", hidden, out)
        scores = self.device.read(out, self.model.vocab)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite Kepler logits")
        return scores

    def step_hidden(self, token):
        """Return the final normalized hidden row for a host-managed sampler."""
        self.step(token, logits=False)
        row = self.device.read(self._normalized(), self.model.width)
        # vLLM selects the last prompt row and every decode row. Retain an
        # immutable copy so caller mutations can never reuse stale GPU data.
        self._last_hidden = row.tobytes()
        return row

    def project_hidden(self, hidden):
        """Project a selected host row without mutating the KV cache."""
        x = np.ascontiguousarray(hidden, dtype=np.float32)
        if x.shape != (self.model.width,) or not np.isfinite(x).all():
            raise ValueError("Expected one finite hidden row")
        if self._last_hidden is not None and x.tobytes() == self._last_hidden:
            return self._logits(self.buffers["norm"])
        addr = self.device.upload(x)
        try:
            return self._logits(addr)
        finally:
            self.device._release(addr)

    def step(self, token, *, logits=True):
        c, b, run = self.model, self.buffers, self.device._launch
        if self.position >= self.capacity:
            raise ValueError("KV capacity exceeded")
        self._last_hidden = None
        self._gather(token)
        w, h, g, d = c.width, c.heads, c.groups, c.dim
        x, norm = b["x"], b["norm"]
        for i, (keys, values) in enumerate(self.kv):
            p = f"blk.{i}."
            self._rms(p + "attn_norm", x, norm, 1, w)
            for name in ("q", "k", "v"):
                self._project(p + "attn_" + name, norm, b[name])
            if c.family == "qwen3":
                self._rms(p + "attn_q_norm", b["q"], b["q"], h, d)
                self._rms(p + "attn_k_norm", b["k"], b["k"], g, d)
            run(
                "kp_rope",
                (h + g) * d // 2,
                b["q"],
                b["k"],
                b["v"],
                keys,
                values,
                self.position,
                h,
                g,
                d,
                c.theta,
                int(c.family == "llama"),
            )
            run(
                "kp_attention",
                h,
                b["q"],
                keys,
                values,
                0,
                b["attn"],
                0,
                1,
                self.position + 1,
                h,
                g,
                d,
                1,
                1,
                1 / math.sqrt(d),
            )
            self._project(p + "attn_output", b["attn"], x, True)
            self._rms(p + "ffn_norm", x, norm, 1, w)
            self._project(p + "ffn_gate", norm, b["gate"])
            self._project(p + "ffn_up", norm, b["up"])
            run("kp_swiglu", c.ffn, b["gate"], b["up"], c.ffn)
            self._project(p + "ffn_down", b["gate"], x, True)
        self.position += 1
        if logits:
            return self._logits(self._normalized())

    def generate(self, tokens, max_new_tokens, stop=()):
        tokens = [index(t) for t in tokens]
        count = _positive(max_new_tokens, self.capacity, "new tokens")
        if not tokens or len(tokens) + count - 1 > self.capacity:
            raise ValueError("Empty prompt or request exceeds capacity")
        if any(not 0 <= t < self.model.vocab for t in tokens):
            raise ValueError("Token outside model vocabulary")
        self.reset()
        for t in tokens[:-1]:
            self.step(t, logits=False)
        token = tokens[-1]
        result = []
        for _ in range(count):
            token = int(self.step(token).argmax())
            if token in stop:
                break
            result.append(token)
        return result

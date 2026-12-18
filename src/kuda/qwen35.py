"""Text-only Qwen3.5 GGUF inference. The two supported layouts are deliberately narrow.

Each session owns one recurrent state, a short convolution history, and a KV
cache only for full attention. Call prefill for every independent request.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from ._driver import launch, preload
from .fusion import rms_norm, rotary_table, swiglu
from .gguf import Weights
from .quant import PackedWeight, concatenate


@dataclass(frozen=True)
class Layout:
    width: int
    layers: int
    ff: int
    heads: int
    kv: int
    groups: int
    values: int
    eps: float = 1e-6
    theta: float = 10_000_000.0

    @classmethod
    def read(cls, field):
        if field("general.architecture") != "qwen35":
            raise ValueError("Expected a dense qwen35 GGUF")
        name = "qwen35."
        required = {
            "attention.key_length": 256,
            "attention.value_length": 256,
            "ssm.state_size": 128,
            "ssm.conv_kernel": 4,
            "full_attention_interval": 4,
            "rope.dimension_count": 64,
            "rope.freq_base": 10_000_000.0,
        }
        for key, expected in required.items():
            if field(name + key) != expected:
                raise ValueError(f"Unsupported Qwen3.5 field {key}")
        if field(name + "rope.scaling.type") not in (None, "none"):
            raise ValueError("Scaled rotary positions require a different decoder")
        keys = (
            "embedding_length",
            "block_count",
            "feed_forward_length",
            "attention.head_count",
            "attention.head_count_kv",
            "ssm.group_count",
            "ssm.time_step_rank",
        )
        shape = tuple(field(name + key) for key in keys)
        if not all(isinstance(x, int) for x in shape) or shape not in (
            (1024, 24, 3584, 8, 2, 16, 16),
            (4096, 32, 12288, 16, 4, 16, 32),
        ):
            raise ValueError(f"Unsupported Qwen3.5 geometry {shape}")
        cfg = cls(*shape)
        if field(name + "ssm.inner_size") != cfg.values * 128:
            raise ValueError("Inconsistent value head count")
        eps = float(field(name + "attention.layer_norm_rms_epsilon", 0))
        if not math.isclose(eps, cfg.eps, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Unsupported normalization epsilon")
        context = field(name + "context_length")
        if type(context) is not int or context < 4096:
            raise ValueError("Expected a context of at least 4096 tokens")
        if field(name + "nextn_predict_layers", 0):
            raise ValueError("Checkpoints with multi-token prediction layers are unsupported")
        return cfg

    @property
    def channels(self):
        return (2 * self.groups + self.values) * 128


def _project(weight, x, adaptive):
    if (
        adaptive
        and 5 <= x.size(0) <= 32
        and isinstance(weight, PackedWeight)
        and weight.format in (42, 52, 62)
        and weight.k % 128 == 0
        and weight.n % 64 == 0
        and weight.n >= 1024
    ):
        return _short_prompt(weight, x)
    # Avoid re-reading and unpacking a matrix once per 128-row tile on
    # long prompts. A single FP16 matrix is materialized, never the model.
    if adaptive and x.size(0) >= 192 and weight.n >= 256:
        return torch.nn.functional.linear(x, weight.dequantize())
    return weight(x)


def _short_prompt(weight, x):
    """Four-warp WMMA tiles. Partition K only when output tiles leave SMs idle."""
    n, k, m = weight.n, weight.k, x.size(0)
    tile = 32 if n >= 16384 and weight.format == 42 else 64
    groups = n // tile
    count = 1
    while groups * count < 256 and count < 16 and count * 256 <= k:
        count *= 2
    tmp = torch.empty((count, m, n), device=x.device, dtype=torch.float32) if count > 1 else None
    y = x.new_empty((m, n))
    launch(
        "hybrid_mm",
        f"hybrid_mm_{weight.format}_{tile}",
        (groups, 1, count),
        128,
        (weight.codes, weight.scales, x, y, tmp, m, n, k),
    )
    if tmp is not None:
        launch("prefill", "merge_mm", (m * n + 255) // 256, 256, (tmp, None, y, m, n, count))
    return y


@dataclass
class Recurrent:
    qkv: PackedWeight
    gate: PackedWeight
    beta_alpha: PackedWeight
    conv: torch.Tensor
    dt: torch.Tensor
    decay: torch.Tensor
    norm: torch.Tensor
    output: PackedWeight

    def __call__(self, x, cache, cs, pos, cfg, adaptive=False, offset=0, project=_project):
        history, state = cache
        n, nk, nv = x.shape[0], cfg.groups, cfg.values
        qkv = project(self.qkv, x, adaptive)
        ba = self.beta_alpha(x)
        gate = project(self.gate, x, adaptive)
        if offset:
            # A multi-token extension must never read history concurrently
            # with the CTA writing the final history. Copy three input rows.
            qkv = torch.cat((history, qkv))
        conv = torch.empty_like(qkv, dtype=torch.float32)
        reset = int(pos is None)
        length = qkv.size(0)
        launch(
            "hybrid",
            "hybrid_conv",
            (nk * 2 + nv, length, 1),
            128,
            (qkv, self.conv, history, conv, length, nk, nv, int(reset or offset > 0)),
        )
        if offset:
            conv = conv[3:]
        out = torch.empty_like(gate, dtype=torch.float32)
        launch(
            "hybrid",
            "hybrid_delta",
            nv * 32,
            128,
            (conv, ba, self.dt, self.decay, state, out, n, nk, nv, reset),
        )
        y = torch.empty_like(gate)
        launch("hybrid", "hybrid_norm", n * nv, 128, (out, self.norm, gate, y, cfg.eps))
        return project(self.output, y, adaptive)


@dataclass
class Full:
    qgk: PackedWeight
    v: PackedWeight
    qw: torch.Tensor
    kw: torch.Tensor
    output: PackedWeight

    def __call__(self, x, cache, cs, pos, cfg, adaptive=False, offset=0, project=_project):
        kc, vc = cache
        n, h, kv, cap = x.shape[0], cfg.heads, cfg.kv, kc.size(1)
        qgk = project(self.qgk, x, adaptive)
        q = x.new_empty((n, h * 256))
        value = project(self.v, x, adaptive)
        # Offset the table and the base addresses, preserving the physical
        # stride between KV heads. The attention kernel sees the full cache.
        if offset:
            table = cs[offset:]
            keys = kc.view(-1)[offset * 256 :]
            values = vc.view(-1)[offset * 256 :]
            position = None
        else:
            table, keys, values, position = cs, kc, vc, pos
        launch(
            "hybrid",
            "hybrid_rope",
            (h + kv, n, 1),
            256,
            (qgk, value, self.qw, self.kw, table, position, q, keys, values, h, kv, cap, cfg.eps),
        )
        y = torch.empty_like(q)
        if adaptive:
            parts = 1 if n > 1 else (16 if cap > 512 else 8)
            scratch = (
                torch.empty((h, parts, 264), device=x.device, dtype=torch.float32)
                if parts > 1
                else None
            )
            launch(
                "hybrid_split",
                "hybrid_parts",
                (h, n, parts),
                256,
                (q, qgk, kc, vc, pos, y, scratch, h, kv, cap),
            )
            if parts > 1:
                launch("hybrid_split", "hybrid_combine", h, 256, (scratch, qgk, y, h, kv, parts))
        else:
            launch("hybrid", "hybrid_attend", (h, n, 1), 256, (q, qgk, kc, vc, pos, y, h, kv, cap))
        return project(self.output, y, adaptive)


@dataclass
class Layer:
    scale: torch.Tensor
    attention: Recurrent | Full
    post: torch.Tensor
    gate_up: PackedWeight
    down: PackedWeight


class Qwen35:
    """Load trusted, local, single-file GGUF. Preserve codes, scales and zero points."""

    @torch.inference_mode()
    def __init__(self, path, device="cuda:0"):
        source = Weights(Path(path), device)
        cfg = self.cfg = Layout.read(source.field)
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Qwen3.5 requires a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        preload(self.device, ("quant", "fusion", "gguf", "prefill", "hybrid"))
        self.vocab = 248320
        prefix = ""

        def get(key):
            name = prefix + key
            if name not in source:
                raise ValueError(f"Missing tensor {name}")
            return source[name]

        def weight(key, n, k):
            w = get(key + ".weight")
            if not isinstance(w, PackedWeight) or (w.n, w.k) != (n, k):
                raise ValueError(f"Expected packed {prefix}{key} with shape {(n, k)}")
            return w

        def dense(key, *shape):
            w = get(key)
            if not isinstance(w, torch.Tensor) or tuple(w.shape) != shape:
                raise ValueError(f"Expected {prefix}{key} with shape {shape}")
            return w.float().contiguous()

        d, nv = cfg.width, cfg.values
        self.embedding = weight("token_embd", self.vocab, d)
        self.output = (
            weight("output", self.vocab, d) if "output.weight" in source else self.embedding
        )
        self.norm = dense("output_norm.weight", d)
        self.layers = []
        for index in range(cfg.layers):
            prefix = f"blk.{index}."
            if (index + 1) % 4:
                attn = Recurrent(
                    weight("attn_qkv", cfg.channels, d),
                    weight("attn_gate", nv * 128, d),
                    concatenate(weight("ssm_beta", nv, d), weight("ssm_alpha", nv, d)),
                    dense("ssm_conv1d.weight", cfg.channels, 4),
                    dense("ssm_dt.bias", nv),
                    dense("ssm_a", nv),
                    dense("ssm_norm.weight", 128),
                    weight("ssm_out", d, nv * 128),
                )
            else:
                attn = Full(
                    concatenate(
                        weight("attn_q", 512 * cfg.heads, d), weight("attn_k", 256 * cfg.kv, d)
                    ),
                    weight("attn_v", 256 * cfg.kv, d),
                    dense("attn_q_norm.weight", 256),
                    dense("attn_k_norm.weight", 256),
                    weight("attn_output", d, 256 * cfg.heads),
                )
            self.layers.append(
                Layer(
                    dense("attn_norm.weight", d),
                    attn,
                    dense("post_attention_norm.weight", d),
                    concatenate(weight("ffn_gate", cfg.ff, d), weight("ffn_up", cfg.ff, d)),
                    weight("ffn_down", d, cfg.ff),
                )
            )

    def session(self, capacity=512, *, graph=True, adaptive=False):
        """Opt in to partitioned attention, long-prompt GEMM and prefix reuse."""
        return Session(self, capacity, graph, adaptive)


class Session:
    """One batch-one sequence. Methods return last-position logits on the GPU."""

    @torch.inference_mode()
    def __init__(self, model, capacity, graph, adaptive=False):
        if type(capacity) is not int or not 1 <= capacity <= 4096:
            raise ValueError("Choose a capacity from 1 to 4096 including the generated tokens")
        self.model = model
        self.device, self.capacity = model.device, capacity
        self.adaptive = adaptive
        self._prefix = None
        if adaptive:
            preload(self.device, ("hybrid_split", "hybrid_mm"))
        self.length = 0
        cfg = model.cfg
        self.cs = rotary_table(capacity, 64, cfg.theta, self.device)
        self.caches = []
        for layer in model.layers:
            if isinstance(layer.attention, Recurrent):
                history = torch.zeros(3, cfg.channels, dtype=torch.float16, device=self.device)
                state = torch.zeros(cfg.values, 128, 128, dtype=torch.float32, device=self.device)
                self.caches.append((history, state))
            else:
                self.caches.append(
                    tuple(
                        torch.empty(cfg.kv, capacity, 256, device=self.device, dtype=torch.float16)
                        for _ in range(2)
                    )
                )
        self.position = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.token = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.graph = None
        if graph:
            self._capture()

    def _run(self, tokens, pos, offset=0, *, select=None, output=None, project=_project):
        x = self.model.embedding.gather(tokens)
        eps = self.model.cfg.eps
        for layer, cache in zip(self.model.layers, self.caches):
            y = layer.attention(
                rms_norm(x, layer.scale, eps),
                cache,
                self.cs,
                pos,
                self.model.cfg,
                self.adaptive,
                offset,
                project,
            )
            z, x = rms_norm(y, layer.post, eps, residual=x)
            gate = project(layer.gate_up, z, self.adaptive)
            x = x + project(layer.down, swiglu(gate), self.adaptive)
        hidden = x[-1:] if select is None else x.index_select(0, select)
        head = self.model.output if output is None else output
        return head(rms_norm(hidden, self.model.norm, eps))[0]

    def _capture(self):
        # Warm up before the very first prompt. Capturing on the first actual
        # decode would replay the Gated DeltaNet update more than once.
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self._run(self.token, self.position)
                self._run(self.token, self.position)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.borrowed = self._run(self.token, self.position)
            self.graph = graph

    @torch.inference_mode()
    def prefill(self, tokens):
        """Discard previous state. Accept a nonempty, unpadded 1-D tensor of token IDs."""
        if (
            not isinstance(tokens, torch.Tensor)
            or tokens.ndim != 1
            or not 1 <= tokens.numel() <= self.capacity
            or tokens.dtype not in (torch.int32, torch.int64)
            or tokens.device != self.device
        ):
            raise ValueError("Expected a 1-D CUDA integer prompt within session capacity")
        self.length = 0
        self._prefix = None
        out = self._run(tokens, None)
        self.length = tokens.numel()
        return out

    @torch.inference_mode()
    def save_prefix(self):
        """Save one in-session prefix. A fresh prefill discards this checkpoint."""
        if not self.adaptive or not 0 < self.length < self.capacity:
            raise ValueError("Prefill an adaptive session and reserve space for a suffix")
        # Only the recurrent layers overwrite prior data. The KV prefix is
        # immutable until the next full prefill on this session.
        tensors = [
            t
            for layer, cache in zip(self.model.layers, self.caches)
            if isinstance(layer.attention, Recurrent)
            for t in cache
        ]
        self._prefix = self.length, [(t, t.clone()) for t in tensors]

    @torch.inference_mode()
    def from_prefix(self, suffix):
        """Restore the saved state and evaluate one independent token suffix.

        The caller must verify that the full tokenization starts with exactly
        the cached IDs. Never share a mutable session between concurrent users.
        """
        if self._prefix is None:
            raise ValueError("No saved prefix for this session")
        start, states = self._prefix
        if (
            not isinstance(suffix, torch.Tensor)
            or suffix.ndim != 1
            or suffix.device != self.device
            or suffix.dtype not in (torch.int32, torch.int64)
            or not 0 < suffix.numel() <= self.capacity - start
        ):
            raise ValueError("Expected a nonempty CUDA suffix within session capacity")
        self.length = 0
        self._restore(start, states)
        out = self._run(suffix, self.position, start)
        self.length = start + suffix.numel()
        return out

    def _restore(self, start, states):
        for dest, original in states:
            dest.copy_(original)
        self.position.fill_(start)

    @torch.inference_mode()
    def step(self, token, *, copy=True):
        if not 0 < self.length < self.capacity:
            raise ValueError("Prefill a prompt first and keep the request within capacity")
        if type(token) is int and 0 <= token < self.model.vocab:
            self.token.fill_(token)
        elif (
            isinstance(token, torch.Tensor)
            and token.device == self.device
            and token.dtype in (torch.int32, torch.int64)
            and token.numel() == 1
        ):
            value = token.reshape(1)
            if value.dtype == torch.int64:
                value = value.clamp(-1, self.model.vocab)
            self.token.copy_(value)
        else:
            raise ValueError("Expected one token ID")
        self.position.fill_(self.length)
        if self.graph is not None:
            self.graph.replay()
            out = self.borrowed.clone() if copy else self.borrowed
        else:
            out = self._run(self.token, self.position)
        self.length += 1
        return out


def encode(tokenizer, prompt):
    """One plain user message with thinking disabled. No system or tool messages."""
    if not prompt.strip() or "<|" in prompt:
        raise ValueError("Provide plain text without control tokens")
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tokenizer.encode(text, add_special_tokens=False).ids


def answer(session, tokenizer, prompt, *, max_new_tokens=64):
    """Generate independently from the last request, with a caller-supplied budget."""
    ids = encode(tokenizer, prompt)
    if (
        type(max_new_tokens) is not int
        or max_new_tokens < 1
        or len(ids) + max_new_tokens > session.capacity
    ):
        raise ValueError("Allow room for the prompt and output tokens within the session")
    logits = session.prefill(torch.tensor(ids, device=session.device, dtype=torch.int32))
    result = []
    for i in range(max_new_tokens):
        if not logits.isfinite().all().item():
            raise ArithmeticError("Non-finite Qwen3.5 logits")
        token = logits.argmax().item()
        if token in (248046, 248044):
            break
        result.append(token)
        if i + 1 < max_new_tokens:
            logits = session.step(token, copy=False)
    return tokenizer.decode(result).strip()


def main():
    import argparse
    import sys

    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt")
    mode.add_argument("--interactive", action="store_true", help="One independent prompt per line")
    mode.add_argument("--router", action="store_true", help="Classify one support request per line")
    parser.add_argument(
        "--capacity", type=int, default=2048, help="Interactive generation capacity"
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Split decode attention and use temporary FP16 matrices on long prompts",
    )
    parser.add_argument(
        "--tiled",
        action="store_true",
        help="9B router with extra Q4_K copies and 32/48/64-token graphs",
    )
    args = parser.parse_args()
    if args.tiled and (not args.router or args.no_graph):
        parser.error("Use --tiled with --router and CUDA graphs")
    path = args.tokenizer
    tok = Tokenizer.from_file(str(path / "tokenizer.json" if path.is_dir() else path))
    stops = {tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    if stops != {248046, 248044} or tok.token_to_id("<|im_end|>") != 248046:
        parser.error("Use the Qwen3.5 tokenizer matched to this model")
    if args.prompt is not None:
        args.capacity = len(encode(tok, args.prompt)) + args.max_new_tokens
    if not args.router and not 1 <= args.max_new_tokens < args.capacity <= 4096:
        parser.error("Use a positive token budget and stay within 4096 tokens")
    model = Qwen35(args.model, args.device)
    if args.router:
        from .routing import LABELS, Qwen35Router

        router = Qwen35Router(
            model, tok, graph_tokens=0 if args.no_graph or args.tiled else 32, tiled=args.tiled
        )

        def respond(text):
            label, scores = router(text)
            return label + "    " + "  ".join(f"{name} {v:.4f}" for name, v in zip(LABELS, scores))
    else:
        session = model.session(args.capacity, graph=not args.no_graph, adaptive=args.adaptive)

        def respond(text):
            return answer(session, tok, text, max_new_tokens=args.max_new_tokens)

    if args.prompt is not None:
        print(respond(args.prompt))
        return
    terminal = sys.stdin.isatty()
    if terminal:
        print(
            "Three-way ticket routing" if args.router else "Independent text generation",
            "· one request per line · /quit to exit",
            flush=True,
        )
    while True:
        try:
            text = input("> " if terminal else "").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if not text:
            continue
        try:
            print(respond(text), flush=True)
        except ValueError as exc:
            if not terminal:
                raise
            print(str(exc), file=sys.stderr)


if __name__ == "__main__":
    main()

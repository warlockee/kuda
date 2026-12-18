"""Greedy, single-clip Whisper inference with a fixed KV cache on Volta."""

import torch

from ._arch import SUPPORTED
from ._driver import capability
from ._replay import Replay
from .attention import DIMS, decode_attention
from .sdpa import sdpa_kernel


class WhisperSession:
    """FP16 Transformers Whisper, batch 1, no timestamps, explicit language.

    The encoder runs through PyTorch SDPA with KUDA dispatch. Audio keys
    and values are projected once. The same decoder graph is replayed for
    each prefix and output token. Do not share a session across threads or
    change its model after capture.
    """

    @torch.inference_mode()
    def __init__(self, model, language="en", *, graph=True, fa3=False):
        c = model.config
        g = model.generation_config
        if (
            model.training
            or c.model_type != "whisper"
            or c._attn_implementation != "sdpa"
            or model.dtype != torch.float16
            or model.device.type != "cuda"
            or capability(model.device) not in SUPPORTED
        ):
            raise ValueError(
                "Use WhisperForConditionalGeneration in eval, FP16 and SDPA mode on a KUDA target"
            )
        if not g.is_multilingual or f"<|{language}|>" not in g.lang_to_id or c.scale_embedding:
            raise ValueError("Expected multilingual Whisper and a supported language code")
        self.model = model
        self.fa3 = fa3
        self.device = model.device
        self.heads = c.decoder_attention_heads
        self.dim = c.d_model // self.heads
        if self.dim not in DIMS or c.d_model // c.encoder_attention_heads not in DIMS:
            raise ValueError("Unsupported head dimension")
        self.capacity = c.max_target_positions
        self.pframes = c.max_source_positions
        self.mels = (1, c.num_mel_bins, 2 * self.pframes)
        self.eos = g.eos_token_id
        self.no_time = g.no_timestamps_token_id
        prompt = [
            g.decoder_start_token_id,
            g.lang_to_id[f"<|{language}|>"],
            g.task_to_id["transcribe"],
            self.no_time,
        ]

        def ids(seq):
            return torch.tensor(seq, dtype=torch.long, device=self.device)

        self.start = ids(prompt)
        self.blocked = ids(g.suppress_tokens or [])
        self.first = ids(g.begin_suppress_tokens or [])
        self.pos = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.audio_end = torch.full_like(self.pos, self.pframes - 1)

        def cache(n):
            return torch.empty(
                (c.decoder_layers, 2, 1, self.heads, n, self.dim),
                device=self.device,
                dtype=torch.float16,
            )

        self.audio = cache(self.pframes)
        self.kv = cache(self.capacity)
        self.encoder_graph = Replay(graph)
        self.decoder_graph = Replay(graph)

    def _encode(self, mel):
        with sdpa_kernel(strict=True, fa3=self.fa3) as mode:
            states = self.model.model.encoder(mel, return_dict=False)[0]
        backend = "kuda_fa3" if self.fa3 else "kuda_flash"
        if mode.counts[backend] != self.model.config.encoder_layers:
            raise RuntimeError("Whisper encoder bypassed KUDA attention")
        self.encoder_calls = mode.counts[backend]
        for layer, (k, v) in zip(self.model.model.decoder.layers, self.audio):
            a = layer.encoder_attn
            for cache, proj in ((k, a.k_proj), (v, a.v_proj)):
                cache.copy_(
                    proj(states).view(1, self.pframes, self.heads, self.dim).transpose(1, 2)
                )

    def _decode(self, token, pos):
        d = self.model.model.decoder
        idx = pos.long()
        x = d.embed_tokens(token) + d.embed_positions.weight.index_select(0, idx)

        def attend(a, z, keys, values, end):
            q = (a.q_proj(z) * a.scaling).view(1, self.heads, self.dim)
            out = decode_attention(q, keys, values, end, scale=1.0)
            return a.out_proj(out.reshape(1, -1))

        for layer, (k, v), (ak, av) in zip(d.layers, self.kv, self.audio):
            a = layer.self_attn
            z = layer.self_attn_layer_norm(x)
            k.index_copy_(2, idx, a.k_proj(z).view(1, self.heads, 1, self.dim))
            v.index_copy_(2, idx, a.v_proj(z).view(1, self.heads, 1, self.dim))
            x = x + attend(a, z, k, v, pos)
            x = x + attend(
                layer.encoder_attn, layer.encoder_attn_layer_norm(x), ak, av, self.audio_end
            )
            x = x + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x))))
        logits = self.model.proj_out(d.layer_norm(x)).view(-1)
        logits.index_fill_(0, self.blocked, -torch.inf)
        # Timestamp tokens follow <|notimestamps|> in the Whisper vocabulary.
        logits[self.no_time + 1 :].fill_(-torch.inf)
        return logits

    @torch.inference_mode()
    def generate(self, mel, max_new_tokens=96):
        """Return [1,T] generated ids, without prompt or EOS. Input is a padded log-mel."""
        if mel.shape != self.mels or mel.dtype != torch.float16 or mel.device != self.device:
            raise ValueError(f"Expected FP16 mel of shape {self.mels} on {self.device}")
        if not 1 <= max_new_tokens <= self.capacity - self.start.numel() + 1:
            raise ValueError("Invalid generation length")
        self.encoder_graph(self._encode, mel)
        self.pos.zero_()
        for t in self.start.split(1):
            logits = self.decoder_graph(self._decode, t, self.pos)
            self.pos.add_(1)
        logits.index_fill_(0, self.first, -torch.inf)
        result = []
        for i in range(max_new_tokens):
            token = logits.argmax().view(1)
            if token.item() == self.eos:
                break
            result.append(token)
            if i + 1 < max_new_tokens:
                logits = self.decoder_graph(self._decode, token, self.pos)
                self.pos.add_(1)
        return torch.cat(result).view(1, -1) if result else self.start[:0].view(1, 0)

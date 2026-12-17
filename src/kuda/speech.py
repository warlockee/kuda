"""FP32 VITS single-speaker inference for Transformers MMS-TTS."""

import math

import torch

from ._arch import SUPPORTED
from ._driver import capability, launch
from ._replay import Replay


def _check(x):
    if (
        x.ndim != 3
        or not x.is_cuda
        or x.dtype != torch.float32
        or x.layout != torch.strided
        or not 0 < x.numel() < 2**31
    ):
        raise ValueError("Expected nonempty [batch, channels, samples] FP32 CUDA input")


def wave_gate(x):
    """Single-speaker gate for stacked WaveNet tanh and sigmoid channels."""
    _check(x)
    b, channels, frames = x.shape
    if channels % 2:
        raise ValueError("Expected equal tanh and sigmoid channel counts")
    y = x.new_empty((b, channels // 2, frames))
    launch(
        "speech",
        "wave_gate",
        (y.numel() + 255) // 256,
        256,
        (x.resolve_neg().contiguous(), y, y.numel(), channels // 2 * frames),
    )
    return y


def duration_inverse(x, params, filter_channels, bound=5.0):
    """Inverse ten-bin rational-quadratic duration flow, with identity tails."""
    _check(x)
    _check(params)
    b, h, n = x.shape
    if params.shape != (b, 29 * h, n) or params.device != x.device:
        raise ValueError("Expected 10 width, 10 height and 9 slope parameters per channel")
    if not 0 < filter_channels < 2**30 or not 0.001 <= bound <= 1e6:
        raise ValueError("Invalid scale or tail bound")
    y = x.new_empty(x.shape)
    launch(
        "speech",
        "duration_inverse",
        (y.numel() + 127) // 128,
        128,
        (
            x.resolve_neg().contiguous(),
            params.resolve_neg().contiguous(),
            y,
            y.numel(),
            n,
            1.0 / math.sqrt(filter_channels),
            float(bound),
        ),
    )
    return y


class VitsSession:
    """Inference for one unpadded single-speaker MMS-TTS utterance at a time.

    Keeps a single CUDA graph per stage. Changing text length or predicted
    frame count requires a new capture. Use graph=False for diverse lengths
    with no warm-up budget. Random draws are outside capture.
    """

    def __init__(self, model, *, graph=True, max_frames=2048):
        c = model.config
        if (
            model.training
            or c.model_type != "vits"
            or c.num_speakers != 1
            or not c.use_stochastic_duration_prediction
            or c.duration_predictor_flow_bins != 10
            or c.depth_separable_channels != 2
            or model.dtype != torch.float32
            or model.device.type != "cuda"
            or capability(model.device) not in SUPPORTED
        ):
            raise ValueError("Expected single-speaker FP32 MMS VITS eval model on a KUDA target")
        if not 1 <= max_frames <= 65536:
            raise ValueError("Invalid frame limit")
        self.max_frames = max_frames
        self.model = model
        self.device = model.device
        self.text_graph = Replay(graph)
        self.audio_graph = Replay(graph)

    def _plan(self, ids, noise):
        # The unpadded case has a unit mask. Predict just the inverse-flow
        # durations. The training objective and Jacobian are unnecessary.
        m = self.model
        mask = torch.ones_like(ids, dtype=torch.float32).unsqueeze(1)
        enc = m.text_encoder(ids, padding_mask=mask.transpose(1, 2), return_dict=True)
        dp = m.duration_predictor
        z = dp.conv_pre(enc.last_hidden_state.transpose(1, 2))
        cond = dp.conv_proj(dp.conv_dds(z, mask))
        t = noise
        for flow in reversed(dp.flows[2:]):
            a, b = t.flip(1).chunk(2, dim=1)
            features = flow.conv_dds(flow.conv_pre(a), mask, cond)
            v = duration_inverse(b, flow.conv_proj(features), flow.filter_channels, flow.tail_bound)
            t = torch.cat((a, v), 1)
        log_dur = dp.flows[0](t.flip(1), mask, reverse=True)[0][:, 0]
        ends = (log_dur.exp() * (1.0 / m.speaking_rate)).ceil().long().cumsum(-1)
        return ends[0], enc.prior_means, enc.prior_log_variances

    @staticmethod
    def _wavenet(net, x):
        total = None
        for i, (conv, mix) in enumerate(zip(net.in_layers, net.res_skip_layers)):
            z = mix(wave_gate(conv(x)))
            if i + 1 != net.num_layers:
                residual, z = z.chunk(2, 1)
                x = x + residual
            total = z if total is None else total + z
        return total

    def _synthesize(self, ends, mean, log_std, noise):
        # Locate each frame by its exclusive end. Avoid materializing a
        # dense text-by-audio alignment matrix for two batched GEMMs.
        rows = torch.arange(noise.size(2), device=self.device)
        sel = torch.searchsorted(ends, rows, right=True)
        mu = mean.index_select(1, sel).transpose(1, 2)
        sigma = log_std.index_select(1, sel).transpose(1, 2).exp()
        x = mu + noise * sigma * self.model.noise_scale
        for flow in reversed(self.model.flow.flows):
            a, b = x.flip(1).chunk(2, dim=1)
            z = self._wavenet(flow.wavenet, flow.conv_pre(a))
            x = torch.cat((a, b - flow.conv_post(z)), 1)
        return self.model.decoder(x).squeeze(1)

    @torch.inference_mode()
    def __call__(self, input_ids):
        m = self.model
        if (
            input_ids.ndim != 2
            or input_ids.size(0) != 1
            or not input_ids.numel()
            or input_ids.dtype not in (torch.int32, torch.int64)
            or input_ids.device != self.device
        ):
            raise ValueError("Expected unpadded [1,tokens] integer ids on the model device")
        if not math.isfinite(m.speaking_rate) or m.speaking_rate <= 0:
            raise ValueError("Expected positive finite speaking rate")
        # Match Transformers' CPU duration draw and channels-last GPU mel draw.
        noise = (
            torch.randn(1, 2, input_ids.size(1), device="cpu").to(self.device)
            * m.noise_scale_duration
        )
        ends, mean, log_std = self.text_graph(self._plan, input_ids, noise)
        n = ends[-1].item()
        if not 1 <= n <= self.max_frames:
            raise ValueError(f"Predicted {n} frames outside session limit")
        noise = torch.randn(1, n, mean.size(-1), device=self.device).transpose(1, 2)
        wav = self.audio_graph(self._synthesize, ends, mean, log_std, noise)
        return wav.clone() if self.audio_graph.enabled else wav

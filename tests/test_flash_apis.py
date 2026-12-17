import pytest
import torch

from kuda import flash_attn as f2
from kuda import flash_attn_3 as f3
from kuda._arch import CAPABILITIES

devices = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]


def ref(q, k, v, causal=True, scale=0.143):
    h, g = q.size(2), k.size(2)
    score = (
        q.float().transpose(1, 2)
        @ k.float().repeat_interleave(h // g, 2).transpose(1, 2).mT
        * scale
    )
    if causal:
        bottom = k.size(1) - q.size(1)
        mask = torch.ones(score.shape[-2:], device=q.device, dtype=torch.bool).triu(bottom + 1)
        score = score.masked_fill(mask, -torch.inf)
    lse = score.logsumexp(-1)
    p = score.masked_fill(lse.isneginf().unsqueeze(-1), 0).softmax(-1)
    p = p.masked_fill(lse.isneginf().unsqueeze(-1), 0)
    return (p @ v.float().repeat_interleave(h // g, 2).transpose(1, 2)).transpose(1, 2), lse


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("api", [f2, f3])
@pytest.mark.parametrize("m,n", [(78, 78), (12, 19), (26, 9)])
def test_lower_right_and_backward(device, api, m, n):
    torch.manual_seed(97)
    q = torch.randn(2, m, 4, 64, dtype=torch.half, device=device, requires_grad=True)
    k, v = [
        torch.randn(2, n, 2, 64, dtype=torch.half, device=device, requires_grad=True)
        for _ in range(2)
    ]
    expected, stats = ref(q, k, v)
    result = api.flash_attn_func(q, k, v, causal=True, softmax_scale=0.143, return_attn_probs=True)
    assert len(result) == (3 if api == f2 else 2)
    y, lse = result[:2]
    torch.testing.assert_close(y.float(), expected, atol=0.002, rtol=0.003)
    torch.testing.assert_close(lse, stats, atol=1e-5, rtol=1e-5)
    assert not lse.requires_grad
    dy = torch.randn_like(y)
    got = torch.autograd.grad(y, (q, k, v), dy)
    want = torch.autograd.grad(expected, (q, k, v), dy.float())
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, atol=0.004, rtol=0.01)


@pytest.mark.parametrize("device", devices)
def test_packed_and_varlen(device):
    torch.manual_seed(251)
    qkv = torch.randn(2, 13, 3, 4, 32, device=device, dtype=torch.half)
    q, k, v = qkv.unbind(2)
    y = f2.flash_attn_func(q, k, v, 0, 0.143, True)
    gqa = torch.cat([q, k[:, :, :2], v[:, :, :2]], dim=2)
    expected = f2.flash_attn_func(q, k[:, :, :2], v[:, :, :2], 0, 0.143, True)
    assert torch.equal(f3.flash_attn_qkvpacked_func(gqa, 0.143, True, num_heads_q=4), expected)
    assert torch.equal(f2.flash_attn_kvpacked_func(q, qkv[:, :, 1:], 0, 0.143, True), y)
    assert torch.equal(f2.flash_attn_qkvpacked_func(qkv, 0, 0.143, True), y)
    assert torch.equal(f3.flash_attn_qkvpacked_func(qkv, 0.143, True), y)
    cu = torch.tensor([0, 4, 4, 26], device=device, dtype=torch.int32)
    values = qkv.flatten(0, 1)
    a, b, c = values.unbind(1)
    want = torch.cat(
        [
            f3.flash_attn_func(*chunk[None].unbind(2), 0.143, True).squeeze(0)
            for chunk in (values[:4], values[4:])
        ]
    )
    for api in (f2, f3):
        z, lse, *_ = api.flash_attn_varlen_func(
            a, b, c, cu, cu, 22, 22, softmax_scale=0.143, causal=True, return_attn_probs=True
        )
        assert torch.equal(z, want) and lse.shape == (4, 26)
    assert torch.equal(
        f2.flash_attn_varlen_kvpacked_func(a, values[:, 1:], cu, cu, 22, 22, 0, 0.143, True), want
    )
    assert torch.equal(f2.flash_attn_varlen_qkvpacked_func(values, cu, 22, 0, 0.143, True), want)
    with pytest.raises(ValueError):
        f2.flash_attn_varlen_func(a, b, c, cu, cu, 21, 22)
    with pytest.raises(NotImplementedError):
        f3.flash_attn_func(q, k, v, q_descale=q)
    with pytest.raises(NotImplementedError):
        f2.flash_attn_func(q, k, v, dropout_p=0.1)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("interleaved", [True, False])
def test_cache_rope_paging(device, interleaved):
    torch.manual_seed(331)
    q = torch.randn(2, 3, 4, 64, device=device, dtype=torch.half)
    k, v = torch.randn(2, 2, 3, 2, 64, device=device, dtype=torch.half)
    kc, vc = torch.randn(2, 4, 16, 2, 64, device=device, dtype=torch.half)
    rot = torch.randn(36, 16, device=device, dtype=torch.half)
    cos, sin = rot.cos(), rot.sin()
    phases = torch.tensor([15, 5], device=device, dtype=torch.int32)
    table = torch.tensor([[3, 0], [1, 2]], device=device, dtype=torch.int32)
    y, lse, u, w = f3.flash_attn_with_kvcache(
        q,
        kc,
        vc,
        k,
        v,
        page_table=table,
        cache_seqlens=phases,
        rotary_cos=cos,
        rotary_sin=sin,
        rotary_interleaved=interleaved,
        softmax_scale=0.143,
        causal=True,
        return_softmax_lse=True,
    )
    assert u is None and w is None

    def rotate(x, start):
        a = x[..., :32].float()
        if not interleaved:
            a = torch.stack(a.chunk(2, -1), -1).flatten(-2)
        z = torch.view_as_complex(a.contiguous().unflatten(-1, (16, 2)))
        factors = torch.complex(cos.float(), sin.float())[start : start + 3, None]
        z = torch.view_as_real(z * factors)
        if not interleaved:
            z = z.transpose(-2, -1)
        return torch.cat((z.flatten(-2).half(), x[..., 32:]), dim=-1)

    for i, start in enumerate([15, 5]):
        key = kc[table[i]].flatten(0, 1)[: start + 3]
        val = vc[table[i]].flatten(0, 1)[: start + 3]
        torch.testing.assert_close(key[start:], rotate(k[i], start), atol=0.002, rtol=0.002)
        assert torch.equal(val[start:], v[i])
        expected, s = ref(rotate(q[i], start)[None], key[None], val[None])
        torch.testing.assert_close(y[i].float(), expected[0], atol=0.002, rtol=0.005)
        torch.testing.assert_close(lse[i], s[0], atol=0.003, rtol=0.003)
    # Unpaged read-only remapping.
    indices = torch.tensor([2, 1], device=device, dtype=torch.int32)
    y = f2.flash_attn_with_kvcache(
        q, kc, vc, cache_batch_idx=indices, cache_seqlens=9, softmax_scale=0.143, causal=True
    )
    expected, _ = ref(q, kc[indices, :9], vc[indices, :9])
    torch.testing.assert_close(y.float(), expected, atol=0.002, rtol=0.005)
    before = kc.clone(), vc.clone()
    for length, idx in [(15, indices), (0, indices * 0)]:
        with pytest.raises(ValueError):
            f2.flash_attn_with_kvcache(q, kc, vc, k, v, cache_seqlens=length, cache_batch_idx=idx)
        assert torch.equal(kc, before[0]) and torch.equal(vc, before[1])


@pytest.mark.parametrize("device", devices)
def test_bf16_compatibility(device):
    q = torch.randn(1, 9, 4, 64, dtype=torch.bfloat16, device=device)
    k, v = torch.randn(2, 1, 20, 2, 64, dtype=torch.bfloat16, device=device)
    out = f3.flash_attn_func(q, k, v, 0.143, True)
    want, _ = ref(q, k, v)
    torch.testing.assert_close(out.float(), want, atol=0.015, rtol=0.02)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("m,n,d", [(9, 7, 32), (69, 1033, 80), (13, 17, 128)])
def test_bf16_lse_backward(device, m, n, d):
    torch.manual_seed(191)
    q = torch.randn(1, m, 4, d, device=device, dtype=torch.bfloat16, requires_grad=True)
    k, v = [
        torch.randn(1, n, 2, d, device=device, dtype=torch.bfloat16, requires_grad=True)
        for _ in range(2)
    ]
    out, stats = f3.flash_attn_func(q, k, v, 0.143, True, return_attn_probs=True)
    target, lse = ref(q, k, v)
    assert out.dtype == torch.bfloat16 and not stats.requires_grad
    torch.testing.assert_close(out.float(), target, atol=0.016, rtol=0.02)
    torch.testing.assert_close(stats, lse, atol=3e-5, rtol=1e-5)
    grad = torch.randn_like(out)
    actual = torch.autograd.grad(out, (q, k, v), grad)
    reference = torch.autograd.grad(target, (q, k, v), grad.float())
    for x, y in zip(actual, reference):
        torch.testing.assert_close(x, y, atol=0.035, rtol=0.04)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("width", [32, 64, 80, 96, 128])
def test_bf16_range_and_gqa(device, width):
    """Balanced powers of two expose accidental BF16 to FP16 narrowing."""
    torch.manual_seed(817 + width)
    bound = 2.0**24
    q = torch.randn(1, 19, 4, width, device=device).bfloat16() * bound
    k = torch.randn(1, 37, 2, width, device=device).bfloat16() / bound
    v = torch.randn_like(k) * bound
    assert not q.half().isfinite().all() and not v.half().isfinite().all()
    q, k, v = [t.requires_grad_() for t in (q, k, v)]
    got, stats = f3.flash_attn_func(q, k, v, 0.143, True, return_attn_probs=True)
    want, lse = ref(q, k, v)
    assert torch.isfinite(got).all() and torch.isfinite(stats).all()
    torch.testing.assert_close(got.float() / bound, want / bound, atol=0.02, rtol=0.02)
    torch.testing.assert_close(stats, lse, atol=3e-5, rtol=1e-5)
    delta = torch.randn_like(got) / bound
    actual = torch.autograd.grad(got, (q, k, v), delta)
    expected = torch.autograd.grad(want, (q, k, v), delta.float())
    for x, y, factor in zip(actual, expected, (bound, 1 / bound, bound)):
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x.float() * factor, y.float() * factor, atol=0.035, rtol=0.04)

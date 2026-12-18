import pytest
import torch
from torch.nn import functional as F

import kuda
from kuda._arch import CAPABILITIES

devices = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in CAPABILITIES
]


@pytest.mark.parametrize("device", devices)
def test_mode(device):
    torch.manual_seed(113)
    orig = F.scaled_dot_product_attention
    q, k, v = torch.randn(3, 2, 4, 49, 64, device=device, dtype=torch.float16)
    mask = torch.eye(49, device=device, dtype=torch.bool)
    with kuda.sdpa_kernel() as mode:
        y = F.scaled_dot_product_attention(query=q, key=k, value=v, is_causal=True)
        z = F.scaled_dot_product_attention(q, k, v, mask)
        p = F.scaled_dot_product_attention(q.bfloat16(), k.bfloat16(), v.bfloat16())
        other = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    assert F.scaled_dot_product_attention is orig
    native = torch.cuda.get_device_capability(device)[0] >= 8
    bf = "bf16_native" if native else "bf16_fp32"
    assert mode.counts == {"kuda_flash": 1, "pytorch": 2, bf: 1}
    torch.testing.assert_close(
        y.float(), orig(q.float(), k.float(), v.float(), is_causal=True), atol=0.002, rtol=0.003
    )
    torch.testing.assert_close(z, v)
    ref = [x.bfloat16() for x in (q, k, v)]
    expected = orig(*(x.float() for x in ref)).bfloat16()
    torch.testing.assert_close(
        p, expected, atol=0.016 if native else 0, rtol=0.016 if native else 0
    )
    torch.testing.assert_close(other, orig(q.float(), k.float(), v.float()))
    with pytest.raises(RuntimeError), kuda.sdpa_kernel(strict=True):
        orig(q, k, v, mask)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize(
    "m,n,causal", [(65, 65, True), (7, 83, False), (7, 83, True), (83, 7, True)]
)
def test_opt_in_fa3(device, m, n, causal):
    torch.manual_seed(922)
    q = torch.randn(1, m, 4, 64, device=device, dtype=torch.float16).transpose(1, 2)
    k, v = torch.randn(2, 1, 2, n, 64, device=device, dtype=q.dtype)
    opts = {"is_causal": causal, "scale": 0.17, "enable_gqa": True}
    path = "kuda_flash" if causal and m != n else "kuda_fa3"
    assert kuda.backend_for(q, k, v, fa3=True, **opts) == path
    assert kuda.backend_for(q, k, v, **opts) == "kuda_flash"
    with kuda.sdpa_kernel(strict=True, fa3=True) as mode:
        y = F.scaled_dot_product_attention(query=q, key=k, value=v, **opts)
        z = F.scaled_dot_product_attention(q, k, v, None, 0.0, causal, scale=0.17, enable_gqa=True)
    assert mode.counts == {path: 2}
    torch.testing.assert_close(y, z, rtol=0, atol=0)
    torch.testing.assert_close(
        y, kuda.scaled_dot_product_attention(q, k, v, fa3=True, **opts), rtol=0, atol=0
    )
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), **opts)
    torch.testing.assert_close(y.float(), ref, rtol=0.003, atol=0.002)
    q.requires_grad_()
    with kuda.sdpa_kernel(fa3=True, strict=True) as mode:
        F.scaled_dot_product_attention(q, k, v, **opts).sum().backward()
    assert mode.counts == {"kuda_flash": 1} and q.grad.isfinite().all()


@pytest.mark.parametrize("device", devices)
def test_bf_grad(device):
    torch.manual_seed(441)
    a = [torch.randn(1, 2, 17, 32, device=device).bfloat16().requires_grad_() for _ in range(3)]
    with kuda.sdpa_kernel() as mode:
        z = F.scaled_dot_product_attention(*a, is_causal=True)
    grad = torch.autograd.grad(z.sum(), a)
    assert all(x.isfinite().all() and x.abs().sum() > 0 for x in grad)
    native = torch.cuda.get_device_capability(device)[0] >= 8
    assert mode.counts == {("bf16_native" if native else "bf16_fp32"): 1}

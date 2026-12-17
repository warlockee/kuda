import pytest
import torch
from torch.nn import functional as F

import kuda

devices = [
    f"cuda:{i}"
    for i in range(torch.cuda.device_count())
    if torch.cuda.get_device_capability(i) in ((7, 0), (7, 5))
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
    assert mode.counts == {"kuda_flash": 1, "pytorch": 2, "bf16_fp32": 1}
    torch.testing.assert_close(
        y.float(), orig(q.float(), k.float(), v.float(), is_causal=True), atol=0.002, rtol=0.003
    )
    torch.testing.assert_close(z, v)
    torch.testing.assert_close(p, orig(*[x.bfloat16().float() for x in (q, k, v)]).bfloat16())
    torch.testing.assert_close(other, orig(q.float(), k.float(), v.float()))
    with pytest.raises(RuntimeError), kuda.sdpa_kernel(strict=True):
        orig(q, k, v, mask)


@pytest.mark.parametrize("device", devices)
def test_bf_grad(device):
    torch.manual_seed(441)
    a = [torch.randn(1, 2, 17, 32, device=device).bfloat16().requires_grad_() for _ in range(3)]
    with kuda.sdpa_kernel() as mode:
        z = F.scaled_dot_product_attention(*a, is_causal=True)
    grad = torch.autograd.grad(z.sum(), a)
    assert all(x.isfinite().all() and x.abs().sum() > 0 for x in grad)
    assert mode.counts == {"bf16_fp32": 1}

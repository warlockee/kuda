import pytest
import torch
from kuda.gguf import BLOCKS,repack

devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())
           if torch.cuda.get_device_capability(i) in ((7,0),(7,5))]


@pytest.mark.parametrize("device",devices)
@pytest.mark.parametrize("kind",["Q4_K","Q6_K"])
@pytest.mark.parametrize("k",[256,768,3584])
def test_compact(device,kind,k):
    torch.manual_seed(1)
    n=137
    _,g,bytes_per_block=BLOCKS[kind]
    raw=torch.randint(0,256,(n*k//g,bytes_per_block),device=device,dtype=torch.uint8)
    if kind=="Q4_K":
        raw.view(torch.float16)[:,:2].uniform_(.00001,.00025)
    else:
        raw.view(torch.float16)[:,104].uniform_(-.00001,.00001)
    w=repack(raw,kind,n,k)
    expanded=repack(raw,kind,n,k,compact=False)
    assert w.nbytes==raw.nbytes<expanded.nbytes
    assert torch.equal(w.dequantize(),expanded.dequantize())
    for m in [1,2,3,4,11,32,63,67,127,128,129]:
        x=torch.randn(m,k,dtype=torch.float16,device=device)
        torch.testing.assert_close(w(x),expanded(x),atol=0,rtol=0)

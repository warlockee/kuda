import pytest
import torch
import torch.nn.functional as F
from kuda.quant import quantize,pack_codes
from kuda.fusion import rms_norm,swiglu,rotary_table,rope_cache,fused_qkv

gpus=[f"cuda:{i}" for i in range(torch.cuda.device_count()) if torch.cuda.get_device_capability(i) in ((7,0),(7,5))]


@pytest.mark.parametrize("dev",gpus)
def test_ops(dev):
    torch.manual_seed(812)
    x=torch.randn(5,31,230,device=dev,dtype=torch.float16,requires_grad=True)
    y=swiglu(x)
    a,b=x.float().chunk(2,-1)
    z=F.silu(a)*b
    g=torch.randn_like(y)
    torch.testing.assert_close(y,z.half(),rtol=.001,atol=.0005)
    dy=torch.autograd.grad(y,x,g)[0]
    dz=torch.autograd.grad(z,x,g.float())[0]
    torch.testing.assert_close(dy,dz,rtol=.002,atol=.0005)
    with torch.inference_mode():
        torch.testing.assert_close(swiglu(x),z.half(),rtol=.001,atol=.0005)
        w=torch.rand(230,device=dev)
        norm,s=rms_norm(x,w,residual=x)
        assert torch.equal(s,x+x)
        torch.testing.assert_close(norm,F.rms_norm(s.float(),(230,),w,1e-6).half(),rtol=.001,atol=.0006)


def rotate(x,cs):
    a,b=x.float().chunk(2,-1)
    c,s=cs.chunk(2,-1)
    return torch.cat((a*c-b*s,a*s+b*c),-1).half()


@pytest.mark.parametrize("dev",gpus)
@pytest.mark.parametrize("fmt",[4,6,8,41,61])
def test_fuse(dev,fmt):
    torch.manual_seed(123)
    b,w,h,g,d,n=2,640,6,2,64,48
    def make(f,rows):
        if f<10:
            return quantize(torch.randn(rows,w,device=dev)*.04,f)
        lim=8 if f==41 else 32
        scale=torch.rand(rows,w//(32 if f==41 else 16),device=dev)*.003
        if f==41:
            scale=torch.stack((scale,scale*-8),dim=-1)
        return pack_codes(torch.randint(-lim,lim,(rows,w),dtype=torch.int8,device=dev),scale,f)
    proj=[make(fmt,h*d),make(fmt,g*d),make(61 if fmt==41 else fmt,g*d)]
    bias=torch.randn((h+2*g)*d,device=dev)
    weight=torch.randn(w,device=dev)
    x=torch.randn((b,w),device=dev,dtype=torch.float16)
    cache=torch.zeros((2,b,g,n,d),device=dev,dtype=torch.float16)
    cs=rotary_table(n,d,device=dev)
    positions=torch.tensor([3,24],device=dev,dtype=torch.int32)
    y=fused_qkv(x,weight,proj,bias,cs,positions,*cache)
    norm=F.rms_norm(x.float(),(w,),weight,1e-6).half()
    z=F.linear(norm.float(),torch.cat([p.dequantize().float() for p in proj]),bias).half()
    q,k,v=z.view(b,h+2*g,d).split([h,g,g],1)
    torch.testing.assert_close(y,rotate(q,cs[positions,None,:]),rtol=.002,atol=.003)
    for i,j in enumerate((3,24)):
        torch.testing.assert_close(cache[0,i,:,j],rotate(k[i],cs[j]),rtol=.002,atol=.003)
        torch.testing.assert_close(cache[1,i,:,j],v[i],rtol=.002,atol=.003)
    refcache=torch.zeros_like(cache)
    step=rope_cache(z,cs,*refcache,position=positions)
    torch.testing.assert_close(y,step,rtol=.002,atol=.003)
    torch.testing.assert_close(cache,refcache,rtol=.002,atol=.003)
    packed=z[:,None,:].expand(b,33,-1)
    out=rope_cache(packed,cs,*refcache)
    torch.testing.assert_close(out,rotate(q[:,:,None,:],cs[None,None,:33,:]),atol=.002,rtol=.001)
    torch.testing.assert_close(refcache[0,:,:,:33],rotate(k[:,:,None,:],cs[None,None,:33,:]),atol=.002,rtol=.001)
    assert torch.equal(refcache[1,:,:,:33],v[:,:,None,:].expand(-1,-1,33,-1))


#!/usr/bin/env python3
"""Two local workers, one CUDA device each, no network rendezvous."""
from datetime import timedelta
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    torch.manual_seed(111+rank)
    dist.init_process_group("nccl",init_method=rendezvous,rank=rank,world_size=2,
                            timeout=timedelta(seconds=60),device_id=dev)
    try:
        z = torch.full((1024,1024), 1.0+rank, device=dev)
        dist.all_reduce(z)
        assert torch.equal(z, torch.full_like(z,3.0))
        model = DDP(nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,16)).to(dev),
                    device_ids=[rank])
        opt = torch.optim.SGD(model.parameters(),lr=0.01)
        before = next(model.parameters()).detach().clone()
        for _ in range(5):
            x = torch.randn(80,64,device=dev) + float(rank)
            opt.zero_grad(set_to_none=True)
            loss = (model(x)-0.2*rank).square().mean()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        assert (before!=next(model.parameters())).any()
        params = nn.utils.parameters_to_vector(model.parameters()).detach()
        peers = [torch.empty_like(params) for _ in range(2)]
        dist.all_gather(peers,params)
        torch.testing.assert_close(peers[0],peers[1],atol=0,rtol=0)
        print("PASS rank",rank,torch.cuda.get_device_name(rank),"NCCL all_reduce and 5 DDP updates,",
              params.numel(),"parameters in sync",flush=True)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    if torch.cuda.device_count() != 2:
        raise SystemExit("This check needs exactly two visible CUDA devices")
    os.environ["NCCL_SOCKET_IFNAME"] = "lo"
    os.environ["NCCL_IB_DISABLE"] = "1"
    with TemporaryDirectory() as tmp:
        url = (Path(tmp)/"filestore").as_uri()
        mp.spawn(worker,args=(url,),nprocs=2,join=True)
    print("PASS two-process, two-GPU DDP")


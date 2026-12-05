import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

dist.init_process_group("gloo")                      # 2 processes on the CPU stand in for 2 GPUs
r = dist.get_rank(); torch.manual_seed(0)
def say(msg):                                        # print rank by rank, in order
    for i in range(2):
        if r == i: print(f"rank {r}: {msg}", flush=True)
        dist.barrier()

t = torch.tensor([float(r + 1)])
dist.all_reduce(t)                                   # every process ends with the sum
say(f"all_reduce(1, 2) -> {t.item()}")

ddp = DDP(nn.Linear(8, 4))                           # DDP: a full copy on each process
ddp(torch.randn(4, 8) + r).sum().backward()          # different data on each rank...
say(f"DDP gradient {[round(g, 3) for g in ddp.module.weight.grad[0, :3].tolist()]}")   # ...same averaged gradient

mesh = init_device_mesh("cpu", (2,))
net = nn.Sequential(nn.Linear(8, 64), nn.Linear(64, 4))
fully_shard(net, mesh=mesh)                          # FSDP2: each process keeps only a slice
w = net[0].weight
say(f"FSDP2 keeps {tuple(w.to_local().shape)} of {tuple(w.shape)}  {type(w).__name__} {w.placements}")
dist.destroy_process_group()

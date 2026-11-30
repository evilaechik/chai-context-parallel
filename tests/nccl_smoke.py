"""NCCL health + bandwidth check for exactly the collectives chai_cp uses.
  NCCL_DEBUG=INFO torchrun --nproc_per_node 2 bench/nccl_smoke.py
"""
import datetime, os, sys, time
from pathlib import Path
import torch, torch.distributed as dist
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chai_cp.comm import CP, ring_outer, transpose_pair  # noqa: E402

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90))
cp = CP.from_env()
dev = torch.device("cuda", torch.cuda.current_device())
def log(*a):
    if cp.rank == 0: print(*a, flush=True)
def timed(fn, nbytes, name, reps=5):
    fn(); torch.cuda.synchronize(); dist.barrier()
    t0 = time.time()
    for _ in range(reps): fn()
    torch.cuda.synchronize(); dt = (time.time() - t0) / reps
    log(f"{name:28s} {dt*1e3:8.1f} ms   {nbytes / dt / 1e9:6.1f} GB/s per rank")

x = torch.ones(1, device=dev); dist.all_reduce(x); log(f"tiny all_reduce ok (sum={x.item():.0f}, P={cp.P})")
big = torch.randn(64 * 2**20, device=dev)  # 256 MB fp32
timed(lambda: dist.all_reduce(big), big.numel() * 4, "all_reduce 256MB")
N = 1024
z = torch.randn(N // cp.P, N, 64, device=dev, dtype=torch.bfloat16)
timed(lambda: transpose_pair(z, cp), z.numel() * 2 * (cp.P - 1) / cp.P, f"transpose_pair N={N} c=64")
timed(lambda: ring_outer(z, z, cp), z.numel() * 2 * (cp.P - 1), f"ring_outer N={N} c=64")
log("NCCL OK")
dist.destroy_process_group()

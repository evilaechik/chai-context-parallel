"""
Communication primitives for 1D (DAP-style) context parallelism.

Layout: the pair tensor z[N, N, C] is sharded by ROWS across P ranks.
Rank r owns z[r*n:(r+1)*n, :, :] with n = N // P. Single and MSA
representations are O(N) and stay replicated on every rank.

Works with P = 1 (no torch.distributed needed), and with any P that divides N
(unlike Fold-CP's 2D grid, P does not need to be a perfect square, so 2 A5000s work).

Verified algorithmically against serial math in sim/verify_sharding_numpy.py.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class CP:
    """Context-parallel handle. CP.local() gives a single-rank (serial) handle."""
    P: int = 1
    rank: int = 0
    cpu_group: object = None  # gloo group for gathering to host RAM

    @staticmethod
    def local() -> "CP":
        return CP(1, 0, None)

    @staticmethod
    def from_env(backend: str | None = None) -> "CP":
        """Initialise from torchrun env vars. Uses the WORLD group for CP."""
        if torch.cuda.is_available() and backend != "gloo":
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))  # before NCCL init
        if not dist.is_initialized():
            if backend is None:
                backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend=backend)
        cpu_group = dist.new_group(backend="gloo") if dist.get_backend() != "gloo" else None
        return CP(dist.get_world_size(), dist.get_rank(), cpu_group)

    # ------------------------------------------------------------ layout
    def n_local(self, N: int) -> int:
        assert N % self.P == 0, f"N={N} must be divisible by P={self.P}; pad tokens first"
        return N // self.P

    def rows(self, N: int, r: int | None = None) -> slice:
        r = self.rank if r is None else r
        n = self.n_local(N)
        return slice(r * n, (r + 1) * n)

    def shard(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        """Take this rank's row block of a full (usually CPU) tensor."""
        idx = [slice(None)] * x.ndim
        idx[dim] = self.rows(x.shape[dim])
        return x[tuple(idx)].contiguous()


# ---------------------------------------------------------------- gathers
def gather_rows(x: torch.Tensor, cp: CP, dim: int = 0) -> torch.Tensor:
    """all_gather along `dim` on the tensor's own device (use for SMALL tensors only)."""
    if cp.P == 1:
        return x
    x = x.contiguous()
    parts = [torch.empty_like(x) for _ in range(cp.P)]
    dist.all_gather(parts, x)
    return torch.cat(parts, dim)


def gather_rows_to_cpu(x: torch.Tensor, cp: CP, dim: int = 0) -> torch.Tensor:
    """Gather a (large) sharded tensor into host RAM without ever materialising it on a GPU."""
    xc = x.detach().to("cpu").contiguous()
    if cp.P == 1:
        return xc
    parts = [torch.empty_like(xc) for _ in range(cp.P)]
    dist.all_gather(parts, xc, group=cp.cpu_group)  # gloo group (or default if already gloo)
    return torch.cat(parts, dim)


# ------------------------------------------------------------- transpose
def transpose_pair(x: torch.Tensor, cp: CP) -> torch.Tensor:
    """
    Row-sharded z[n, N, ...]  ->  row-sharded z^T[n, N, ...]  (all-to-all).
    Rank r sends block z[R_r, R_s] to rank s and receives z[R_s, R_r] from it.
    """
    if cp.P == 1:
        return x.transpose(0, 1).contiguous()
    n, N = x.shape[0], x.shape[1]
    assert N == n * cp.P
    send = [x[:, s * n:(s + 1) * n].contiguous() for s in range(cp.P)]
    recv = [torch.empty_like(send[0]) for _ in range(cp.P)]
    recv[cp.rank].copy_(send[cp.rank])
    ops = []
    for s in range(cp.P):
        if s == cp.rank:
            continue
        ops.append(dist.P2POp(dist.isend, send[s], s))
        ops.append(dist.P2POp(dist.irecv, recv[s], s))
    for req in dist.batch_isend_irecv(ops):
        req.wait()
    del send
    return torch.cat(recv, 0).transpose(0, 1).contiguous()


# ------------------------------------------------------------ ring outer
def _outer_block(a: torch.Tensor, b: torch.Tensor, c_chunk: int | None) -> torch.Tensor:
    """out[i, j, c] = sum_k a[i, k, c] * b[j, k, c] as channel-batched matmuls."""
    C = a.shape[-1]
    step = min(C, c_chunk or 8)
    outs = []
    for c0 in range(0, C, step):
        ap = a[..., c0:c0 + step].permute(2, 0, 1)            # [c, i, k]
        bp = b[..., c0:c0 + step].permute(2, 1, 0)            # [c, k, j]
        outs.append(torch.bmm(ap, bp).permute(1, 2, 0))        # [i, j, c]
    return outs[0] if len(outs) == 1 else torch.cat(outs, -1)


def ring_outer(a: torch.Tensor, b: torch.Tensor, cp: CP, c_chunk: int | None = None,
               consume_b: bool = False) -> torch.Tensor:
    """
    Row-sharded a[n, N, c], b[n, N, c]  ->  row-sharded out[n, N, c] with
    out[i, j] = sum_k a[i, k] * b[j, k]. b's row blocks travel around a ring,
    so peak memory is O(N^2 c / P) and comm overlaps with the matmul.

    With P > 2 the ring recycles b's storage as a receive buffer. consume_b=True
    allows that (saves one n*N*c block; caller must not use b afterwards);
    otherwise b is cloned first.
    """
    n, N, C = a.shape
    if cp.P == 1:
        return _outer_block(a, b, c_chunk)
    out = a.new_empty(n, N, C)
    buf = b.contiguous() if (consume_b or cp.P == 2) else b.clone()
    nxt = torch.empty_like(buf)
    nxt_rank, prv_rank = (cp.rank + 1) % cp.P, (cp.rank - 1) % cp.P
    for step in range(cp.P):
        src = (cp.rank - step) % cp.P
        reqs = []
        if step < cp.P - 1:
            reqs = dist.batch_isend_irecv([
                dist.P2POp(dist.isend, buf, nxt_rank),
                dist.P2POp(dist.irecv, nxt, prv_rank),
            ])
        # Write each channel slice directly into its final position.  A full
        # temporary block otherwise doubles the peak for this contraction.
        step_c = min(C, c_chunk or 8)
        for c0 in range(0, C, step_c):
            c1 = min(C, c0 + step_c)
            ap = a[..., c0:c1].permute(2, 0, 1)
            bp = buf[..., c0:c1].permute(2, 1, 0)
            out[:, src * n:(src + 1) * n, c0:c1] = torch.bmm(ap, bp).permute(1, 2, 0)
        for r in reqs:
            r.wait()
        if step < cp.P - 1:
            buf, nxt = nxt, buf
    return out

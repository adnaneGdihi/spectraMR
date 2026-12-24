"""Dense softmax attention on cuBLAS GEMMs with an O(N d) memory footprint.

On sm_60 (P100) ``F.scaled_dot_product_attention`` dispatches to the CUTLASS
memory-efficient kernel, whose backward is slow at the KAN arm's shape
(``N = 2304``, head dim 16-64): 51-63 ms fwd+bwd against 17-18 ms here. On V100
the fused kernel is twice as fast as this, so only sm < 70 takes this path.
Written as plain matmuls, autograd would save an ``N x N`` probability matrix
per call, which is what made that cohort OOM, so here only ``q, k, v``, the
output and the per-row log-sum-exp are saved and the probabilities are rebuilt
per query chunk in backward -- the FlashAttention recurrence on cuBLAS.
"""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from spectramr.core.device_backend import backend_for
from spectramr.core.device_backend.cuda import CudaBackend

_CUDA = CudaBackend.device_type

#: Query rows per chunk: the transient ``[B, h, chunk, N]`` score block is the peak.
DEFAULT_QUERY_CHUNK = 1024


def _chunks(n: int, chunk: int) -> list[slice]:
    return [slice(i, min(i + chunk, n)) for i in range(0, n, chunk)]


class _ChunkedSoftmaxAttention(torch.autograd.Function):
    @staticmethod
    # fp32 under autocast: sm_60 has no fp16 tensor cores, and fp16 chunk sums lose the gradient.
    @torch.amp.custom_fwd(device_type=_CUDA, cast_inputs=torch.float32)
    def forward(ctx, q, k, v, scale: float, chunk: int):
        kt = k.transpose(-2, -1)
        out = torch.empty(*q.shape[:-1], v.shape[-1], dtype=q.dtype, device=q.device)
        lse = torch.empty(*q.shape[:-1], 1, dtype=q.dtype, device=q.device)
        for rows in _chunks(q.shape[-2], chunk):
            s = torch.matmul(q[..., rows, :], kt).mul_(scale)
            lse[..., rows, :] = torch.logsumexp(s, dim=-1, keepdim=True)
            out[..., rows, :] = torch.matmul(s.sub_(lse[..., rows, :]).exp_(), v)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.scale, ctx.chunk = scale, chunk
        return out

    @staticmethod
    @once_differentiable
    @torch.amp.custom_bwd(device_type=_CUDA)
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        scale = ctx.scale
        grad_out = grad_out.contiguous()
        delta = (grad_out * out).sum(dim=-1, keepdim=True)
        dq = torch.empty_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)
        kt, vt = k.transpose(-2, -1), v.transpose(-2, -1)
        for rows in _chunks(q.shape[-2], ctx.chunk):
            qc, doc = q[..., rows, :], grad_out[..., rows, :]
            p = torch.matmul(qc, kt).mul_(scale).sub_(lse[..., rows, :]).exp_()
            dv.add_(torch.matmul(p.transpose(-2, -1), doc))
            ds = torch.matmul(doc, vt).sub_(delta[..., rows, :]).mul_(p).mul_(scale)
            dq[..., rows, :] = torch.matmul(ds, k)
            dk.add_(torch.matmul(ds.transpose(-2, -1), qc))
        return dq, dk, dv, None, None


def chunked_softmax_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    chunk: int = DEFAULT_QUERY_CHUNK,
) -> torch.Tensor:
    """``softmax(scale * q k^T) v`` over ``[..., N, d]``; second derivatives raise."""
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    return _ChunkedSoftmaxAttention.apply(q, k, v, float(scale), int(chunk))


def prefers_chunked_attention(t: torch.Tensor) -> bool:
    """True on CUDA devices below sm_70, where the fused SDPA backward is the slow path."""
    if torch.jit.is_tracing() or torch.jit.is_scripting():
        return False  # a Python autograd.Function cannot be exported; keep SDPA in the graph
    return t.is_cuda and backend_for(t.device).device_capability(t.device)[0] < 7


__all__ = ["DEFAULT_QUERY_CHUNK", "chunked_softmax_attention", "prefers_chunked_attention"]

"""Kernel substitutions for UDLM's DiT on the CPU (import after flash_attn).

Two of flash-attn's GPU kernels are replaced by PyTorch computations of the
same quantity; both are substitutions, not flash-attn's code:

- ``flash_attn.ops.triton.rotary.apply_rotary`` (Triton): replaced by
  flash-attn's own reference ``apply_rotary_emb_torch`` (same file, the
  function its tests check the kernel against), with ``seqlen_offsets`` 0
  only and the in-place write the kernel does when ``inplace=True``.
  ``apply_rotary_emb_qkv_`` then rotates Q and K through it, as on the GPU.
- ``flash_attn.flash_attn_interface.flash_attn_varlen_qkvpacked_func``
  (CUDA): replaced by ``F.scaled_dot_product_attention`` per sequence,
  for the case UDLM's DiT uses (all sequences of length ``max_seqlen``,
  ``cu_seqlens`` = 0, L, 2L, ...; dropout 0; scale 1/sqrt(head dim));
  anything else raises.
"""

import flash_attn.flash_attn_interface
import flash_attn.layers.rotary as rotary
import torch
import torch.nn.functional as F


def apply_rotary(
    x,
    cos,
    sin,
    seqlen_offsets=0,
    cu_seqlens=None,
    max_seqlen=None,
    interleaved=False,
    inplace=False,
    conjugate=False,
):
    if not (isinstance(seqlen_offsets, int) and seqlen_offsets == 0):
        raise NotImplementedError("seqlen_offsets other than 0")
    if cu_seqlens is not None or conjugate:
        raise NotImplementedError("cu_seqlens or conjugate")
    seqlen = x.shape[1]
    out = rotary.apply_rotary_emb_torch(x, cos[:seqlen], sin[:seqlen], interleaved)
    if inplace:
        x.copy_(out)
        return x
    return out


def flash_attn_varlen_qkvpacked_func(
    qkv,
    cu_seqlens,
    max_seqlen,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    **kwargs,
):
    total, _three, heads, dim = qkv.shape
    batch = total // max_seqlen
    expected = torch.arange(
        0,
        (batch + 1) * max_seqlen,
        max_seqlen,
        dtype=cu_seqlens.dtype,
        device=cu_seqlens.device,
    )
    if dropout_p != 0.0 or kwargs or not torch.equal(cu_seqlens, expected):
        raise NotImplementedError("only equal lengths without dropout")
    q, k, v = qkv.view(batch, max_seqlen, 3, heads, dim).permute(2, 0, 3, 1, 4)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=softmax_scale)
    return out.permute(0, 2, 1, 3).reshape(total, heads, dim)


rotary.apply_rotary = apply_rotary
flash_attn.flash_attn_interface.flash_attn_varlen_qkvpacked_func = (
    flash_attn_varlen_qkvpacked_func
)

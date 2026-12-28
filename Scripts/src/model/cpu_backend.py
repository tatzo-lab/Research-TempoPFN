"""Run the upstream TempoPFN implementation without a CUDA driver.

Four pieces of the reference implementation are Triton kernels that need an active
CUDA driver: the GatedDeltaProduct chunk kernel, the RMS norms, the depthwise short
convolution and the fused SwiGLU. This module points each of them at a pure-PyTorch
path. The recurrence itself comes from flash-linear-attention's own reference
implementation (`naive_recurrent_gated_delta_product`), so the arithmetic is the
library's, not ours; it loops over time steps instead of chunking them.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_INSTALLED = False


def _rms_norm(x: torch.Tensor, weight, bias, eps: float) -> torch.Tensor:
    rstd = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    y = x.float() * rstd
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()
    return y


def install_cpu_fallbacks() -> None:
    """Patch the Triton entry points in place. Safe to call more than once."""
    global _INSTALLED
    if _INSTALLED:
        return

    from fla.modules import mlp
    from fla.modules.causal_conv1d import ops as conv_ops
    from fla.modules.norm import fused_norm_gate, layernorm
    from fla.ops.gated_delta_product.naive import naive_recurrent_gated_delta_product

    import src.models.gated_deltaproduct.gated_deltaproduct as gdp

    def chunk_gated_delta_product_cpu(
        q, k, v, g, beta, num_householder, scale=None, initial_state=None,
        output_final_state=False, use_qk_l2norm_in_kernel=False, cu_seqlens=None, **_,
    ):
        if use_qk_l2norm_in_kernel:
            q = F.normalize(q.float(), p=2.0, dim=-1)
            k = F.normalize(k.float(), p=2.0, dim=-1)
        scale = q.shape[-1] ** -0.5 if scale is None else scale
        return naive_recurrent_gated_delta_product(
            q=q.float(), k=k.float(), v=v.float(),
            g=None if g is None else g.float(), beta=beta.float(),
            scale=scale, cu_seqlens=cu_seqlens, initial_state=initial_state,
            output_final_state=True, num_householder=num_householder,
        )

    def rms_norm_forward(self, x, residual=None, prenorm=False, residual_in_fp32=False):
        if residual is not None:
            x = x + residual
        y = _rms_norm(x, self.weight, self.bias, self.eps).to(x.dtype)
        return (y, x) if prenorm else y

    def rms_norm_gated_forward(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
        if residual is not None:
            x = x + residual
        y = _rms_norm(x, self.weight, self.bias, self.eps)
        gate = g.float()
        y = y * torch.sigmoid(gate) * (gate if self.activation in ("swish", "silu") else 1.0)
        y = y.to(x.dtype)
        return (y, x) if prenorm else y

    def short_conv_forward(self, x, residual=None, mask=None, cache=None,
                           output_final_state=False, cu_seqlens=None, chunk_indices=None, **_):
        if cache is not None or output_final_state or cu_seqlens is not None:
            raise NotImplementedError("the CPU fallback covers stateless full-sequence calls only")
        if mask is not None:
            x = x * mask.unsqueeze(-1)
        width = self.kernel_size[0]
        y = F.conv1d(x.transpose(1, 2), self.weight, self.bias, groups=self.groups, padding=width - 1)
        y = y[..., : x.shape[1]].transpose(1, 2)
        if residual is not None:
            y = y + residual
        if self.activation is not None:
            y = F.silu(y)
        return y, None

    def swiglu_linear_forward(self, x, y, weight, bias):
        z = (F.silu(x.float()) * y.float()).to(x.dtype)
        return F.linear(z, weight, bias)

    gdp.chunk_gated_delta_product = chunk_gated_delta_product_cpu
    layernorm.RMSNorm.forward = rms_norm_forward
    fused_norm_gate.FusedRMSNormGated.forward = rms_norm_gated_forward
    conv_ops.ShortConvolution.forward = short_conv_forward
    mlp.SwiGLULinear.forward = swiglu_linear_forward
    _INSTALLED = True

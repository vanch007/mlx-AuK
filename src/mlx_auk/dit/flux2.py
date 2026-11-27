"""MLX port of the official Flux2Edit backbone (Tencent-Hunyuan/AuK, model/flux2_edit.py and modules.py).

Module and parameter names follow upstream, so the converted checkpoint loads
with strict key matching. Inference uses one sample per call, so the upstream
padding masks (only needed for batches) are not reproduced.
"""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from ..config import Flux2EditConfig


def rms_norm(x: mx.array, weight: mx.array) -> mx.array:
    return mx.fast.rms_norm(x, weight, 1e-8)  # torch.nn.RMSNorm default eps


def plain_layer_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.layer_norm(x, None, None, eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return rms_norm(x, self.weight)


class ConvPositionEmbedding(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 31, groups: int = 16):
        super().__init__()
        pad = kernel_size // 2
        # upstream is Sequential(conv, Mish, conv, Mish): the convolutions sit at 0 and 2
        self.conv1d = [
            nn.Conv1d(dim, dim, kernel_size, padding=pad, groups=groups),
            nn.Identity(),
            nn.Conv1d(dim, dim, kernel_size, padding=pad, groups=groups),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        x = nn.mish(self.conv1d[0](x))
        return nn.mish(self.conv1d[2](x))


class AudioPromptEmbedding(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.conv_pos_embed = ConvPositionEmbedding(out_dim)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.linear(x)
        return self.conv_pos_embed(x) + x


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.time_mlp = [nn.Linear(freq_dim, dim), nn.Identity(), nn.Linear(dim, dim)]

    def __call__(self, t: mx.array) -> mx.array:
        half = self.freq_dim // 2
        freqs = mx.exp(mx.arange(half).astype(mx.float32) * -(math.log(10000) / (half - 1)))
        angles = 1000.0 * t.astype(mx.float32)[:, None] * freqs[None, :]
        h = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1).astype(t.dtype)
        return self.time_mlp[2](nn.silu(self.time_mlp[0](h)))


class AdaLayerNorm(nn.Module):
    def __init__(self, dim: int, chunks: int = 6):
        super().__init__()
        self.linear = nn.Linear(dim, dim * chunks)
        self.chunks = chunks

    def __call__(self, t: mx.array) -> list[mx.array]:
        return [p[:, None, :] for p in mx.split(self.linear(nn.silu(t)), self.chunks, axis=-1)]


class SwiGLUFeedForward(nn.Module):
    def __init__(self, dim: int, mult: float = 2.0):
        super().__init__()
        inner = int(dim * mult)
        self.linear_in = nn.Linear(dim, inner * 2, bias=False)
        self.linear_out = nn.Linear(inner, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        gate, value = mx.split(self.linear_in(x), 2, axis=-1)
        return self.linear_out(nn.silu(gate) * value)


def apply_rope(x: mx.array, freqs: mx.array) -> mx.array:
    """x-transformers rotary embedding: adjacent pairs are rotated. x is [B, H, N, D]."""
    pairs = x.reshape(*x.shape[:-1], -1, 2)
    rotated = mx.stack([-pairs[..., 1], pairs[..., 0]], axis=-1).reshape(x.shape)
    return x * mx.cos(freqs) + rotated * mx.sin(freqs)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, joint: bool = False):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        inner = heads * dim_head
        self.to_qkv = nn.Linear(dim, 3 * inner)
        self.q_norm = RMSNorm(dim_head)
        self.k_norm = RMSNorm(dim_head)
        self.to_out = [nn.Linear(inner, dim)]
        if joint:
            self.to_qkv_c = nn.Linear(dim, 3 * inner)
            self.c_q_norm = RMSNorm(dim_head)
            self.c_k_norm = RMSNorm(dim_head)
            self.to_out_c = nn.Linear(inner, dim)

    def _project(self, x, layer, q_norm, k_norm, rope):
        B, N, _ = x.shape
        q, k, v = (
            part.reshape(B, N, self.heads, self.dim_head).transpose(0, 2, 1, 3)
            for part in mx.split(layer(x), 3, axis=-1)
        )
        return apply_rope(q_norm(q), rope), apply_rope(k_norm(k), rope), v

    def _attend(self, q, k, v):
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.dim_head**-0.5)
        B, _, N, _ = out.shape
        return out.transpose(0, 2, 1, 3).reshape(B, N, -1)

    def __call__(self, x, rope, c=None, c_rope=None):
        q, k, v = self._project(x, self.to_qkv, self.q_norm, self.k_norm, rope)
        if c is None:
            return self.to_out[0](self._attend(q, k, v))
        cq, ck, cv = self._project(c, self.to_qkv_c, self.c_q_norm, self.c_k_norm, c_rope)
        # joint attention order: audio first, then text
        out = self._attend(
            mx.concatenate([q, cq], axis=2), mx.concatenate([k, ck], axis=2), mx.concatenate([v, cv], axis=2)
        )
        n = x.shape[1]
        return self.to_out[0](out[:, :n]), self.to_out_c(out[:, n:])


class MMDiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, ff_mult: float):
        super().__init__()
        self.attn_norm_c = AdaLayerNorm(dim)
        self.attn_norm_x = AdaLayerNorm(dim)
        self.attn = Attention(dim, heads, dim_head, joint=True)
        self.ff_c = SwiGLUFeedForward(dim, ff_mult)
        self.ff_x = SwiGLUFeedForward(dim, ff_mult)

    def __call__(self, x, c, t, rope, c_rope):
        c_shift, c_scale, c_gate, c_shift_ff, c_scale_ff, c_gate_ff = self.attn_norm_c(t)
        x_shift, x_scale, x_gate, x_shift_ff, x_scale_ff, x_gate_ff = self.attn_norm_x(t)
        x_attn, c_attn = self.attn(
            plain_layer_norm(x) * (1 + x_scale) + x_shift,
            rope,
            c=plain_layer_norm(c) * (1 + c_scale) + c_shift,
            c_rope=c_rope,
        )
        c = c + c_gate * c_attn
        c = c + c_gate_ff * self.ff_c(plain_layer_norm(c) * (1 + c_scale_ff) + c_shift_ff)
        x = x + x_gate * x_attn
        x = x + x_gate_ff * self.ff_x(plain_layer_norm(x) * (1 + x_scale_ff) + x_shift_ff)
        return c, x


class DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, ff_mult: float):
        super().__init__()
        self.attn_norm = AdaLayerNorm(dim)
        self.attn = Attention(dim, heads, dim_head)
        self.ff = SwiGLUFeedForward(dim, ff_mult)

    def __call__(self, x, t, rope):
        shift, scale, gate, shift_ff, scale_ff, gate_ff = self.attn_norm(t)
        x = x + gate * self.attn(plain_layer_norm(x) * (1 + scale) + shift, rope)
        return x + gate_ff * self.ff(plain_layer_norm(x) * (1 + scale_ff) + shift_ff)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.inv_freq = 1.0 / (10000 ** (mx.arange(0, dim, 2).astype(mx.float32) / dim))

    def __call__(self, positions: mx.array) -> mx.array:
        angles = positions.astype(mx.float32)[:, None] * self.inv_freq[None, :]
        return mx.repeat(angles, 2, axis=-1)


class Flux2Edit(nn.Module):
    def __init__(self, cfg: Flux2EditConfig):
        super().__init__()
        self.cfg = cfg
        dim = cfg.dim
        self.time_embed = TimestepEmbedding(dim)
        self.txt_norm = RMSNorm(dim)
        self.txt_proj = nn.Linear(cfg.text_hidden_dim, dim)
        self.audio_embed = AudioPromptEmbedding(cfg.latent_dim, dim)
        self.rotary_embed = RotaryEmbedding(cfg.dim_head)
        self.transformer_blocks = [
            MMDiTBlock(dim, cfg.heads, cfg.dim_head, cfg.ff_mult) for _ in range(cfg.num_layers)
        ]
        self.single_transformer_blocks = [
            DiTBlock(dim, cfg.heads, cfg.dim_head, cfg.ff_mult) for _ in range(cfg.num_single_layers)
        ]
        self.norm_out = AdaLayerNorm(dim, chunks=2)
        self.proj_out = nn.Linear(dim, cfg.latent_dim)

    def project_text(self, text: mx.array) -> mx.array:
        return self.txt_norm(self.txt_proj(text))

    def __call__(self, x, text, time, ref=None, drop_audio_cond=False, drop_text=False, ref_gap=0):
        """Velocity for the noised target ``x`` [B, N, D]; ``text`` is the fused encoder output.

        ``ref_gap`` counts prompt frames the VAE produced beyond the prompt length.
        Upstream masks them out of attention but they still occupy rotary positions,
        so here they are dropped from ``ref`` and the target positions skip them.
        """
        if time.ndim == 0:
            time = mx.broadcast_to(time, (x.shape[0],))
        t = self.time_embed(time)
        c = self.project_text(text)
        if drop_text:
            c = mx.zeros_like(c)
        # prompt and target are embedded separately (each gets its own convolution), then joined
        audio = self.audio_embed(x)
        prompt_len = 0
        if ref is not None and ref.shape[1] > 0:
            if drop_audio_cond:
                ref = mx.zeros_like(ref)
            ref_emb = self.audio_embed(ref)
            prompt_len = ref_emb.shape[1]
            audio = mx.concatenate([ref_emb, audio], axis=1)
        text_len = c.shape[1]
        audio_pos = mx.arange(audio.shape[1])
        if ref_gap:
            audio_pos = mx.where(audio_pos < prompt_len, audio_pos, audio_pos + ref_gap)
        rope_audio = self.rotary_embed(audio_pos)
        rope_text = self.rotary_embed(mx.arange(text_len))
        for block in self.transformer_blocks:
            c, audio = block(audio, c, t, rope_audio, rope_text)
        joint = mx.concatenate([c, audio], axis=1)
        # the joined stream counts text first, then audio
        joint_pos = mx.arange(joint.shape[1])
        if ref_gap:
            joint_pos = mx.where(joint_pos < text_len + prompt_len, joint_pos, joint_pos + ref_gap)
        rope = self.rotary_embed(joint_pos)
        for block in self.single_transformer_blocks:
            joint = block(joint, t, rope)
        out = joint[:, text_len + prompt_len :]
        scale, shift = self.norm_out(t)
        return self.proj_out(plain_layer_norm(out) * (1 + scale) + shift)

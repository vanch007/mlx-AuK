"""MLX port of the official BigVGAN-Flow VAE (inference parts: encoder and decoder).

Arrays are channels-last [B, T, C]. Parameter names follow upstream with weight
normalisation folded in, as in the converted checkpoint. The training-only
coupling flow is not part of inference.
"""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from ..config import BigVGANConfig


class Conv1d_S(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int = 1):
        super().__init__()
        self.layer = nn.Conv1d(in_ch, out_ch, kernel, stride=stride, padding=(kernel - 1) // 2)

    def __call__(self, x):
        return self.layer(x)


class ResStack(nn.Module):
    def __init__(self, channels: int, nums: int = 6, base: int = 2):
        super().__init__()
        # upstream Sequential(LeakyReLU, conv, LeakyReLU, conv): convolutions at 1 and 3
        self.layers = [
            [
                nn.Identity(),
                nn.Conv1d(channels, channels, 3, padding=base**i, dilation=base**i),
                nn.Identity(),
                nn.Conv1d(channels, channels, 3, padding=1),
            ]
            for i in range(nums)
        ]

    def __call__(self, x):
        for layer in self.layers:
            h = layer[1](nn.leaky_relu(x, 0.01))
            x = x + layer[3](nn.leaky_relu(h, 0.01))
        return x


class Encoder(nn.Module):
    def __init__(self, cfg: BigVGANConfig):
        super().__init__()
        channels = list(cfg.downsample_channels)
        layers: list[nn.Module] = [Conv1d_S(1, channels[0], 3), nn.LeakyReLU(0.2)]
        for in_ch, out_ch, factor in zip(channels[:-1], channels[1:], cfg.downsample_rates):
            layers += [Conv1d_S(in_ch, out_ch, factor * 2, stride=factor), ResStack(out_ch), nn.LeakyReLU(0.2)]
        layers.append(Conv1d_S(channels[-1], cfg.latent_dim * 2, 3))
        self.generator = layers

    def __call__(self, x):
        for layer in self.generator:
            x = layer(x)
        return x


class SnakeBeta(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = mx.zeros((channels,))
        self.beta = mx.zeros((channels,))

    def __call__(self, x):
        alpha = mx.exp(self.alpha)
        beta = mx.exp(self.beta)
        return x + (1.0 / (beta + 1e-9)) * mx.square(mx.sin(x * alpha))


class _Filter(nn.Module):
    def __init__(self, kernel: int = 12):
        super().__init__()
        self.filter = mx.zeros((1, 1, kernel))


class UpSample(_Filter):
    """Anti-aliased 2x upsampling (non-causal, replicate padded).

    Upstream pads 5 samples each side, applies a stride-2 transposed convolution
    with the 12-tap filter and trims 15 samples per side. Written here in
    polyphase form: each output phase is a 6-tap sum over neighbouring inputs.
    """

    def __call__(self, x):
        B, T, C = x.shape
        padded = mx.concatenate([mx.repeat(x[:, :1], 8, axis=1), x, mx.repeat(x[:, -1:], 8, axis=1)], axis=1)
        taps = 2.0 * self.filter.reshape(12).astype(x.dtype)
        phases = []
        for phase in (0, 1):
            # output 2n+phase sums filter[2k + 1 + phase - 2*j] over the inputs around n
            total = 0
            for offset in range(-3, 5):
                index = 15 + phase - 2 * (5 + offset)
                if 0 <= index < 12:
                    start = 8 + offset
                    total = total + taps[index] * padded[:, start : start + T]
            phases.append(total)
        return mx.stack(phases, axis=2).reshape(B, 2 * T, C)


class LowPass(_Filter):
    """Causal low-pass filter with stride 2."""

    def __call__(self, x):
        B, T, C = x.shape
        padded = mx.concatenate([mx.repeat(x[:, :1], 11, axis=1), x], axis=1)
        weight = mx.broadcast_to(self.filter.reshape(1, 12, 1).astype(x.dtype), (C, 12, 1))
        return mx.conv1d(padded, weight, stride=2, groups=C)


class DownSample(nn.Module):
    def __init__(self):
        super().__init__()
        self.lowpass = LowPass()

    def __call__(self, x):
        return self.lowpass(x)


class Activation1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.act = SnakeBeta(channels)
        self.upsample = UpSample()
        self.downsample = DownSample()

    def __call__(self, x):
        return self.downsample(self.act(self.upsample(x)))


class CausalConv1d(nn.Conv1d):
    def __init__(self, in_ch, out_ch, kernel, dilation=1, bias=True):
        super().__init__(in_ch, out_ch, kernel, dilation=dilation, bias=bias)
        self.left = dilation * (kernel - 1)

    def __call__(self, x):
        return super().__call__(mx.pad(x, [(0, 0), (self.left, 0), (0, 0)]))


class AMPBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilations):
        super().__init__()
        self.convs1 = [CausalConv1d(channels, channels, kernel, dilation=d) for d in dilations]
        self.convs2 = [CausalConv1d(channels, channels, kernel) for _ in dilations]
        self.activations = [Activation1d(channels) for _ in range(2 * len(dilations))]

    def __call__(self, x):
        for i, (c1, c2) in enumerate(zip(self.convs1, self.convs2)):
            h = c1(self.activations[2 * i](x))
            x = c2(self.activations[2 * i + 1](h)) + x
        return x


class BigVGANFlowVAE(nn.Module):
    def __init__(self, cfg: BigVGANConfig):
        super().__init__()
        self.cfg = cfg
        self.hop_size = math.prod(cfg.downsample_rates)
        self.global_mean = mx.zeros((cfg.latent_dim,))
        self.global_log_std = mx.ones((cfg.latent_dim,))
        self.audio_encoder = Encoder(cfg)
        initial = cfg.upsample_initial_channel
        self.conv_pre = nn.Conv1d(cfg.latent_dim, initial, 7, padding=3)
        self.ups = [
            [nn.ConvTranspose1d(initial // 2**i, initial // 2 ** (i + 1), k, stride=u)]
            for i, (u, k) in enumerate(zip(cfg.upsample_rates, cfg.upsample_kernel_sizes))
        ]
        self.num_kernels = len(cfg.resblock_kernel_sizes)
        self.resblocks = []
        for i in range(len(cfg.upsample_rates)):
            channels = initial // 2 ** (i + 1)
            for kernel, dilations in zip(cfg.resblock_kernel_sizes, cfg.resblock_dilation_sizes):
                self.resblocks.append(AMPBlock(channels, kernel, dilations))
        self.activation_post = Activation1d(channels)
        self.conv_post = CausalConv1d(channels, 1, 7, bias=False)

    def encode(self, wav: mx.array, noise: mx.array | None = None) -> mx.array:
        """Mono waveform [B, T] -> normalised latent [B, frames, D].

        Like upstream, the latent is sampled from the posterior; pass ``noise``
        (same shape as the mean) to make it deterministic.
        """
        stats = self.audio_encoder(wav[:, :, None])
        mean, log_std = mx.split(stats, 2, axis=-1)
        if noise is None:
            noise = mx.random.normal(mean.shape)
        latent = mean + noise * mx.exp(log_std)
        return (latent - self.global_mean) / mx.sqrt(self.global_log_std)

    def decode(self, latent: mx.array) -> mx.array:
        """Normalised latent [B, frames, D] -> waveform [B, samples]."""
        x = self.conv_pre(latent * mx.sqrt(self.global_log_std) + self.global_mean)
        for i, (up,) in enumerate(self.ups):
            x = up(x)[:, : -self.cfg.upsample_rates[i]]  # causal transposed convolution
            blocks = self.resblocks[i * self.num_kernels : (i + 1) * self.num_kernels]
            x = sum(block(x) for block in blocks) / self.num_kernels
            mx.eval(x)
        x = self.conv_post(self.activation_post(x))
        return mx.clip(x, -1.0, 1.0)[:, :, 0]

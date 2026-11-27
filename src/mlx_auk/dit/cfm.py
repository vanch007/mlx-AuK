"""Flow-matching sampler and encoder-layer fusion (official model/cfm_edit.py)."""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn


def fuse_layers(hidden_states: list[mx.array], layer_weights: mx.array, layer_scale: mx.array) -> mx.array:
    """Softmax-weighted average of the layer-normalised encoder layers (embedding output excluded)."""
    weights = mx.softmax(layer_weights.astype(mx.float32), axis=0)
    fused = None
    for weight, state in zip(weights, hidden_states):
        normed = weight * mx.fast.layer_norm(state.astype(mx.float32), None, None, 1e-5)
        fused = normed if fused is None else fused + normed
    return fused * layer_scale.astype(mx.float32)


def time_grid(steps: int, sway: float | None = -1.0, t_grid: list[float] | None = None) -> list[float]:
    if t_grid is not None:
        return list(t_grid)
    grid = [i / steps for i in range(steps + 1)]
    if sway is not None:
        grid = [t + sway * (math.cos(math.pi / 2 * t) - 1 + t) for t in grid]
    return grid


def sample(
    transformer: nn.Module,
    text: mx.array,
    ref: mx.array | None,
    noise: mx.array,
    grid: list[float],
    cfg_strength: float,
    ref_gap: int = 0,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Euler integration from ``noise`` [1, N, D] to the target latent.

    The transformer runs in ``dtype`` (upstream autocasts to bf16 on CUDA); the
    ODE state stays float32.
    """
    x = noise.astype(mx.float32)
    text = text.astype(dtype)
    ref = None if ref is None else ref.astype(dtype)
    for t0, t1 in zip(grid[:-1], grid[1:]):
        t = mx.array(t0, dtype=dtype)
        state = x.astype(dtype)
        velocity = transformer(state, text, t, ref=ref, ref_gap=ref_gap)
        if cfg_strength >= 1e-5:
            unconditional = transformer(
                state, text, t, ref=ref, drop_audio_cond=True, drop_text=True, ref_gap=ref_gap
            )
            velocity = velocity.astype(mx.float32)
            velocity = velocity + (velocity - unconditional.astype(mx.float32)) * cfg_strength
        x = x + velocity * (t1 - t0)
        mx.eval(x)
    return x

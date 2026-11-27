"""Weight-free checks. Numerical parity with upstream lives in scripts/parity.py."""
import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlx_auk.config import Flux2EditConfig
from mlx_auk.dit.cfm import fuse_layers, sample, time_grid
from mlx_auk.dit.flux2 import Flux2Edit


def tiny():
    return Flux2Edit(Flux2EditConfig(dim=64, heads=4, dim_head=16, num_layers=1, num_single_layers=1,
                                     latent_dim=8, text_hidden_dim=32))


def test_velocity_has_target_shape_with_and_without_prompt():
    model = tiny()
    x, text, ref = mx.random.normal((1, 7, 8)), mx.random.normal((1, 5, 32)), mx.random.normal((1, 3, 8))
    assert model(x, text, mx.array(0.5)).shape == (1, 7, 8)
    assert model(x, text, mx.array(0.5), ref=ref, ref_gap=1).shape == (1, 7, 8)


def test_sway_grid_keeps_endpoints_and_is_increasing():
    grid = time_grid(32, -1.0)
    assert abs(grid[0]) < 1e-9 and abs(grid[-1] - 1.0) < 1e-9
    assert all(b > a for a, b in zip(grid, grid[1:]))


def test_sample_and_fusion_shapes():
    model = tiny()
    latent = sample(model, mx.random.normal((1, 5, 32)), None, mx.random.normal((1, 6, 8)), time_grid(2), 2.0)
    assert latent.shape == (1, 6, 8)
    fused = fuse_layers([mx.ones((1, 5, 32))] * 3, mx.zeros((3,)), mx.ones((1,)))
    assert fused.shape == (1, 5, 32)

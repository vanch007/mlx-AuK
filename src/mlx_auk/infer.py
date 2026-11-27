"""AuK inference in MLX: Qwen2.5-Omni thinker -> Flux2Edit flow matching -> BigVGAN-Flow VAE.

Follows the official infer_auk.py. PyTorch is used only for audio resampling
(torchaudio, as upstream) and by the Hugging Face processor utilities.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import soundfile as sf

from .anchoring import adapt_edit_instruction
from .config import BigVGANConfig, Flux2EditConfig
from .dit.cfm import fuse_layers, sample, time_grid
from .dit.flux2 import Flux2Edit
from .thinker.encoder import ConditionBuilder, load_thinker
from .vae.vae import BigVGANFlowVAE

ROOT = Path(__file__).resolve().parents[2]
FLASH_T_GRID = [0.0, 0.07612049579620361, 0.2928932309150696, 0.6173166036605835, 1.0]
NO_PROMPT_TAG = "|<no_prompt_audio>|"


def quantize_transformer(model: Flux2Edit, bits: int, group_size: int = 64) -> None:
    """Quantise the linear layers inside the transformer blocks; embeddings and output stay as stored."""
    nn.quantize(model, group_size=group_size, bits=bits,
                class_predicate=lambda name, module: isinstance(module, nn.Linear) and "transformer_blocks." in name)


def estimate_spoken_duration(ref_seconds: float, ref_text: str, gen_text: str, speed: float = 1.0) -> float:
    """Official rule: scale the prompt length by the UTF-8 byte ratio of the two texts."""
    return ref_seconds * len(gen_text.encode("utf-8")) / max(1, len(ref_text.encode("utf-8"))) / speed


class AukInfer:
    def __init__(
        self,
        model_dir: str | Path | None = None,
        thinker_dir: str | Path | None = None,
        encoder_bits: int | None = None,
        dit_bits: int | None = None,
        variant: str = "base",
        device: str | None = None,  # accepted for older callers; MLX picks the device
    ):
        model_dir = Path(model_dir or ROOT / ("models/AuK-Flash-bf16" if variant == "flash" else "models/AuK-Base-bf16"))
        thinker_dir = Path(thinker_dir or ROOT / "models/Qwen2.5-Omni-3B-Thinker-bf16")
        config = json.loads((model_dir / "config.json").read_text())
        self.is_flash = bool(config.get("is_flash"))
        self.sample_rate = BigVGANConfig().target_sample_rate
        self.hop = BigVGANConfig().downsample_rate

        weights = mx.load(str(model_dir / "dit.safetensors"))
        self.layer_weights = weights.pop("layer_weights")
        self.layer_scale = weights.pop("layer_scale")
        weights = {k.removeprefix("transformer."): v for k, v in weights.items()}
        self.transformer = Flux2Edit(Flux2EditConfig())
        quantization = config.get("quantization")
        if quantization:  # pre-quantised folder (scripts/quantize.py)
            quantize_transformer(self.transformer, quantization["bits"], quantization["group_size"])
        self.transformer.load_weights(list(weights.items()), strict=True)
        if dit_bits and not quantization:
            quantize_transformer(self.transformer, dit_bits)
        self.vae = BigVGANFlowVAE(BigVGANConfig())
        self.vae.load_weights(str(model_dir / "vae.safetensors"), strict=True)
        self.thinker = load_thinker(thinker_dir, quantize_bits=encoder_bits)
        self.conditions = ConditionBuilder(thinker_dir)
        mx.eval(self.transformer.parameters(), self.vae.parameters())

    def _load_audio(self, source) -> np.ndarray:
        if isinstance(source, (str, Path)):
            wav, sr = sf.read(str(source), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
        else:
            wav, sr = source
            wav = np.asarray(wav, dtype=np.float32)
            wav = wav.mean(axis=0) if wav.ndim == 2 else wav
        if sr != self.sample_rate:
            import torch
            import torchaudio

            wav = torchaudio.transforms.Resample(sr, self.sample_rate)(torch.from_numpy(np.array(wav))).numpy()
        return wav

    def encode_condition(self, messages: list[dict]) -> mx.array:
        ids, mels = self.conditions(messages)
        states = self.thinker(ids, mels, dtype=mx.bfloat16)
        fused = fuse_layers(states, self.layer_weights, self.layer_scale)
        mx.eval(fused)
        return fused

    def generate(
        self,
        messages: list[dict],
        *,
        audio=None,
        gen_seconds: float | None = None,
        spoken_text: str | None = None,
        nfe: int = 32,
        cfg_strength: float = 2.0,
        sway: float | None = -1.0,
        seed: int | None = None,
        anchor_edits: bool = False,
    ) -> tuple[np.ndarray, int, dict[str, float]]:
        """Run one instruction. ``messages`` is the official ChatML list; any prompt audio
        goes in a ``{"type": "audio"}`` item. ``anchor_edits`` turns on this port's
        optional instruction rewriting for content edits (not part of upstream)."""
        started = time.perf_counter()
        messages = [
            {**m, "content": [dict(c) for c in m["content"]]} if isinstance(m.get("content"), list) else dict(m)
            for m in messages
        ]
        items = [c for m in messages if m.get("role") == "user" for c in m["content"]]
        if anchor_edits:
            for c in items:
                if c.get("type") == "text":
                    c["text"] = adapt_edit_instruction(c["text"], spoken_text=spoken_text)
        if audio is None:
            audio = next((c.get("audio") or c.get("audio_url") for c in items if c.get("type") == "audio"), None)
        if audio is None:
            if gen_seconds is None:
                raise ValueError("gen_seconds is required without prompt audio")
            for c in items:
                if c.get("type") == "text" and not c["text"].endswith(NO_PROMPT_TAG):
                    c["text"] += NO_PROMPT_TAG
        if seed is not None:
            mx.random.seed(seed)

        ref, ref_len, gap = None, 0, 0
        if audio is not None:
            wav = self._load_audio(audio)
            ref_len = len(wav) // self.hop
            latent = self.vae.encode(mx.array(wav[None]))
            ref_len = min(ref_len, latent.shape[1])
            gap = latent.shape[1] - ref_len
            ref = latent[:, :ref_len]
            mx.eval(ref)
        if gen_seconds is not None:
            frames = max(1, math.ceil(gen_seconds * self.sample_rate / self.hop))
        else:
            frames = max(1, ref_len)

        condition = self.encode_condition(messages)
        if self.is_flash:
            grid, cfg_strength = FLASH_T_GRID, 0.0
        else:
            grid = time_grid(nfe, sway)
        noise = mx.random.normal((1, frames, 64))
        latent = sample(self.transformer, condition, ref, noise, grid, cfg_strength, ref_gap=gap)
        if not mx.all(mx.isfinite(latent)).item():
            raise RuntimeError("generated latent contains NaN/Inf")
        wav = self.vae.decode(latent)[0]
        mx.eval(wav)
        out = np.array(wav.astype(mx.float32))
        latency = time.perf_counter() - started
        duration = len(out) / self.sample_rate
        return out, self.sample_rate, {
            "latency": latency,
            "audio_duration": duration,
            "target_seconds": frames * self.hop / self.sample_rate,
            "rtf": latency / duration,
            "sample_rate": self.sample_rate,
        }


def save_audio(waveform: np.ndarray, sample_rate: int, output_path: str):
    Path(output_path).resolve().parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, waveform, sample_rate)

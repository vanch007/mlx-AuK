"""MLX port of the Qwen2.5-Omni-3B thinker as AuK uses it: audio tower + 36-layer text model.

Only the hidden states are needed. Weights come from
mlx-community/Qwen2.5-Omni-3B-Thinker-* (``thinker.audio_tower.*`` and
``thinker.model.*``). One sample per call and no image/video input, so the
position ids are the plain 0..N-1 sequence (the three M-RoPE axes coincide).
Tokenisation and log-mel features use the official Hugging Face processor.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


class AudioAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def __call__(self, x, mask):
        B, N, D = x.shape
        q, k, v = (
            layer(x).reshape(B, N, self.heads, -1).transpose(0, 2, 1, 3)
            for layer in (self.q_proj, self.k_proj, self.v_proj)
        )
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=(D // self.heads) ** -0.5, mask=mask)
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(B, N, D))


class AudioLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int):
        super().__init__()
        self.self_attn = AudioAttention(dim, heads)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn)
        self.fc2 = nn.Linear(ffn, dim)
        self.final_layer_norm = nn.LayerNorm(dim)

    def __call__(self, x, mask):
        x = x + self.self_attn(self.self_attn_layer_norm(x), mask)
        return x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))


class AudioTower(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["d_model"]
        self.dim = dim
        self.window = cfg["n_window"] * 2
        self.conv1 = nn.Conv1d(cfg["num_mel_bins"], dim, 3, padding=1)
        self.conv2 = nn.Conv1d(dim, dim, 3, stride=2, padding=1)
        self.layers = [
            AudioLayer(dim, cfg["encoder_attention_heads"], cfg["encoder_ffn_dim"])
            for _ in range(cfg["encoder_layers"])
        ]
        self.ln_post = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, cfg["output_dim"])

    def _positions(self, length: int) -> mx.array:
        half = self.dim // 2
        inv = mx.exp(-(math.log(10000) / (half - 1)) * mx.arange(half).astype(mx.float32))
        angles = mx.arange(length).astype(mx.float32)[:, None] * inv[None, :]
        return mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=1)

    def __call__(self, mel: mx.array) -> mx.array:
        """``mel`` [frames, bins] of one clip -> [audio tokens, output_dim].

        The clip is cut into windows that are convolved and attended separately.
        """
        total = mel.shape[0]
        chunks = []
        for start in range(0, total, self.window):
            piece = mel[start : start + self.window][None]
            h = nn.gelu(self.conv1(piece))
            h = nn.gelu(self.conv2(h))
            chunks.append(h + self._positions(h.shape[1])[None])
        outputs = []
        for h in chunks:
            for layer in self.layers:
                h = layer(h, None)
            mx.eval(h)
            outputs.append(h[0])
        h = mx.concatenate(outputs, axis=0)
        pooled = (h.shape[0] - 2) // 2 + 1
        h = (h[0 : 2 * pooled : 2] + h[1 : 2 * pooled : 2]) / 2
        return self.proj(self.ln_post(h))


class TextAttention(nn.Module):
    def __init__(self, cfg: dict, theta: float):
        super().__init__()
        dim = cfg["hidden_size"]
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.head_dim = dim // self.heads
        self.theta = theta
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, self.kv_heads * self.head_dim)
        self.v_proj = nn.Linear(dim, self.kv_heads * self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def __call__(self, x):
        B, N, D = x.shape
        q = self.q_proj(x).reshape(B, N, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, N, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, N, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.theta, scale=1.0, offset=0)
        repeat = self.heads // self.kv_heads
        k = mx.repeat(k, repeat, axis=1)
        v = mx.repeat(v, repeat, axis=1)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5, mask="causal")
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, N, D))


class TextMLP(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, inner, bias=False)
        self.up_proj = nn.Linear(dim, inner, bias=False)
        self.down_proj = nn.Linear(inner, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TextLayer(nn.Module):
    def __init__(self, cfg: dict, theta: float):
        super().__init__()
        self.self_attn = TextAttention(cfg, theta)
        self.mlp = TextMLP(cfg["hidden_size"], cfg["intermediate_size"])
        self.input_layernorm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])
        self.post_attention_layernorm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])

    def __call__(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class TextModel(nn.Module):
    def __init__(self, cfg: dict, theta: float):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = [TextLayer(cfg, theta) for _ in range(cfg["num_hidden_layers"])]
        self.norm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])


class Thinker(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        thinker = config.get("thinker_config", config)
        text = thinker.get("text_config", thinker)
        rope = text.get("rope_parameters") or {}
        theta = float(rope.get("rope_theta") or text["rope_theta"])
        self.audio_token_id = thinker.get("audio_token_index", thinker.get("audio_token_id"))
        self.audio_tower = AudioTower(thinker["audio_config"])
        self.model = TextModel(text, theta)

    def __call__(self, input_ids: mx.array, mels: list[mx.array], dtype=mx.float32) -> list[mx.array]:
        """Hidden states of every decoder layer; the last one is after the final norm."""
        h = self.model.embed_tokens(input_ids).astype(dtype)
        if mels:
            audio = mx.concatenate([self.audio_tower(mel) for mel in mels], axis=0).astype(h.dtype)
            positions = [i for i, token in enumerate(input_ids[0].tolist()) if token == self.audio_token_id]
            if len(positions) != audio.shape[0]:
                raise ValueError(f"{len(positions)} audio placeholders but {audio.shape[0]} audio features")
            h[0, mx.array(positions)] = audio
        states = []
        for layer in self.model.layers:
            h = layer(h)
            mx.eval(h)
            states.append(h)
        states[-1] = self.model.norm(states[-1])
        return states


def load_thinker(path: str | Path, quantize_bits: int | None = None) -> Thinker:
    """Load a converted thinker folder; quantised folders carry ``quantization`` in config.json."""
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    model = Thinker(config)
    weights = {}
    for file in sorted(path.glob("*.safetensors")):
        if not file.name.startswith("._"):
            weights.update(mx.load(str(file)))
    weights = {k.removeprefix("thinker."): v for k, v in weights.items()}
    quantization = config.get("quantization")
    if quantization:
        nn.quantize(
            model,
            group_size=quantization.get("group_size", 64),
            bits=quantization["bits"],
            class_predicate=lambda name, module: f"{name}.scales" in weights,
        )
    model.load_weights(list(weights.items()), strict=True)
    if quantize_bits and not quantization:
        nn.quantize(model, group_size=64, bits=quantize_bits, class_predicate=lambda n, m: isinstance(m, nn.Linear) and ".layers." in n)
    mx.eval(model.parameters())
    model.eval()
    return model


class ConditionBuilder:
    """Official processor: chat template, tokens and log-mel features."""

    def __init__(self, path: str | Path):
        from transformers import Qwen2_5OmniProcessor

        self.processor = Qwen2_5OmniProcessor.from_pretrained(str(path))

    def __call__(self, messages: list[dict]) -> tuple[mx.array, list[mx.array]]:
        text = self.processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
        has_audio = any(
            isinstance(c, dict) and c.get("type") == "audio" for m in messages for c in m["content"]
        )
        if has_audio:
            from qwen_omni_utils import process_mm_info

            audios, images, videos = process_mm_info([messages], use_audio_in_video=True)
            inputs = self.processor(
                text=text, audio=audios, images=images, videos=videos, padding=True,
                return_tensors="np", use_audio_in_video=True,
            )
        else:
            inputs = self.processor(text=text, padding=True, return_tensors="np")
        ids = mx.array(inputs["input_ids"])
        mels = []
        if "input_features" in inputs:
            for features, mask in zip(inputs["input_features"], inputs["feature_attention_mask"]):
                frames = int(mask.sum())
                mels.append(mx.array(features[:, :frames].T))
        return ids, mels

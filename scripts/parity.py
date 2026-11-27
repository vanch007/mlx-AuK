#!/usr/bin/env python3
"""Compare the MLX modules with the official PyTorch code on the same weights and inputs (fp32, CPU).

usage: parity.py vae|dit|thinker
Needs the official sources in third_party/AuK/src and the converted weights in models/.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/AuK/src")]
import mlx.core as mx
import torch
from mlx.utils import tree_map

AUK = ROOT / "models/AuK-Base-bf16"
THINKER = ROOT / "models/Qwen2.5-Omni-3B-Thinker-bf16"


def rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def to_np(x: mx.array) -> np.ndarray:
    return np.array(x.astype(mx.float32))


def fp32(model):
    model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))
    return model


def torch_state(path, transposed=()):
    out = {}
    for key, value in mx.load(str(path)).items():
        tensor = torch.from_numpy(to_np(value).copy())
        if tensor.ndim == 3 and key.endswith(".weight"):
            tensor = tensor.permute(2, 0, 1) if key.startswith(transposed) else tensor.permute(0, 2, 1)
        out[key] = tensor.contiguous()
    return out


def check_vae():
    from auk.model.vae.bigvgan_flow_vae import BigVGANFlowVAE as TorchVAE, BigVGANFlowVAEConfig
    from mlx_auk.config import BigVGANConfig
    from mlx_auk.vae.vae import BigVGANFlowVAE

    cfg = json.loads((AUK / "config.json").read_text())["vae"]
    reference = TorchVAE(BigVGANFlowVAEConfig.from_dict(cfg))
    for module in reference.modules():
        if hasattr(module, "weight_g"):
            torch.nn.utils.remove_weight_norm(module)
        elif hasattr(module, "parametrizations"):
            torch.nn.utils.parametrize.remove_parametrizations(module, "weight")
    state = torch_state(AUK / "vae.safetensors", transposed=("ups.",))
    missing, unexpected = reference.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("flow.")]
    print("torch load: missing", missing[:5], "unexpected", unexpected[:5])
    assert not missing and not unexpected
    reference.eval()
    model = fp32(BigVGANFlowVAE(BigVGANConfig()))
    model.load_weights(str(AUK / "vae.safetensors"), strict=True)
    fp32(model)

    rng = np.random.default_rng(0)
    wav = (0.2 * rng.standard_normal((1, 24000))).astype(np.float32)
    noise = rng.standard_normal((1, 50, 64)).astype(np.float32)
    with torch.no_grad():
        stats = reference.audio_encoder(torch.from_numpy(wav)[:, None])
        mean, log_std = stats.chunk(2, 1)
        ref_latent = (mean + torch.from_numpy(noise).transpose(1, 2)[..., : mean.shape[-1]] * torch.exp(log_std)).transpose(1, 2)
        ref_latent = (ref_latent - reference.global_mean) / torch.sqrt(reference.global_log_std)
        ref_wav = reference.inference_from_latents(reference.denormalize(ref_latent).transpose(1, 2))[:, 0]
    latent = model.encode(mx.array(wav), mx.array(noise[:, : ref_latent.shape[1]]))
    print("encode relL2", rel(to_np(latent), ref_latent.numpy()), latent.shape)
    out = model.decode(mx.array(ref_latent.numpy()))
    print("decode relL2", rel(to_np(out), ref_wav.numpy()), out.shape)


def check_dit():
    from auk.model.cfm_edit import CFMEdit  # noqa: F401  (import check)
    from auk.model.flux2_edit import Flux2Edit as TorchDiT
    from mlx_auk.config import Flux2EditConfig
    from mlx_auk.dit.cfm import sample, time_grid
    from mlx_auk.dit.flux2 import Flux2Edit

    arch = dict(json.loads((AUK / "config.json").read_text())["arch"])
    state = torch_state(AUK / "dit.safetensors")
    state = {k.removeprefix("transformer."): v for k, v in state.items() if not k.startswith("layer_")}
    reference = TorchDiT(**arch)
    missing, unexpected = reference.load_state_dict(state, strict=False)
    print("torch load: missing", missing[:5], "unexpected", unexpected[:5])
    assert not missing and not unexpected
    reference.eval()
    model = Flux2Edit(Flux2EditConfig())
    weights = {k.removeprefix("transformer."): v for k, v in mx.load(str(AUK / "dit.safetensors")).items()
               if not k.startswith("layer_")}
    model.load_weights(list(weights.items()), strict=True)
    fp32(model)

    rng = np.random.default_rng(0)
    x, ref, text = (rng.standard_normal(shape).astype(np.float32) for shape in [(1, 60, 64), (1, 41, 64), (1, 30, 2048)])
    for gap in (0, 1):
        for drop in (False, True):
            mask = torch.ones(1, 41, dtype=torch.bool)
            if gap:
                mask[:, -1] = False
            with torch.no_grad():
                expected = reference(x=torch.from_numpy(x), text=torch.from_numpy(text), time=torch.tensor(0.3),
                                     ref=torch.from_numpy(ref), ref_mask=mask, drop_audio_cond=drop, drop_text=drop)
            got = model(mx.array(x), mx.array(text), mx.array(0.3), ref=mx.array(ref[:, : 41 - gap]),
                        drop_audio_cond=drop, drop_text=drop, ref_gap=gap)
            print(f"velocity relL2 gap={gap} uncond={drop}", rel(to_np(got), expected.numpy()))
    # no prompt audio (text-only instruct TTS)
    with torch.no_grad():
        expected = reference(x=torch.from_numpy(x), text=torch.from_numpy(text), time=torch.tensor(0.7),
                             ref=torch.zeros(1, 0, 64))
    print("velocity relL2 no-prompt", rel(to_np(model(mx.array(x), mx.array(text), mx.array(0.7))), expected.numpy()))
    # four guided Euler steps, same noise
    grid = time_grid(4, -1.0)
    state_t = torch.from_numpy(x)
    with torch.no_grad():
        for t0, t1 in zip(grid[:-1], grid[1:]):
            both = reference(x=state_t, text=torch.from_numpy(text), time=torch.tensor(t0, dtype=torch.float32),
                             ref=torch.from_numpy(ref), cfg_infer=True)
            cond, uncond = both.chunk(2)
            state_t = state_t + (cond + (cond - uncond) * 2.0) * (t1 - t0)
    got = sample(model, mx.array(text), mx.array(ref), mx.array(x), grid, 2.0)
    print("sampled latent relL2", rel(to_np(got), state_t.numpy()))


def check_thinker():
    from transformers import Qwen2_5OmniThinkerConfig, Qwen2_5OmniThinkerForConditionalGeneration
    from mlx_auk.dit.cfm import fuse_layers
    from mlx_auk.thinker.encoder import ConditionBuilder, load_thinker

    cfg = json.loads((THINKER / "config.json").read_text())
    builder = ConditionBuilder(THINKER)
    clip = sorted((ROOT / "third_party/AuK/assets").rglob("*.wav"))[0]
    cases = {
        "audio": [{"role": "user", "content": [
            {"type": "text", "text": 'Say the following with the same voice: "Parity check, 语音合成测试。"'},
            {"type": "audio", "audio": str(clip)}]}],
        "text-only": [{"role": "user", "content": [
            {"type": "text", "text": 'Based on the following description: "a calm male voice", '
                                     'generate speech content "Hello there.".|<no_prompt_audio>|'}]}],
    }
    inputs = {name: builder(messages) for name, messages in cases.items()}
    # a long clip crosses several attention windows
    import soundfile as sf
    wav, sr = sf.read(str(clip), dtype="float32", always_2d=True)
    repeats = int(np.ceil(19 * sr / len(wav)))
    temp = Path("/tmp") / "auk_parity_long.wav"
    sf.write(temp, np.tile(wav.mean(axis=1), repeats)[: 19 * sr], sr)
    inputs["long-audio"] = builder([{"role": "user", "content": [
        {"type": "text", "text": "Remove the noise."}, {"type": "audio", "audio": str(temp)}]}])

    weights = mx.load(str(AUK / "dit.safetensors"))
    layer_w, layer_s = weights["layer_weights"], weights["layer_scale"]

    config = Qwen2_5OmniThinkerConfig(
        text_config=cfg["text_config"], audio_config=cfg["audio_config"],
        vision_config={"depth": 1, "fullatt_block_indexes": [0]},
        audio_token_index=cfg["audio_token_index"],
    )
    # token ids of the full Qwen2.5-Omni config, so transformers computes the position ids itself
    for name, value in {"vision_start_token_id": 151652, "image_token_id": 151655, "video_token_id": 151656,
                        "position_id_per_seconds": 25, "seconds_per_chunk": 2.0}.items():
        if not hasattr(config, name):
            setattr(config, name, value)
    reference = Qwen2_5OmniThinkerForConditionalGeneration(config)
    reference.visual = None
    state = {}
    for file in THINKER.glob("*.safetensors"):
        if file.name.startswith("._"):
            continue
        for key, value in mx.load(str(file)).items():
            key = key.removeprefix("thinker.")
            tensor = torch.from_numpy(to_np(value).copy())
            if key.startswith("audio_tower.conv") and key.endswith("weight"):
                tensor = tensor.permute(0, 2, 1).contiguous()
            state[key] = tensor
    missing, unexpected = reference.load_state_dict(state, strict=False)
    # audio_bos_eos_token is only used by generation and is not part of the converted encoder
    missing = [k for k in missing if not k.startswith(("visual", "lm_head", "audio_tower.audio_bos_eos_token"))]
    print("torch load: missing", missing[:5], "unexpected", unexpected[:5])
    assert not missing and not unexpected
    reference.float().eval()
    expected = {}
    for name, (ids, mels) in inputs.items():
        kwargs = {"input_ids": torch.from_numpy(np.array(ids))}
        if mels:
            features = torch.from_numpy(np.array(mels[0]).T.copy())[None]
            kwargs["input_features"] = features
            kwargs["feature_attention_mask"] = torch.ones(features.shape[0], features.shape[2], dtype=torch.long)
        kwargs["attention_mask"] = torch.ones_like(kwargs["input_ids"])
        with torch.no_grad():
            output = reference(**kwargs, output_hidden_states=True, use_cache=False)
        hidden = output.hidden_states
        n = len(hidden) - 1
        stacked = torch.stack([torch.nn.functional.layer_norm(h, [h.shape[-1]]) for h in hidden[1:]])
        w = torch.softmax(torch.from_numpy(to_np(layer_w).copy()), 0)
        fused = (stacked * w[:, None, None, None]).sum(0) * torch.from_numpy(to_np(layer_s).copy())
        expected[name] = (n, fused.numpy(), hidden[-1].numpy())
        del output, hidden, stacked
    del reference, state

    model = fp32(load_thinker(THINKER))
    for name, (ids, mels) in inputs.items():
        states = model(ids, mels, dtype=mx.float32)
        n, fused, last = expected[name]
        print(name, "tokens", ids.shape[1], "layers", len(states), n,
              "last relL2", rel(to_np(states[-1]), last),
              "fused relL2", rel(to_np(fuse_layers(states, layer_w, layer_s)), fused))


if __name__ == "__main__":
    {"vae": check_vae, "dit": check_dit, "thinker": check_thinker}[sys.argv[1]]()

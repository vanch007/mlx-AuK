# MLX-AuK: Unified Speech Foundation Model & Editing on Apple Silicon

<p align="center">
  <a href="https://vanch007.github.io/mlx-AuK/"><img src="https://img.shields.io/badge/Live_Demo-GitHub_Pages-5865F2?style=for-the-badge&logo=github" alt="Live Demo"></a>
  <a href="https://github.com/vanch007/mlx-AuK"><img src="https://img.shields.io/badge/GitHub-vanch007%2Fmlx--AuK-black?style=for-the-badge&logo=github" alt="GitHub"></a>
  <a href="https://huggingface.co/vanch007/AuK-Flash-MLX"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-AuK--Flash--MLX-blue?style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://github.com/ml-explore/mlx"><img src="https://img.shields.io/badge/Apple_Silicon-Native_MLX-orange?style=for-the-badge&logo=apple" alt="Apple Silicon"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-purple?style=for-the-badge" alt="License"></a>
</p>

**MLX-AuK** is the native Apple Silicon port of [Tencent-Hunyuan/AuK](https://github.com/Tencent-Hunyuan/AuK) (arXiv:2609.08936), an all-in-one 1.5B speech foundation model capable of zero-shot text-to-speech, speech editing, paralinguistic modification, enhancement, and voice separation through unified natural language instructions.

This repository provides:
1. **Native MLX inference**: Qwen2.5-Omni-3B thinker (audio tower + text model), Flux2Edit transformer, flow-matching sampler and BigVGAN-Flow VAE. PyTorch is used only for audio resampling and the Hugging Face processor.
2. **Parity checks against the official PyTorch code** (`scripts/parity.py`).
3. **Optional instruction anchoring** for content edits (`anchor_edits=True`; not part of upstream, off by default).
4. **Demo A/B board** with 62 official demo scenarios. Its stored samples and timing badges were produced with the upstream PyTorch MPS engine, not with the MLX code in this repository.

---

## ✅ Parity with upstream (fp32, same weights and inputs)

| Component | Check | Relative L2 error |
| :--- | :--- | :--- |
| VAE | encode / decode | 7e-7 / 1e-5 |
| Transformer | one velocity, with / without prompt and masked frames | 1e-6 – 5e-6 |
| Sampler | 4 guided Euler steps | 6e-6 |
| Text/audio encoder | fused 36-layer condition, incl. a 19 s clip | 7e-6 – 3e-5 |

Speed is not yet benchmarked on an idle machine. An earlier table in this README reported MLX real-time factors that this repository had no code to produce; it has been removed.

---

## 🎯 Upstream Task Families

| Task Family | Capabilities |
| :--- | :--- |
| **1. Text-to-Speech (TTS)** | Instruct TTS (detailed timbre & style prompts), Zero-Shot Voice Cloning (3s reference) |
| **2. Content Editing** | Speech Content Insertion (+Add), Deletion (-Delete), Replacement, and Lyric Editing (Vocal Edit) |
| **3. Enhancement & Separation** | Denoising (Enhance Speech), Audio Quality Restoration (Super-Resolution), Vocal Extraction, Multi-speaker Separation |
| **4. Paralinguistic Editing** | Nonverbal Sound Insertion (laughter, sigh, cough, throat-clearing), Emotion Conversion, Accent Normalization, Whisper-to-Normal |
| **5. Acoustic Editing** | Semitone Pitch Modification, Volume/Gain Adjustment, Speech Rate & Tempo Scaling |

---

## 🧠 Context-Adaptive Temporal Anchoring

### Problem Solved
AuK-Flash uses a 4-step DMD distilled flow-matching recipe with CFG strictly locked to 0.0. When editing long singing or speech clips (>10s), abstract global prompts such as `Replace "X" with "Y" in the lyrics` often fail because the model relies heavily on the acoustic latent prior of the original recording, re-generating the unedited lyrics.

### Solution
With `anchor_edits=True` (off by default), `mlx_auk.anchoring` inspects spoken transcripts and dynamically synthesizes temporal context windows (e.g. `把歌词中的“当恩怨搁一半”改成“当笑容搁一半”。`), giving the MMDiT attention layers localized grounding:
- **Sample `vocaledit-zh-2`**: Whisper ASR confirms successful vocal rewrite from `當恩怨過一半` to **`當笑容`**!
- **Sample `vocaledit-zh-1`**: Whisper ASR confirms successful replacement of `寂寞` with **`瘋狂`** singing vibrato!

---

## 📦 Weights

| Folder under `models/` | Hugging Face repository | Size |
| :--- | :--- | :--- |
| `AuK-Base-bf16` | [mlx-community/AuK-bf16](https://huggingface.co/mlx-community/AuK-bf16) | 3.35 GB |
| `Qwen2.5-Omni-3B-Thinker-bf16` | [mlx-community/Qwen2.5-Omni-3B-Thinker-bf16](https://huggingface.co/mlx-community/Qwen2.5-Omni-3B-Thinker-bf16) | 7.46 GB |

The DiT and VAE are MIT. The encoder is under the **Qwen Research License** (non-commercial), so the pipeline is research-only.

The same bf16 files are mirrored at [vanch007/AuK-Base-MLX](https://huggingface.co/vanch007/AuK-Base-MLX) and [vanch007/AuK-Flash-MLX](https://huggingface.co/vanch007/AuK-Flash-MLX) (replaced on 2026-11-27; they used to hold copies of the official PyTorch files).

8-bit transformers (1.65 GB each, same encoder): [vanch007/AuK-Base-MLX-8bit](https://huggingface.co/vanch007/AuK-Base-MLX-8bit) and [vanch007/AuK-Flash-MLX-8bit](https://huggingface.co/vanch007/AuK-Flash-MLX-8bit), loaded with `AukInfer(model_dir=...)`. Make them with `python scripts/quantize.py <bf16 dir> <output dir>`.

> ⚠️ Copies of those two repositories downloaded before 2026-11-27 are unusable (no transformer blocks); download again.

---

## 🚀 Quickstart

```bash
pip install mlx soundfile numpy torch torchaudio transformers qwen-omni-utils huggingface_hub
```

```python
from mlx_auk.infer import AukInfer, save_audio

infer = AukInfer()  # loads the two folders under models/
messages = [{"role": "user", "content": [
    {"type": "text", "text": 'Say the following with the same voice: "Hello from Apple Silicon."'},
    {"type": "audio", "audio": "reference.wav"},
]}]
wav, sr, metrics = infer.generate(messages, gen_seconds=3.0, seed=42)
save_audio(wav, sr, "output.wav")
```

Optional in-memory quantisation: `AukInfer(encoder_bits=8, dit_bits=8)` (not yet quality-checked).

---

## 🎧 Interactive A/B Comparison Web Board

### 🌐 Live Online Demo (GitHub Pages)
You can directly experience and test all 62 samples in your browser without cloning or running any commands:
👉 **[https://vanch007.github.io/mlx-AuK/](https://vanch007.github.io/mlx-AuK/)**

### 💻 Running Locally
Launch the local web comparison board to listen to all 62 official demo samples side-by-side with locally generated outputs (from the upstream PyTorch engine):

```bash
python scripts/serve_demo.py 8765
```

Open your browser at: **[http://localhost:8765/web/index.html](http://localhost:8765/web/index.html)**

Features:
- **3-Track Synchronous Audio Player**: Reference Input, Official AuK Output, and the locally generated output.
- **Diff Markup Highlighting**: Exact visual diff tagging for `+ Add`, `- Delete`, and `Replace` tasks.
- **RTF & Latency Badges**: measured with the upstream PyTorch MPS engine, not with the MLX code here.

---

## 📊 Benchmark (AuK Base, bf16)

In [mlx-tts-benchmarks](https://vanch007.github.io/mlx-tts-benchmarks/), Seed-TTS-Eval sample of 30 clips per language: English WER 0.61 %, SIM 0.744; Chinese CER 1.27 %, SIM 0.798. Real-time factor about 3 (32 steps with guidance, on a Mac with other load). Arabic digits inside Chinese text are often misread; spell numbers out.

---

## 🧪 Tests

```bash
python -m pytest
```

Parity needs the official sources and both weight folders:

```bash
git clone https://github.com/Tencent-Hunyuan/AuK third_party/AuK
```

```bash
python scripts/parity.py vae
```

(also `dit` and `thinker`)

---

## 📄 License & Acknowledgements

- MLX implementation licensed under the **MIT License**.
- AuK model architecture and pre-trained weights by **Tencent Hunyuan** and **Shanghai Jiao Tong University**.


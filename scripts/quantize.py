#!/usr/bin/env python3
"""Write a quantised AuK folder from a full-precision one.

usage: quantize.py <source-dir> <output-dir> [bits]
Only the linear layers inside the transformer blocks are quantised. The output is
reloaded and checked: every parameter of the model must come from the saved file.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_auk.config import Flux2EditConfig
from mlx_auk.dit.flux2 import Flux2Edit
from mlx_auk.infer import quantize_transformer


def main() -> None:
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    bits = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    weights = mx.load(str(source / "dit.safetensors"))
    fusion = {k: weights.pop(k) for k in ("layer_weights", "layer_scale")}
    model = Flux2Edit(Flux2EditConfig())
    # load the real weights first, then quantise them
    model.load_weights([(k.removeprefix("transformer."), v) for k, v in weights.items()], strict=True)
    quantize_transformer(model, bits)
    mx.eval(model.parameters())
    saved = {f"transformer.{k}": v for k, v in tree_flatten(model.parameters())}
    saved.update(fusion)
    output.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(output / "dit.safetensors"), saved)
    config = json.loads((source / "config.json").read_text())
    config["quantization"] = {"bits": bits, "group_size": 64, "layers": "linear layers in transformer blocks"}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copyfile(source / "vae.safetensors", output / "vae.safetensors")
    if (source / "LICENSE").exists():
        shutil.copyfile(source / "LICENSE", output / "LICENSE")

    check = Flux2Edit(Flux2EditConfig())
    quantize_transformer(check, bits)
    reloaded = mx.load(str(output / "dit.safetensors"))
    check.load_weights([(k.removeprefix("transformer."), v) for k, v in reloaded.items()
                        if k.startswith("transformer.")], strict=True)
    rng = mx.random.key(0)
    x, text = mx.random.normal((1, 80, 64), key=rng), mx.random.normal((1, 40, 2048), key=mx.random.key(1))
    original = Flux2Edit(Flux2EditConfig())
    original.load_weights([(k.removeprefix("transformer."), v) for k, v in mx.load(str(source / "dit.safetensors")).items()
                           if k.startswith("transformer.")], strict=True)
    a, b = original(x, text, mx.array(0.4)), check(x, text, mx.array(0.4))
    error = (mx.linalg.norm(a - b) / mx.linalg.norm(a)).item()
    blocks = sum("transformer_blocks." in k for k in reloaded)
    print(f"saved {len(reloaded)} tensors ({blocks} in transformer blocks), "
          f"{(output / 'dit.safetensors').stat().st_size / 1e9:.2f} GB, one-step relL2 vs source {error:.4f}")


if __name__ == "__main__":
    main()

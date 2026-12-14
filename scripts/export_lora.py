"""Export a Tinker Inkling-2-Mini LoRA checkpoint to vLLM-ready PEFT format."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import tinker
from tinker_cookbook import weights

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"


def _load_env() -> None:
    for env_path in (
        Path("/Users/shane/dev/inkling-prime-rl/.env"),
        Path("/Users/shane/dev/rlvr-single-turn-lab/.env"),
    ):
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _inspect_safetensors(path: Path) -> dict[str, object]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        nonzero = 0
        max_abs = 0.0
        for k in keys:
            t = f.get_tensor(k)
            val = float(t.abs().max().item()) if t.numel() else 0.0
            if val > 0.0:
                nonzero += 1
            if val > max_abs:
                max_abs = val
    return {
        "num_tensors": len(keys),
        "nonzero_tensors": nonzero,
        "max_abs": round(max_abs, 6),
        "sample_keys": keys[:6],
    }


def _remap_inkling2_vllm_keys(safetensors_path: Path) -> int:
    """Remap Tinker's `base_model.model.language_model.*` keys to `base_model.model.model.llm.*`.

    vLLM's `Inkling2` LoRA loader (`vllm/models/inkling2/nvidia/lora.py`) expects checkpoint-native
    `model.llm.layers.N.attn.*` names (after PEFT strips `base_model.model.`) so
    `LORA_NAME_PREFIXES = {"model.llm.": "model."}` maps them onto `model.layers.N.attn.{qkvr,wo_ud}`.
    Without this remap, vLLM silently skips every adapter tensor and serves raw base weights!
    """
    tensors = {}
    remapped = 0
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        for k in f.keys():
            t = f.get_tensor(k)
            if k.startswith("base_model.model.language_model."):
                new_k = "base_model.model.model.llm." + k[len("base_model.model.language_model.") :]
                remapped += 1
            else:
                new_k = k
            tensors[new_k] = t
    if remapped:
        save_file(tensors, str(safetensors_path), metadata=metadata)
    return remapped


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Tinker LoRA checkpoint to PEFT adapter")
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=None)
    args = parser.parse_args()

    _load_env()
    raw_dir = args.raw_dir or (args.output_dir.parent / f"{args.output_dir.name}_raw")
    for d in (raw_dir, args.output_dir):
        if d.exists():
            shutil.rmtree(d)
    raw_dir.parent.mkdir(parents=True, exist_ok=True)

    tinker_path = args.checkpoint_path
    try:
        print(f"Downloading Tinker weights from {tinker_path}...", flush=True)
        downloaded_dir = Path(weights.download(tinker_path=tinker_path, output_dir=str(raw_dir)))
    except Exception as exc:
        print(f"Direct download failed ({exc}); exporting via save_weights_external...", flush=True)
        sc = tinker.ServiceClient()
        tc = sc.create_training_client_from_state(tinker_path).result()
        exp = tc.save_weights_external(
            name=f"{args.output_dir.name}-export",
            ttl_seconds=3600,
        ).result()
        tinker_path = exp.path
        print(f"Exported external weights: {tinker_path}", flush=True)
        downloaded_dir = Path(weights.download(tinker_path=tinker_path, output_dir=str(raw_dir)))

    print(f"Building vLLM-ready PEFT adapter -> {args.output_dir}...", flush=True)
    weights.build_lora_adapter(
        base_model=BASE_MODEL,
        adapter_path=str(downloaded_dir),
        output_path=str(args.output_dir),
    )

    remapped = _remap_inkling2_vllm_keys(args.output_dir / "adapter_model.safetensors")
    print(f"Remapped {remapped} Inkling-2 LoRA keys -> base_model.model.model.llm.*", flush=True)

    cfg = json.loads((args.output_dir / "adapter_config.json").read_text(encoding="utf-8"))
    stats = _inspect_safetensors(args.output_dir / "adapter_model.safetensors")
    print("adapter_config.json:", json.dumps(cfg, indent=2))
    print("safetensors stats:", json.dumps(stats, indent=2))
    assert stats["num_tensors"] == 288, f"Expected 288 attn-only tensors, got {stats['num_tensors']}"
    assert stats["nonzero_tensors"] > 0, "LoRA weights are all zero!"
    assert all(k.startswith("base_model.model.model.llm.") for k in stats["sample_keys"]), (
        f"Expected base_model.model.model.llm.* prefix, got {stats['sample_keys']}"
    )
    print(f"EXPORT OK -> {args.output_dir}")


if __name__ == "__main__":
    main()

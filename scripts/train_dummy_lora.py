"""Train a 1-step dummy LoRA on thinkingmachines/Inkling-2-Mini via Tinker and export via build_lora_adapter."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from pathlib import Path

from safetensors import safe_open
import tinker
from tinker_cookbook import weights
from tml_renderers import chat
from tml_renderers.renderers import Inkling2
from tml_renderers.tinker import training_example_to_tinker_model_input_and_weights

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
DEFAULT_ENV_PATHS = (
    Path("/Users/shane/dev/inkling-prime-rl/.env"),
    Path("/Users/shane/dev/rlvr-single-turn-lab/.env"),
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("train_dummy_lora")


def load_env() -> None:
    for env_path in DEFAULT_ENV_PATHS:
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def inspect_safetensors(path: Path) -> dict[str, object]:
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
        shapes = {k: list(f.get_tensor(k).shape) for k in keys[:12]}
    return {
        "num_tensors": len(keys),
        "nonzero_tensors": nonzero,
        "max_abs": max_abs,
        "sample_keys_and_shapes": shapes,
        "last_keys": keys[-6:],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full", "attn-only"), default="full")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    load_env()
    assert os.environ.get("TINKER_API_KEY"), "TINKER_API_KEY not found in environment or .env"

    train_mlp = args.mode == "full"
    train_attn = True
    train_unembed = args.mode == "full"

    run_tag = f"dummy-inkling2mini-{args.mode}-r{args.rank}"
    raw_dir = args.out_root / f"tinker_adapter_{args.mode}"
    peft_dir = args.out_root / f"peft_adapter_{args.mode}"
    args.out_root.mkdir(parents=True, exist_ok=True)
    for d in (raw_dir, peft_dir):
        if d.exists():
            shutil.rmtree(d)

    log.info(
        "Creating Tinker LoRA training client: model=%s rank=%d train_mlp=%s train_attn=%s train_unembed=%s",
        BASE_MODEL,
        args.rank,
        train_mlp,
        train_attn,
        train_unembed,
    )
    sc = tinker.ServiceClient(display_name=run_tag)
    tc = sc.create_lora_training_client(
        base_model=BASE_MODEL,
        rank=args.rank,
        seed=42,
        train_mlp=train_mlp,
        train_attn=train_attn,
        train_unembed=train_unembed,
    ).result()

    renderer = Inkling2()
    msgs = chat.OpenAIMessage.from_openai_chat_dicts(
        [
            {"role": "user", "content": "Reply with a short greeting."},
            {"role": "assistant", "content": "Hello! Ready to help."},
        ]
    )
    examples = renderer.render_for_sft(msgs)
    mi, weights_unshifted = training_example_to_tinker_model_input_and_weights(examples[0])
    full_ids = mi.to_ints()
    input_ids = full_ids[:-1]
    target_ids = full_ids[1:]
    weight_mask = [float(x) for x in weights_unshifted[1:]]
    assert len(input_ids) == len(target_ids) == len(weight_mask)

    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints(input_ids),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=target_ids, dtype="int64", shape=[len(target_ids)]),
            "weights": tinker.TensorData(data=weight_mask, dtype="float32", shape=[len(weight_mask)]),
        },
    )

    log.info(
        "Running 1 SFT step (lr=%g, %d total tokens, %d weighted tokens)...",
        args.lr,
        len(input_ids),
        sum(1 for x in weight_mask if x > 0),
    )
    fwd_bwd = tc.forward_backward([datum], loss_fn="cross_entropy").result()
    log.info("forward_backward metrics: %s", getattr(fwd_bwd, "metrics", None))
    tc.optim_step(adam_params=tinker.AdamParams(learning_rate=args.lr)).result()
    log.info("1 optimizer step complete.")

    export_resp = tc.save_weights_external(name=run_tag, ttl_seconds=7200).result()
    tinker_path = export_resp.path
    log.info("Saved external Tinker checkpoint: %s", tinker_path)

    downloaded_dir = Path(weights.download(tinker_path=tinker_path, output_dir=str(raw_dir)))
    log.info("Downloaded Tinker adapter to: %s (files=%s)", downloaded_dir, [p.name for p in downloaded_dir.iterdir()])

    raw_cfg = json.loads((downloaded_dir / "adapter_config.json").read_text(encoding="utf-8"))
    raw_stats = inspect_safetensors(downloaded_dir / "adapter_model.safetensors")
    log.info("Raw Tinker adapter_config.json: %s", json.dumps(raw_cfg, indent=2))
    log.info("Raw Tinker safetensors stats: %s", json.dumps(raw_stats, indent=2))

    meta: dict[str, object] = {
        "mode": args.mode,
        "base_model": BASE_MODEL,
        "rank": args.rank,
        "lr": args.lr,
        "tinker_path": tinker_path,
        "raw_dir": str(downloaded_dir),
        "raw_config": raw_cfg,
        "raw_stats": raw_stats,
    }

    log.info("Exporting PEFT adapter via tinker_cookbook.weights.build_lora_adapter -> %s", peft_dir)
    try:
        weights.build_lora_adapter(
            base_model=BASE_MODEL,
            adapter_path=str(downloaded_dir),
            output_path=str(peft_dir),
        )
        peft_cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
        peft_stats = inspect_safetensors(peft_dir / "adapter_model.safetensors")
        log.info("PEFT adapter_config.json: %s", json.dumps(peft_cfg, indent=2))
        log.info("PEFT safetensors stats: %s", json.dumps(peft_stats, indent=2))
        meta["peft_dir"] = str(peft_dir)
        meta["peft_config"] = peft_cfg
        meta["peft_stats"] = peft_stats
        meta["build_lora_adapter_ok"] = True
    except Exception as exc:
        log.exception("build_lora_adapter failed: %s", exc)
        meta["build_lora_adapter_ok"] = False
        meta["build_lora_adapter_error"] = f"{type(exc).__name__}: {exc}"

    meta_path = args.out_root / f"export_meta_{args.mode}.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    log.info("Wrote export metadata to %s", meta_path)
    if not meta["build_lora_adapter_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

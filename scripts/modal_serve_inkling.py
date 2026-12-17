"""Persistent (auto-scaledown) 1xH100 Modal vLLM server for `thinkingmachines/Inkling-2-Mini`.

Designed for interactive `prime-agent` exploration (Root + parallel RLM subagents):
- Uses the already-cached `inkling-hf-cache` Modal Volume (no 20 GB re-download).
- Strictly caps GPU count to `max_containers=1` with `scaledown_window=1800` (auto-stops
  after 30 minutes of idle so an H100 never gets left on overnight).
- Enables continuous batching concurrency (`@modal.concurrent(max_inputs=32)`) so
  `rlm.spawn_many(...)` subagents run in parallel on the single H100.
- Uses verified Inkling-2 vLLM flags:
  `--enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling`.

Deploy:
    .venv/bin/modal deploy scripts/modal_serve_inkling.py

Stop immediately when done:
    .venv/bin/modal app stop inkling-2-mini-serve
"""

from __future__ import annotations

import os
from pathlib import Path
import secrets
import subprocess

import modal

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
LORA_MODULES = [
    ("inkling-prime-v1", "v1_stage2_step17"),
    ("inkling-prime-s3a-sft", "stage3a_sft_lr15e5"),
    ("inkling-prime-s3b-step25", "stage3b_step25"),
    ("inkling-prime-s3b-step50", "stage3b_step50"),
    ("inkling-prime-s4a-ruler", "stage4a_ruler_step25"),
    ("inkling-prime-s4b-turn-ruler", "stage4b_turn_ruler_step25"),
    ("inkling-prime-s4c-turn-ruler-20t", "stage4c_turn_ruler_20t_step25"),
]
MAX_LORA_RANK = 32
VLLM_IMAGE_TAG = "vllm/vllm-openai:nightly"
MAX_MODEL_LEN = 131072
PORT = 8000

app = modal.App("inkling-2-mini-serve")

hf_cache = modal.Volume.from_name("inkling-hf-cache", create_if_missing=True)
adapter_vol = modal.Volume.from_name("inkling-lora-verify", create_if_missing=True)

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        "PY=$(which python3 || ls /opt/venv/bin/python3 /usr/bin/python3 2>/dev/null | head -n 1); "
        'ln -sf "$PY" /usr/local/bin/python; '
        "python -c 'import vllm, openai, httpx; print(\"ready:\", vllm.__version__)'"
    )
)


def _load_or_create_api_key() -> str:
    """Load/generate a local bearer key (gitignored under artifacts/) for vLLM auth."""
    env_key = os.environ.get("INKLING_MODAL_API_KEY")
    if env_key:
        return env_key
    key_path = Path(__file__).resolve().parents[1] / "artifacts" / "modal_serve_api_key.txt"
    if key_path.exists():
        val = key_path.read_text(encoding="utf-8").strip()
        if val:
            return val
    key_path.parent.mkdir(parents=True, exist_ok=True)
    val = f"sk-inkling-{secrets.token_hex(16)}"
    key_path.write_text(val + "\n", encoding="utf-8")
    os.chmod(key_path, 0o600)
    return val


# Unconditionally declare the Secret dependency so local and container graphs match 1:1.
_SERVE_SECRET = modal.Secret.from_dict(
    {"VLLM_API_KEY": _load_or_create_api_key() if modal.is_local() else ""}
)


@app.function(
    gpu="H100",
    image=vllm_image,
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/adapters": adapter_vol,
    },
    secrets=[_SERVE_SECRET],
    timeout=3600,
    scaledown_window=1800,  # 30 min idle auto-shutdown
    min_containers=0,
    max_containers=1,  # Never scale past 1xH100
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=PORT, startup_timeout=600)
def serve() -> None:
    lora_args = [f"{name}=/adapters/{subdir}" for name, subdir in LORA_MODULES]
    cmd = [
        "vllm",
        "serve",
        BASE_MODEL,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--tensor-parallel-size",
        "1",
        "--enable-lora",
        "--max-lora-rank",
        str(MAX_LORA_RANK),
        "--lora-modules",
        *lora_args,
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "inkling",
        "--reasoning-parser",
        "inkling",
        "--max-model-len",
        str(MAX_MODEL_LEN),
    ]
    api_key = os.environ.get("VLLM_API_KEY")
    if api_key:
        cmd.extend(["--api-key", api_key])
    subprocess.Popen(cmd)

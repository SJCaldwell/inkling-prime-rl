"""Ephemeral 1xH100 Modal vLLM harness to verify Inkling-2-Mini base vs. Tinker-exported LoRA.

Usage:
    modal volume create inkling-lora-verify
    modal volume put -f inkling-lora-verify artifacts/peft_adapter_full /peft_adapter_full
    .venv/bin/modal run scripts/modal_verify_lora.py --adapter-subdir peft_adapter_full
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import modal

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
LORA_NAME = "dummy-lora"
VLLM_IMAGE_TAG = "vllm/vllm-openai:nightly"

app = modal.App("inkling-2-mini-lora-verify")

hf_cache = modal.Volume.from_name("inkling-hf-cache", create_if_missing=True)
adapter_vol = modal.Volume.from_name("inkling-lora-verify", create_if_missing=True)

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        "PY=$(which python3 || ls /opt/venv/bin/python3 /usr/bin/python3 2>/dev/null | head -n 1); "
        "ln -sf \"$PY\" /usr/local/bin/python; "
        "python -c 'import vllm, openai, httpx; print(\"ready:\", vllm.__version__)'"
    )
)

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute a shell command in the workspace and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run."},
                },
                "required": ["command"],
            },
        },
    },
]

SYNTHETIC_TOOL_OUTPUTS: dict[str, str] = {
    "read_file": (
        "# /workspace/calc.py\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n"
    ),
    "run_bash": (
        "FAILED tests/test_calc.py::test_add - AssertionError: assert -1 == 5\n"
        "1 failed in 0.04s\n"
    ),
}


def _serialize_message(msg: Any) -> dict[str, Any]:
    tool_calls = []
    for tc in msg.tool_calls or []:
        tool_calls.append(
            {
                "id": tc.id,
                "type": tc.type,
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
        )
    return {
        "role": msg.role,
        "content": msg.content,
        "reasoning_content": getattr(msg, "reasoning_content", None),
        "tool_calls": tool_calls,
    }


def _check_leakage(text: str | None) -> list[str]:
    if not text:
        return []
    markers = [
        "<|content_invoke_tool_json|>",
        "<|content_thinking|>",
        "<|message_model|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ]
    return [m for m in markers if m in text]


def _run_suite_for_model(client: Any, model_id: str) -> dict[str, Any]:
    results: dict[str, Any] = {"model": model_id, "tests": {}}

    # Test 1: Reasoning + short arithmetic
    r1 = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "user", "content": "What is 17 * 23? Think briefly and give the exact integer."}
        ],
        temperature=0.0,
        seed=42,
        max_tokens=1024,
        extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
    )
    m1 = _serialize_message(r1.choices[0].message)
    results["tests"]["t1_reasoning_math"] = {
        "finish_reason": r1.choices[0].finish_reason,
        "usage": r1.usage.model_dump() if r1.usage else None,
        "message": m1,
        "contains_391": "391" in (m1["content"] or ""),
        "has_reasoning": bool(m1["reasoning_content"]),
        "special_token_leakage": _check_leakage(m1["content"]),
    }

    # Test 2: Single-turn tool call
    r2 = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "user",
                "content": "Please inspect /workspace/calc.py using the read_file tool before answering.",
            }
        ],
        tools=AGENT_TOOLS,
        tool_choice="auto",
        temperature=0.0,
        seed=42,
        max_tokens=1024,
        extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
    )
    m2 = _serialize_message(r2.choices[0].message)
    parsed_args_ok = False
    first_tool_name = None
    first_tool_args = None
    if m2["tool_calls"]:
        first_tool_name = m2["tool_calls"][0]["function"]["name"]
        try:
            first_tool_args = json.loads(m2["tool_calls"][0]["function"]["arguments"])
            parsed_args_ok = isinstance(first_tool_args, dict)
        except Exception as exc:
            first_tool_args = f"JSON_ERROR: {exc}"
    results["tests"]["t2_single_tool_call"] = {
        "finish_reason": r2.choices[0].finish_reason,
        "usage": r2.usage.model_dump() if r2.usage else None,
        "message": m2,
        "tool_call_count": len(m2["tool_calls"]),
        "first_tool_name": first_tool_name,
        "first_tool_args": first_tool_args,
        "parsed_args_ok": parsed_args_ok,
        "special_token_leakage": _check_leakage(m2["content"]),
    }

    # Test 3: Multi-turn tool loop (up to 4 assistant turns)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a coding agent. Use the provided tools to inspect code and run tests, then state the exact bug and one-line fix.",
        },
        {
            "role": "user",
            "content": "Read /workspace/calc.py and run `pytest tests/test_calc.py` via run_bash to find out why test_add fails, then explain the bug and exact fix.",
        },
    ]
    transcript: list[dict[str, Any]] = []
    tools_invoked: list[str] = []
    for turn_idx in range(4):
        resp = client.chat.completions.create(
            model=model_id,
            messages=messages,
            tools=AGENT_TOOLS,
            tool_choice="auto",
            temperature=0.0,
            seed=42,
            max_tokens=1024,
            extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
        )
        msg_ser = _serialize_message(resp.choices[0].message)
        turn_rec = {
            "turn": turn_idx + 1,
            "finish_reason": resp.choices[0].finish_reason,
            "usage": resp.usage.model_dump() if resp.usage else None,
            "assistant": msg_ser,
            "special_token_leakage": _check_leakage(msg_ser["content"]),
            "tool_responses": [],
        }

        assistant_msg: dict[str, Any] = {"role": "assistant"}
        if msg_ser["content"] is not None:
            assistant_msg["content"] = msg_ser["content"]
        if msg_ser["reasoning_content"] is not None:
            assistant_msg["reasoning_content"] = msg_ser["reasoning_content"]
        if msg_ser["tool_calls"]:
            assistant_msg["tool_calls"] = msg_ser["tool_calls"]
        messages.append(assistant_msg)

        if not msg_ser["tool_calls"]:
            transcript.append(turn_rec)
            break

        for tc in msg_ser["tool_calls"]:
            fn_name = tc["function"]["name"]
            tools_invoked.append(fn_name)
            out_text = SYNTHETIC_TOOL_OUTPUTS.get(fn_name, f"Unknown tool: {fn_name}")
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": fn_name,
                "content": out_text,
            }
            messages.append(tool_msg)
            turn_rec["tool_responses"].append(tool_msg)
        transcript.append(turn_rec)

    final_content = transcript[-1]["assistant"]["content"] or ""
    results["tests"]["t3_multiturn_agent_loop"] = {
        "turns": len(transcript),
        "tools_invoked": tools_invoked,
        "final_finish_reason": transcript[-1]["finish_reason"],
        "mentions_fix": ("a + b" in final_content) or ("+" in final_content and "-" in final_content),
        "any_special_token_leakage": any(t["special_token_leakage"] for t in transcript),
        "transcript": transcript,
    }

    # Test 4: Greedy logprob check (deterministic short completion)
    r4 = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "user", "content": "Output only the single Python line: `def add(a, b): return a + b`"}
        ],
        temperature=0.0,
        seed=42,
        max_tokens=48,
        logprobs=True,
        top_logprobs=3,
        extra_body={"chat_template_kwargs": {"reasoning_effort": "none"}},
    )
    m4 = _serialize_message(r4.choices[0].message)
    lp_items = []
    if r4.choices[0].logprobs and r4.choices[0].logprobs.content:
        for tok in r4.choices[0].logprobs.content:
            lp_items.append({"token": tok.token, "logprob": tok.logprob})
    results["tests"]["t4_greedy_logprobs"] = {
        "finish_reason": r4.choices[0].finish_reason,
        "content": m4["content"],
        "token_logprobs": lp_items,
    }

    return results


@app.function(
    gpu="H100",
    image=vllm_image,
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/adapters": adapter_vol,
    },
)
def verify_vllm_lora(adapter_subdir: str, max_lora_rank: int = 32, max_model_len: int = 32768) -> dict[str, Any]:
    import httpx
    from openai import OpenAI

    adapter_dir = Path("/adapters") / adapter_subdir
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found in Modal volume: {adapter_dir}")
    print(f"[verify] Using adapter_dir={adapter_dir}, files={[p.name for p in adapter_dir.iterdir()]}", flush=True)

    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    print(f"[verify] adapter_config.json: {json.dumps(adapter_cfg)}", flush=True)

    # Log GPU, vLLM version, and Inkling2 LoRA module support for reproducibility
    gpu_info = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip()
    vllm_ver = subprocess.check_output([sys.executable, "-c", "import vllm; print(vllm.__version__)"]).decode().strip()
    try:
        lora_introspect = subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "import pathlib, vllm; root = pathlib.Path(vllm.__file__).parent; "
                    "hits = [p for p in root.rglob('*inkling*.py')]; "
                    "print('files:', [str(p.relative_to(root)) for p in hits]); "
                    "for p in hits:\n"
                    "  for i, ln in enumerate(p.read_text().splitlines(), 1):\n"
                    "    if any(k in ln for k in ('packed_modules_mapping', 'supported_lora', 'LoRA', 'wk_dv', 'gate_attn', 'wr_du')):\n"
                    "      print(f'  {p.name}:{i}: {ln.strip()}')"
                ),
            ],
            stderr=subprocess.STDOUT,
        ).decode().strip()[:2500]
    except Exception as exc:
        lora_introspect = f"introspect_err: {exc}"
    print(f"[verify] GPU={gpu_info} | vLLM={vllm_ver}", flush=True)
    print(f"[verify] Inkling2 LoRA introspection:\n{lora_introspect}", flush=True)

    cmd = [
        "vllm",
        "serve",
        BASE_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--enable-lora",
        "--max-lora-rank",
        str(max_lora_rank),
        "--lora-modules",
        f"{LORA_NAME}={adapter_dir}",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "inkling",
        "--reasoning-parser",
        "inkling",
        "--max-model-len",
        str(max_model_len),
    ]
    print(f"[verify] Launching: {' '.join(cmd)}", flush=True)

    log_path = Path("/tmp/vllm_server.log")
    log_file = log_path.open("w+", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)

    started = False
    t0 = time.monotonic()
    startup_error: str | None = None
    listed_models: list[str] = []

    try:
        while time.monotonic() - t0 < 900:
            rc = proc.poll()
            if rc is not None:
                log_file.flush()
                full_log = log_path.read_text(encoding="utf-8")
                # Keep both any ValueError/RuntimeError lines and the tail
                err_lines = [ln for ln in full_log.splitlines() if "Error" in ln or "Exception" in ln or "unexpected" in ln.lower()]
                summary = "\n".join(err_lines[-10:])[:4000]
                tail = full_log[-4000:]
                startup_error = f"vLLM exited early with code {rc}.\nKey error lines:\n{summary}\n\nTail:\n{tail}"
                print(startup_error, flush=True)
                break
            try:
                r = httpx.get("http://127.0.0.1:8000/v1/models", timeout=5.0)
                if r.status_code == 200:
                    data = r.json()
                    listed_models = [m["id"] for m in data.get("data", [])]
                    print(f"[verify] vLLM ready in {time.monotonic() - t0:.1f}s! Models: {listed_models}", flush=True)
                    started = True
                    break
            except Exception:
                pass
            time.sleep(3.0)

        if not started:
            if startup_error is None:
                log_file.flush()
                tail = log_path.read_text(encoding="utf-8")[-8000:]
                startup_error = f"vLLM timed out after 900s:\n{tail}"
            return {
                "ok": False,
                "gpu": gpu_info,
                "vllm_version": vllm_ver,
                "lora_introspect": lora_introspect,
                "adapter_subdir": adapter_subdir,
                "adapter_config": adapter_cfg,
                "startup_error": startup_error,
            }

        # Persist freshly downloaded HF weights in the volume for future runs
        hf_cache.commit()

        client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=180.0)
        print("[verify] Running test suite against BASE model...", flush=True)
        base_res = _run_suite_for_model(client, BASE_MODEL)
        print("[verify] Running test suite against LORA adapter...", flush=True)
        lora_res = _run_suite_for_model(client, LORA_NAME)

        # Compute greedy logprob delta on aligned prefix tokens
        base_lps = base_res["tests"]["t4_greedy_logprobs"]["token_logprobs"]
        lora_lps = lora_res["tests"]["t4_greedy_logprobs"]["token_logprobs"]
        n_cmp = min(len(base_lps), len(lora_lps))
        exact_tok_matches = sum(
            1 for i in range(n_cmp) if base_lps[i]["token"] == lora_lps[i]["token"]
        )
        abs_lp_diffs = [
            abs(base_lps[i]["logprob"] - lora_lps[i]["logprob"])
            for i in range(n_cmp)
            if base_lps[i]["token"] == lora_lps[i]["token"]
        ]
        parity = {
            "compared_tokens": n_cmp,
            "exact_token_matches": exact_tok_matches,
            "mean_abs_logprob_diff": (sum(abs_lp_diffs) / len(abs_lp_diffs)) if abs_lp_diffs else None,
            "max_abs_logprob_diff": max(abs_lp_diffs) if abs_lp_diffs else None,
        }
        print(f"[verify] Greedy logprob parity: {json.dumps(parity)}", flush=True)

        log_file.flush()
        vllm_log_tail = log_path.read_text(encoding="utf-8")[-3000:]
        return {
            "ok": True,
            "gpu": gpu_info,
            "vllm_version": vllm_ver,
            "startup_sec": round(time.monotonic() - t0, 1),
            "listed_models": listed_models,
            "adapter_subdir": adapter_subdir,
            "adapter_config": adapter_cfg,
            "base": base_res,
            "lora": lora_res,
            "parity": parity,
            "vllm_log_tail": vllm_log_tail,
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_file.close()
        try:
            hf_cache.commit()
        except Exception:
            pass


@app.local_entrypoint()
def main(adapter_subdir: str = "peft_adapter_full", max_lora_rank: int = 32, max_model_len: int = 32768) -> None:
    report = verify_vllm_lora.remote(
        adapter_subdir=adapter_subdir,
        max_lora_rank=max_lora_rank,
        max_model_len=max_model_len,
    )
    out_path = Path("artifacts") / f"verify_report_{adapter_subdir}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full verification report + transcripts to {out_path}")
    print(f"ok={report.get('ok')} gpu={report.get('gpu')} vllm={report.get('vllm_version')}")
    if not report.get("ok"):
        print("STARTUP ERROR:\n", report.get("startup_error", "")[-2000:])
        raise SystemExit(1)
    for arm in ("base", "lora"):
        t = report[arm]["tests"]
        print(
            f"  [{arm:4s}] t1_391={t['t1_reasoning_math']['contains_391']} (reason={t['t1_reasoning_math']['has_reasoning']}) | "
            f"t2_tool={t['t2_single_tool_call']['first_tool_name']} args_ok={t['t2_single_tool_call']['parsed_args_ok']} | "
            f"t3_turns={t['t3_multiturn_agent_loop']['turns']} tools={t['t3_multiturn_agent_loop']['tools_invoked']} fix={t['t3_multiturn_agent_loop']['mentions_fix']}"
        )
    print("  parity:", report.get("parity"))

# inkling-prime-rl

Multi-turn Reinforcement Learning from Verifiable Rewards (RLVR) post-training and evaluation harness adapting [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) for Prime Intellect's [`prime-agent`](https://github.com/PrimeIntellect-ai/prime-agent) harness (single `python_repl` tool + programmatic tool calling + parallel `rlm.spawn()` subagents + context compaction).

* **Shipped v1 LoRA Adapter:** [`SJCaldwell/inkling-prime-v1`](https://huggingface.co/SJCaldwell/inkling-prime-v1) (`apache-2.0`, attention-only LoRA `r=32`, vLLM-remapped for `vllm/vllm-openai:nightly`)
* **W&B Project:** `sjcaldwell/Inkling-2-Mini-prime-adapted` ([Forge W&B](https://forge.coreweave.com/wandb/sjcaldwell/Inkling-2-Mini-prime-adapted))
* **Training Stack:** Async Tinker RLVR (`256K` train / `1M` sample tier, TITO token-ID continuity across multi-turn + context folding, Dr. GRPO + CISPO + detached `k1` KL) + pooled Modal Sandboxes executing the exact `prime-agent` tool surface.
* **Evaluation Stack:** [`rlm_evals/`](rlm_evals/) — local benchmark runner driving **unmodified headless `prime-agent`** (verbatim native system prompt, offloaded context) across the benchmarks from *Recursive Language Models* (Zhang, Kraska & Khattab, [arXiv:2512.24601](https://arxiv.org/abs/2512.24601)).

---

## Shipped Checkpoints

| Checkpoint | Hugging Face | Recipe | Key Behavior |
|---|---|---|---|
| **Base** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Unmodified base model | Strong Python reasoning, but calls non-existent `bash` on Turn 1 in `prime-agent` (`62.5%` on held-out multi-turn Dev) |
| **v1 (`inkling-prime-v1`)** | [`SJCaldwell/inkling-prime-v1`](https://huggingface.co/SJCaldwell/inkling-prime-v1) | Stage-1 multi-turn RLVR (`ckpt-0025`, Dr. GRPO + CISPO + `k1` KL) -> Stage-2 17-step Turn-1 focused RLVR (`k1` KL anchored to `ckpt-0025`, `$36` total) | Drops Turn-1 unknown tool calls **`62.5% -> 1.0%`**, cuts tool error rate by **57%** (`9.94% -> 4.30%`), and speeds up episodes by **~21%** while preserving multi-turn Dev accuracy (`58.0% pass@1`) |

---

## RLM Paper Benchmarks (`prime-agent` Native Harness)

All evaluations run unmodified headless `prime-agent` (`-p --mode json --no-session`) using its verbatim native system prompt against `1×H100` vLLM (`131,072` context, `16,384` max output tokens) with task contexts offloaded to the workspace (`context.txt`).

*Benchmark run in progress — full Base vs. `inkling-prime-v1` table (`s_niah`, `oolong`, `oolong_pairs`, `codeqa`) will be populated automatically upon completion.*

---

## Training Summary (`inkling-prime-v1`)

### Stage 1: Multi-Turn RLVR (`prod-100step-prime-verbatim-drgrpo-cispo-256k`)
- **Objective:** Dr. GRPO + CISPO (`clip 0.2 / 0.28`) + detached `k1` KL, async `lag=1`, attention-only LoRA `r=32` (required for `Inkling-2-Mini` vLLM serving), exact token-in/token-out (TITO) masking over Root assistant turns and context-folding segments.
- **Efficiency:** `92.7%` KV prefix cache hit rate (`1.77B` cached vs. `139.3M` uncached prefill tokens) across 100 steps (`$329.27`, 9h 6m). Best held-out Dev checkpoint: `ckpt-0025`.

### Stage 2: Focused Turn-1 RLVR Cleanup (`stage2-turn1-focused-rlvr-from-ckpt0025`)
- Diagnosed **225× token dilution** when applying a turn-local unknown-tool penalty inside full 450k-token multi-turn batches.
- Pivoted to [`scripts/run_turn1_cleanup.py`](scripts/run_turn1_cleanup.py): 100% Turn-1 token density (`16 prompts × G=8`, 88% coding/agent tasks + 12% plain chat to avoid over-triggering `python_repl`), `k1` KL anchored directly to `ckpt-0025` (`kl_beta=0.005, lr=3e-5`).
- Hit **5 consecutive steps of `0.0%` Turn-1 unknown tool calls (`0 / 1,040`)** and auto-stopped at Step 17 (`$36.18` total incl. full 100-ep held-out multi-turn Dev eval).

### vLLM LoRA Key Remapping Gotcha
`tinker_cookbook.weights.build_lora_adapter` exports attention weights under `base_model.model.language_model.layers.*.attn.*`, while `vllm/vllm-openai:nightly`'s `Inkling2` loader expects `base_model.model.model.llm.*` (otherwise silently ignoring all 288 tensors with `MAX |Δlogprob| = 0.0`). [`scripts/export_lora.py`](scripts/export_lora.py) automatically remaps all 288 keys and verifies non-zero logprob deltas live on H100.

---

## Quickstart

```bash
# Install dependencies & run unit tests (masking, 5-turn TITO, context folding, RLM evals)
uv sync --frozen
.venv/bin/pytest tests/ -v

# Serve BOTH thinkingmachines/Inkling-2-Mini + inkling-prime-v1 on Modal 1xH100 (30m idle auto-stop)
.venv/bin/modal deploy scripts/modal_serve_inkling.py

# Run RLM paper benchmarks through unmodified headless prime-agent
.venv/bin/python -m rlm_evals.run_eval \
  --provider modal-inkling \
  --model thinkingmachines/Inkling-2-Mini \
  --benchmarks s_niah,oolong,oolong_pairs,codeqa \
  --limit 10 --concurrency 4 --resume \
  --run-name base-inkling2-mini

.venv/bin/python -m rlm_evals.run_eval \
  --provider modal-inkling \
  --model inkling-prime-v1 \
  --benchmarks s_niah,oolong,oolong_pairs,codeqa \
  --limit 10 --concurrency 4 --resume \
  --run-name v1-inkling-prime

# Compare runs side-by-side
.venv/bin/python -m rlm_evals.compare base-inkling2-mini v1-inkling-prime

# Stop Modal H100 immediately when done
.venv/bin/modal app stop inkling-2-mini-serve
```

See [`rlm_evals/README.md`](rlm_evals/README.md) for full benchmark details (`s_niah`, `oolong`, `oolong_pairs`, `codeqa`, `browsecomp_plus`).

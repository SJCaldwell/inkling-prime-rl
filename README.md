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

All evaluations run unmodified headless `prime-agent` (`-p --mode json --no-session`) using its verbatim native system prompt against `1×H100` vLLM (`131,072` context, `16,384` max output tokens) with task contexts offloaded to the workspace (`context.txt` or `documents/`), `--limit 10 --concurrency 4 --timeout 420`. Raw per-task metrics across all 50 tasks/model are saved in [`benchmarks/rlm_evals_base_vs_v1.json`](benchmarks/rlm_evals_base_vs_v1.json).

| Benchmark | Model | N | Score% | Exact% | `T1Unk%` | `ToolErr%` | Avg Turns | Sub Used% | Wall P50 | Timeouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`browsecomp_plus`** (100 docs, ~4.2M chars) | `Inkling-2-Mini` (base) | 10 | **`90.00%`** | `60.00%` | `0.00%` | `0.00%` | `23.30` | `0%` | `41.6s` | `1/10` |
| **`browsecomp_plus`** (100 docs, ~4.2M chars) | **`inkling-prime-v1`** | 10 | `80.00%` | **`80.00%`** | **`0.00%`** | **`0.00%`** | **`21.60`** | `0%` | **`38.4s`** | `1/10` |
| **`codeqa`** (LongBench-v2, ~3.4M chars) | `Inkling-2-Mini` (base) | 10 | `80.00%` | `80.00%` | `10.00%` | `1.43%` | `15.00` | `0%` | `25.1s` | `0/10` |
| **`codeqa`** (LongBench-v2, ~3.4M chars) | **`inkling-prime-v1`** | 10 | **`80.00%`** | **`80.00%`** | **`0.00%`** | **`0.00%`** | **`9.50`** *(-37%)* | `0%` | `32.3s` | **`0/10`** |
| **`oolong_pairs`** (32K, $O(N^2)$ F1) | `Inkling-2-Mini` (base) | 10 | `47.31%` | `0.00%` | `0.00%` | `0.43%` | `23.30` | `100%` | `420.0s` | `6/10` |
| **`oolong_pairs`** (32K, $O(N^2)$ F1) | **`inkling-prime-v1`** | 10 | **`64.47%`** *(+17.2)* | `0.00%` | **`0.00%`** | **`0.00%`** | `23.50` | `100%` | **`348.9s`** | **`3/10`** |
| **`oolong`** (131K, $O(N)$) | `Inkling-2-Mini` (base) | 10 | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `11.90` | `100%` | `420.0s` | `10/10` |
| **`oolong`** (131K, $O(N)$) | **`inkling-prime-v1`** | 10 | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `11.20` | `80%` | `420.0s` | `10/10` |
| **`s_niah`** (64K, $O(1)$) | `Inkling-2-Mini` (base) | 10 | `100.00%` | `100.00%` | `0.00%` | `0.00%` | `5.00` | `0%` | `7.8s` | `0/10` |
| **`s_niah`** (64K, $O(1)$) | **`inkling-prime-v1`** | 10 | **`100.00%`** | **`100.00%`** | **`0.00%`** | **`0.00%`** | **`4.30`** | `0%` | **`7.1s`** | **`0/10`** |

### Key Takeaways (Base -> v1, and Targets for Stage-3 `v2` RLM Elicitation)
- **`+17.16 pts` on `OOLONG-Pairs` F1 (`47.31% -> 64.47%`):** On the hardest quadratic-complexity benchmark from `rlm.pdf` (where 7/10 completed `v1` episodes averaged **`92.1% F1`**, peaking at **`0.992 F1`** on Task 1), `inkling-prime-v1` cut timeouts in half (`6/10 -> 3/10`) and dropped median wall time from `420.0s` to `348.9s`.
- **Zero tool errors across all 50 episodes on `v1`:** `0 / 666` tool errors (`0.00%`) and `0 / 50` Turn-1 unknown tool calls (`0.00%`), `-12%` fewer total tool calls (`758 -> 666`), `-37%` turns on `codeqa` (`15.0 -> 9.5`), and cleaner exact answers on `browsecomp_plus` (`80%` exact vs. base `60%` exact; base edged out `90%` vs `80%` via 1 fewer timeout on `q775`).
- **Clear Stage-3 `v2` targets:**
  1. **`oolong` @ 131K (`0%`, 10/10 timeouts):** Both models attempted 8-chunk `rlm.spawn()` fan-out over all `3,182` lines, but wasted turns in `asyncio.sleep()` polling loops instead of `await rlm.end_turn()`, misremembered `RLMChildResult.session_name` as `.name`, and handed subagents oversized 398-question chunks.
  2. **Selective subagent fan-out on multi-hop deep research (`browsecomp_plus` / hard `codeqa`):** Neither model spawned subagents (`0/10`) on `browsecomp_plus` or `codeqa` — even when burning `79–83` single-agent turns on hard queries like `bcplus_q773`. Teaching event-driven `rlm.end_turn()` orchestration + depth-1 subagent worker efficiency is the core focus of **`inkling-prime-v2` (RLM Edition)**.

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

# inkling-prime-rl

Multi-turn Reinforcement Learning from Verifiable Rewards (RLVR) & **Turn-Level Agentic RULER** post-training and evaluation harness adapting [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) for Prime Intellect's [`prime-agent`](https://github.com/PrimeIntellect-ai/prime-agent) harness (single `python_repl` tool + programmatic tool calling + event-driven parallel `rlm.spawn()` / `rlm.end_turn()` subagents + context compaction).

* **Flagship v2 LoRA Adapter (RLM Edition):** [`SJCaldwell/inkling-prime-v2`](https://huggingface.co/SJCaldwell/inkling-prime-v2) (`apache-2.0`, attention-only LoRA `r=32`, vLLM-remapped for `vllm/vllm-openai:nightly`) — **`66.07%`** 4-benchmark external `prime-agent` avg (**`+11.74 pts`** over base `Inkling-2-Mini`), **`85.29%`** held-out Dev `pass@1`, **`90%` `BrowseComp-Plus` (`29.7s`)**, **`90%` `CodeQA` (`9.1` turns)**, **`74.28%` `OOLONG-Pairs` (`214.2s`)**, and **first-ever `OOLONG` 131K exact solve (`199.3s`)**.
* **W&B Project:** `sjcaldwell/Inkling-2-Mini-prime-adapted` ([Forge W&B](https://forge.coreweave.com/wandb/sjcaldwell/Inkling-2-Mini-prime-adapted))
* **Training Stack:** Async Tinker RLVR (`256K` train / `1M` sample tier, exact TITO token-ID continuity across multi-turn + context folding + turn-index stamping, Dr. GRPO + CISPO + detached `k1` KL + in-family `Inkling-2-Small` Agentic RLM-Judging-RLM RULER) + pooled Modal Sandboxes matching the exact `prime-agent` tool surface.
* **Evaluation Stack:** [`rlm_evals/`](rlm_evals/) — local benchmark runner driving **unmodified headless `prime-agent`** (verbatim native system prompt, offloaded context) across the benchmarks from *Recursive Language Models* (Zhang, Kraska & Khattab, [arXiv:2512.24601](https://arxiv.org/abs/2512.24601)).

---

## Shipped Checkpoint Family (Hugging Face)

| Checkpoint | Hugging Face | Training Stage | 4-Bench Avg | Key Behavior / Specialty |
|---|---|---|---:|---|
| **Base** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Unmodified base model | `54.33%` | Strong Python reasoning, but hallucinates non-existent `bash` on Turn 1 (`62.5%` on coding Dev) and polls subagents with `asyncio.sleep()` (`79` calls) |
| **`v1`** | [`SJCaldwell/inkling-prime-v1`](https://huggingface.co/SJCaldwell/inkling-prime-v1) | Stage 1+2 Multi-Turn RLVR + Turn-1 fix | `56.12%` | Eliminates Turn-1 unknown tools (`62.5% → 0%` on RLM evals), `+17.2 pts` on `OOLONG-Pairs` (`47.3% → 64.5%`), `0` tool errors |
| **`v2-rlvr`** | [`SJCaldwell/inkling-prime-v2-rlvr`](https://huggingface.co/SJCaldwell/inkling-prime-v2-rlvr) | Stage 3a Context-Distilled SFT → Stage 3b Binary RLVR (`25` steps) | `62.25%` | **`OOLONG-Pairs` specialist peak (`88.98%` F1, `10/10` nonzero)**, cuts `sleep()` calls `-90%` (`79 → 8`) |
| **`v2-ruler`** | [`SJCaldwell/inkling-prime-v2-ruler`](https://huggingface.co/SJCaldwell/inkling-prime-v2-ruler) | Stage 4a `8-turn` Episode-Level Agentic RULER (`25` steps) | `60.91%` | Breaks `92.6%` of all-pass ties via in-family `Inkling-2-Small` judge; lifts `BrowseComp-Plus` (`90%` exact) & `CodeQA` (`90%`, `19.1s`) |
| **`v2-turn-ruler-8t`** | [`SJCaldwell/inkling-prime-v2-turn-ruler-8t`](https://huggingface.co/SJCaldwell/inkling-prime-v2-turn-ruler-8t) | Stage 4b `8-turn` Turn-Level Agentic RULER (`25` steps) | `59.51%` | Judge-scaling ablation (`8t` cap starved `scale800` & `mapreduce_pairs`); fewest total tool calls (`493`, `-31%` vs Base) |
| **`v2` (Flagship)** | [**`SJCaldwell/inkling-prime-v2`**](https://huggingface.co/SJCaldwell/inkling-prime-v2) | **Stage 4c `20-turn` Turn-Level Agentic RULER (`25` steps, `$32.93`)** | **`66.07%`** | **#1 all-around champion:** `90%` `BrowseComp+` (`29.7s`), `90%` `CodeQA` (`9.1t`), `74.28%` `OOLONG-Pairs` (`214.2s`), **first-ever `OOLONG` 131K solve (`10%`, `199.3s`)**, `85.29%` Dev `pass@1`, fewest timeouts (`10/40`), `-92.4%` `sleep()` calls |

---

## RLM Paper Benchmarks (`prime-agent` Native Harness — 8 Checkpoints, 320 Live Traces)

All evaluations run unmodified headless `prime-agent` (`-p --mode json --no-session`) using its verbatim native system prompt against `1×H100` vLLM (`131,072` context, `16,384` max output tokens) with task contexts offloaded to the workspace (`context.txt` or `documents/`), `--limit 10 --concurrency 4 --timeout 420`. Complete per-task metrics across all 8 runs (`320` traces) and judge-scaling logs are saved in [`benchmarks/rlm_evals_v2_progression.json`](benchmarks/rlm_evals_v2_progression.json) (and the initial `s_niah`-inclusive Base vs `v1` baseline in [`benchmarks/rlm_evals_base_vs_v1.json`](benchmarks/rlm_evals_base_vs_v1.json); `s_niah` saturated at `100%` on both Base and `v1` and was dropped for `v2` iteration).

| # | Checkpoint | Training Stage | 4-Bench Avg | `BrowseComp+` *(100d, ~4.2M)* | `CodeQA` *(~3.4M)* | `OOLONG` *(131K, $O(N)$)* | `OOLONG-Pairs` *(32K, $O(N^2)$)* | `sleep()` Calls | T1 Unk | Timeouts |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `Inkling-2-Mini` | Base | `54.33%` | `90.0%` (`41.6s`) | `80.0%` (`15.0t`) | `0.0%` | `47.31%` (`420.0s`) | `79` | `1/40` | `17/40` |
| 2 | `inkling-prime-v1` | Stage 1+2 RLVR + Turn-1 | `56.12%` | `80.0%` (`38.4s`) | `80.0%` (`9.5t`) | `0.0%` | `64.47%` (`348.9s`) | `78` | `0/40` | `14/40` |
| 3 | `s3a-sft` | Context-Distilled RLM SFT | `53.60%` | `80.0%` (`65.6s`) | `80.0%` (`11.6t`) | `0.0%` | `54.40%` (`250.6s`) | **`0`** | `0/40` | `16/40` |
| 4 | `inkling-prime-v2-rlvr` | Stage 3b Binary RLVR (25s) | `62.25%` | `80.0%` (`51.7s`) | `80.0%` (`13.6t`) | `0.0%` | **`88.98%`** (`232.9s`) | `8` | `0/40` | `14/40` |
| 5 | `s3b-step50` | Stage 3b Binary RLVR (50s, overfit) | `50.56%` | `80.0%` (`41.8s`) | `60.0%` (`14.4t`) | `0.0%` | `62.25%` (`282.6s`) | `12` | `0/40` | `13/40` |
| 6 | `inkling-prime-v2-ruler` | Stage 4a `8t` Episode RULER | `60.91%` | **`90.0%`** (`90%` ex) | **`90.0%`** (`19.1s`) | `0.0%` | `63.62%` (`267.4s`) | `8` | `0/40` | `13/40` |
| 7 | `inkling-prime-v2-turn-ruler-8t` | Stage 4b `8t` Turn RULER | `59.51%` | **`90.0%`** (`35.1s`) | `80.0%` (`9.5t`) | `0.0%` | `68.04%` (`237.0s`) | `8` | `0/40` | `12/40` |
| 8 | **`inkling-prime-v2`** | **Stage 4c `20t` Turn RULER** | **`66.07%`** | **`90.0%`** (**`29.7s`**) | **`90.0%`** (**`9.1t`**) | **`10.0%`** (**`199.3s`**) | `74.28%` (**`214.2s`**) | **`6`** | **`0/40`** | **`10/40`** |

---

## Key Research Findings (Stage 1 → Stage 4c)

### 1. Stage 1 & 2 (`v1`): Multi-Turn RLVR + Diagnosing 225× Token Dilution
- **Stage 1** (`prod-100step-prime-verbatim-drgrpo-cispo-256k`): Dr. GRPO + CISPO (`0.2/0.28`) + detached `k1` KL, async `lag=1`, attention-only LoRA `r=32`, exact TITO masking across turns & context folding (`92.7%` KV prefix cache hit rate across `1.77B` tokens). Best checkpoint: `ckpt-0025`.
- **Stage 2** ([`scripts/run_turn1_cleanup.py`](scripts/run_turn1_cleanup.py)): Applying a turn-local unknown-tool penalty inside full 450k-token multi-turn batches suffered **225× token dilution**. Switching to 100% Turn-1 token density (`k1` KL anchored to `ckpt-0025`, `$36.18`) hit 5 consecutive steps of `0.0%` Turn-1 unknown tools (`0 / 1,040`) and eliminated `bash` hallucinations across all external evals.

### 2. Stage 3a & 3b (`v2-rlvr`): Context-Distilled RLM SFT → Online Stratified RLVR
- **Context-Distilled SFT (Stage 3a):** Prompting with explicit `prime-agent` RLM API hints during trajectory collection, filtering verified winners, and stripping the hints during SFT cut `asyncio.sleep()` busy-polling from **`79` calls → `0` calls (`0/20`)** with zero forgetting.
- **Online Binary RLVR (Stage 3b, [`scripts/run_stage3b_rlvr.py`](scripts/run_stage3b_rlvr.py)):** 7-bucket stratified training (`rlm_mapreduce_linear`, `rlm_mapreduce_pairs`, `rlm_multihop_research`, `rlm_depth1_worker`, `rlm_routing_inline`, `termgrade`, `scale800`). At Step 25 (`v2-rlvr`), `OOLONG-Pairs` surged to **`88.98%` F1** (`10/10` nonzero). Pushing binary RLVR to Step 50 caused classic binary over-training (`CodeQA 80% → 60%`, `OOLONG-Pairs 89.0% → 62.3%`, Dev `79.4% → 58.8%`) because `>60%` of groups became all-pass `[1,1,1,1]` with zero GRPO gradient.

### 3. Stage 4a–4c (`v2`): Turn-Level Agentic RULER & Judge Turn-Budget Scaling
- **RLM-Judging-RLM ([`src/inkling_prime_rl/ruler.py`](src/inkling_prime_rl/ruler.py)):** An in-family `thinkingmachines/Inkling-2-Small` judge runs inside a `python_repl` sandbox inspecting all `G=4` Root + Depth-1 child transcripts per group. Strict verifiable-first bounds (`fail ∈ [0.00, 0.65]`, `pass ∈ [0.70, 1.00]`) make judge hacking mathematically impossible — and auditing all **`600` judged groups** across Stages 4a–4c found **`0 / 499` (`0.00%`) raw pass-vs-fail ordering inversions**.
- **Exact TITO Turn-Level Credit Assignment ([`src/inkling_prime_rl/tito.py`](src/inkling_prime_rl/tito.py), [`src/inkling_prime_rl/train.py`](src/inkling_prime_rl/train.py)):** `rollout.py` stamps `builder.current_turn_index` onto every Root turn for 1:1 `TITOSegment` alignment. Per-turn judge scores (`[-1, +1]`) are group-normalized (`std_floor=0.25`, `clip=[-2, 2]`) and blended at `turn_credit_weight=0.25`, cleanly flipping wasteful turns negative inside passing trajectories (`566` turns) and rescuing clean fan-out turns inside failing trajectories (`267` turns).
- **Controlled Judge-Scaling Ablation (`8t` Stage 4b → `20t` Stage 4c, `+$1.01` Tinker spend):**

| Metric | Stage 4b (`8t` Judge) | Stage 4c (`20t` Judge + Retry) | Δ |
|---|---:|---:|---:|
| Judge verdicts `ok` | `166 / 200` (`83.0%`) | **`199 / 200` (`99.5%`)** | **`+16.5 pts`** |
| `rlm_mapreduce_pairs` / `scale800` coverage | `52.0%` / `56.0%` | **`100.0%` / `100.0%`** | **`+48` / `+44 pts`** |
| All-Pass / All-Fail ties broken | `93.0%` / `54.2%` | **`100.0%` / `100.0%`** | **`100%` info on `25/25` steps** |
| Raw pass-vs-fail judge inversions | `0 / 147` | **`0 / 197`** | **`0 / 499` total** |
| Held-out 17-task Dev `pass@1` | `67.65%` | **`85.29%`** | **`+17.64 pts`** |
| External 4-Bench Avg (`prime-agent`) | `59.51%` | **`66.07%`** | **`+6.56 pts`** |
| 25-step wall time / Tinker spend | `2h 45m` / `$31.92` | **`2h 31m` / `$32.93`** | **`-14m` / `+$1.01`** |

### vLLM LoRA Key Remapping Gotcha
`tinker_cookbook.weights.build_lora_adapter` exports attention weights under `base_model.model.language_model.layers.*.attn.*`, while `vllm/vllm-openai:nightly`'s `Inkling2` loader expects `base_model.model.model.llm.*` (otherwise silently ignoring all 288 tensors with `MAX |Δlogprob| = 0.0`). [`scripts/export_lora.py`](scripts/export_lora.py) automatically remaps all 288 keys and verifies non-zero logprob deltas live on H100.

---

## Quickstart

```bash
# Install dependencies & run unit tests (masking, 5-turn TITO, context folding, RULER, turn credit)
uv sync --frozen
.venv/bin/pytest tests/ -v

# Serve thinkingmachines/Inkling-2-Mini + inkling-prime-v2 via vLLM (--enable-lora)
vllm serve thinkingmachines/Inkling-2-Mini \
  --enable-lora --max-lora-rank 32 \
  --lora-modules inkling-prime-v2=SJCaldwell/inkling-prime-v2 \
  --enable-auto-tool-choice \
  --tool-call-parser inkling \
  --reasoning-parser inkling \
  --max-model-len 131072

# Or deploy on Modal 1xH100 (30m idle auto-stop)
.venv/bin/modal deploy scripts/modal_serve_inkling.py

# Run RLM paper benchmarks through unmodified headless prime-agent
.venv/bin/python -m rlm_evals.run_eval \
  --provider modal-inkling \
  --model inkling-prime-s4c-turn-ruler-20t \
  --benchmarks browsecomp_plus,codeqa,oolong,oolong_pairs \
  --limit 10 --concurrency 4 --resume \
  --run-name s4c-turn-ruler-20t-inkling-prime

# Compare all runs side-by-side
.venv/bin/python -m rlm_evals.compare \
  base-inkling2-mini v1-inkling-prime s3a-sft-inkling-prime \
  s3b-step25-inkling-prime s3b-step50-inkling-prime \
  s4a-ruler-step25-inkling-prime s4b-turn-ruler-step25-inkling-prime \
  s4c-turn-ruler-20t-inkling-prime

# Stop Modal H100 immediately when done
.venv/bin/modal app stop inkling-2-mini-serve --yes
```

See [`rlm_evals/README.md`](rlm_evals/README.md) for full benchmark details (`s_niah`, `oolong`, `oolong_pairs`, `codeqa`, `browsecomp_plus`).

# RLM Paper Eval Harness (`prime-agent`)

Local evaluation harness implementing the benchmarks from **Recursive Language Models**
(Zhang, Kraska & Khattab, arXiv:2512.24601v3 / `rlm.pdf`) against **unmodified headless `prime-agent`**.

Swap any model configured in `~/.prime/agent/models.json` (`thinkingmachines/Inkling-2-Mini`,
`inkling-prime-v1`, or future Stage-3 RLM-elicited adapters) with one CLI flag and compare
accuracy + RLM telemetry (`turns`, `subagent_spawns`, `t1_unk%`, `tool_err%`, `wall_p50`)
side-by-side.

## Benchmarks Included

| Benchmark | Source | Complexity | Metric | Default Size |
|---|---|---:|---|---:|
| `s_niah` | Synthetic RULER-style S-NIAH (Fig. 1) | $O(1)$ | Exact / needle match | 50 tasks @ 64K tok |
| `oolong` | `oolongbench/oolong-synth` (`trec_coarse`, Table 1) | $O(N)$ | Official OOLONG score (`0.75^|Δ|` numeric, exact label) | 50 tasks @ 131K tok |
| `oolong_pairs` | All 20 verbatim Appendix D.1 queries (Table 1) | $O(N^2)$ | Pair-set F1 over `(u1, u2)` | 20 tasks @ 32K tok |
| `codeqa` | `zai-org/LongBench-v2` (`Code Repository Understanding`, Table 1) | Repo QA | Multiple-choice accuracy | 50 tasks (23K–4M tok) |
| `browsecomp_plus` | `Tevatron/browsecomp-plus` (decrypted shard 0, Table 1 / App. D.2) | Multi-hop | Normalized accuracy + token F1 | 50 tasks × 100 docs (`--bc-docs 1000` for Table 1) |

Context is always offloaded to the isolated task workspace (`context.txt` or `documents/` +
`documents_index.json`) so `prime-agent` inspects it via `python_repl` and can spawn parallel
`rlm.spawn()` / `rlm.spawn_many()` subagents.

## 1. Spin Up / Stop Modal (1×H100 serving BOTH Base + v1)

```bash
# Deploy (auto-stops after 30 min idle, max 1xH100)
.venv/bin/modal deploy scripts/modal_serve_inkling.py

# Stop immediately when finished
.venv/bin/modal app stop inkling-2-mini-serve
```

## 2. Run Base vs. v1 vs. Stage-3 Adapter

```bash
# Vanilla Inkling-2-Mini in prime-agent
uv run --no-sync python -m rlm_evals.run_eval \
  --provider modal-inkling \
  --model thinkingmachines/Inkling-2-Mini \
  --benchmarks s_niah,oolong,oolong_pairs,codeqa \
  --limit 10 \
  --concurrency 4 \
  --resume \
  --run-name base-inkling2-mini

# Shipped v1 LoRA (SJCaldwell/inkling-prime-v1) in prime-agent
uv run --no-sync python -m rlm_evals.run_eval \
  --provider modal-inkling \
  --model inkling-prime-v1 \
  --benchmarks s_niah,oolong,oolong_pairs,codeqa \
  --limit 10 \
  --concurrency 4 \
  --resume \
  --run-name v1-inkling-prime

# Optional: include BrowseComp-Plus (downloads ~450 MB shard 0 once into rlm_evals/data_cache/)
uv run --no-sync python -m rlm_evals.run_eval \
  --provider modal-inkling \
  --model inkling-prime-v1 \
  --benchmarks browsecomp_plus \
  --bc-docs 100 \
  --limit 10 \
  --run-name v1-inkling-prime-bc100
```

## 3. Compare Runs Side-by-Side

```bash
uv run --no-sync python -m rlm_evals.compare base-inkling2-mini v1-inkling-prime
# Or show every run in rlm_evals/results/:
uv run --no-sync python -m rlm_evals.compare --all
```

Every episode saves its scored summary (`<task_id>.json`) and raw `prime-agent --mode json`
event stream (`<task_id>.events.jsonl`) under `rlm_evals/results/<run_name>/<benchmark>/`.

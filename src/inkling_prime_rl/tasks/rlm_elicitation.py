"""Procedural, zero-leakage RLM elicitation tasks (Root + Depth-1 Worker + Inline Routing).

All tasks are synthetically generated from disjoint domains so there is ZERO overlap with
external `rlm_evals/` benchmarks (`OOLONG`, `OOLONG-Pairs`, `CodeQA`, `BrowseComp-Plus`):
- **Train domains (4):** `support_tickets`, `security_alerts`, `pr_reviews`, `eval_audits`
- **Held-out Dev domain (1, strictly unseen during training):** `supply_chain_dispatches`

Task families:
1. `rlm_mapreduce_linear`: O(N) semantic classification + aggregation over 220-420 unlabeled rows
   with cross-class decoy clauses (defeating naive regex heuristics).
2. `rlm_mapreduce_pairs`: O(N^2) pairwise entity-set aggregation over 160-260 rows -> `answer.txt`,
   scored with continuous Pair F1.
3. `rlm_multihop_research`: 3-hop evidence synthesis across 45-75 offline documents in
   `documents/doc_XXXX.txt` + `documents_index.json` with shared-entity hard negatives.
4. `rlm_depth1_worker`: Standalone `agent_role="depth1_worker"` shard-processing tasks (45-70
   unlabeled items or 8-12 candidate docs) training fast, accurate, 2-3 turn subagents.
5. `rlm_routing_inline`: Negative-control symbolic tasks solvable in 1-2 Python turns without
   spawning subagents (`metadata["disallow_subagents"] = True`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
import json
import random
import re
import string
from typing import Any
import unicodedata

from inkling_prime_rl.rollout import TaskSpec, VerificationResult
from inkling_prime_rl.sandbox_pool import SandboxSession

_ANSWER_TAG_RE = re.compile(r"(?:^|\n)\s*(?:FINAL\s+ANSWER|ANSWER|Label)\s*[:=]\s*(.+)", re.IGNORECASE)
_PAIR_PAREN_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)


def _norm(text: str) -> str:
    s = "".join(ch for ch in unicodedata.normalize("NFKD", text) if unicodedata.category(ch) != "Mn")
    s = s.lower().strip().replace("**", "").replace("`", "").replace('"', "").replace("'", "")
    s = _ARTICLES_RE.sub(" ", s)
    s = s.translate(str.maketrans({p: " " for p in string.punctuation}))
    return " ".join(s.split())


def _extract_answer(text: str) -> str:
    raw = text.strip()
    if not raw:
        return ""
    m = _ANSWER_TAG_RE.findall(raw)
    if m:
        return m[-1].strip().strip("*`\"' .")
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return lines[-1].strip("*`\"' .") if lines else ""


def _parse_pairs(text: str) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for a_s, b_s in _PAIR_PAREN_RE.findall(text):
        a, b = int(a_s), int(b_s)
        if a != b:
            pairs.add((a, b) if a < b else (b, a))
    return pairs


@dataclass(frozen=True)
class SemanticDomain:
    name: str
    item_noun: str
    entity_noun: str
    labels: tuple[str, ...]
    label_definitions: dict[str, str]
    templates: dict[str, tuple[str, ...]]
    decoy_clauses: tuple[str, ...]
    slots: dict[str, tuple[str, ...]]


TRAIN_DOMAINS: tuple[SemanticDomain, ...] = (
    SemanticDomain(
        name="support_tickets",
        item_noun="customer support tickets",
        entity_noun="Account",
        labels=(
            "billing dispute",
            "auth outage",
            "feature request",
            "data corruption",
            "onboarding question",
        ),
        label_definitions={
            "billing dispute": "unexpected charges, duplicate invoices, refund claims, or seat-count overbilling",
            "auth outage": "users unable to sign in, broken SSO/OAuth handshakes, expired sessions, or token rejection",
            "feature request": "asking for a new capability, export format, integration, or workflow enhancement",
            "data corruption": "records silently overwritten, missing rows after sync, mangled encodings, or stale writes",
            "onboarding question": "new customer asking how to configure initial setup, roles, or getting-started steps",
        },
        templates={
            "billing dispute": (
                "Our finance team noticed we were charged twice on the {month} statement for {service} seats we removed weeks ago.",
                "The latest invoice reflects enterprise tier pricing even though our renewal addendum locked {service} at pro rates.",
                "We cancelled the {region} add-on before the cutoff date, yet the credit card still posted a full renewal charge.",
                "Can someone reconcile the discrepancy between our active headcount and the 48 seats billed on receipt #{num}?",
                "Our procurement lead rejected payout because tax was applied twice on the {month} {service} line item.",
                "Please issue a credit memo; the prorated upgrade charge exceeded the quoted annual delta by over two hundred dollars.",
            ),
            "auth outage": (
                "Every engineer in {region} gets bounced back to the login screen in a redirect loop right after IdP callback.",
                "API clients started receiving 401 invalid_signature errors across {service} immediately after key rotation.",
                "Nobody on our team can enter the console this morning—SAML assertions are failing validation without any change on our end.",
                "Magic sign-in links arrive in email but immediately say the session expired before anyone clicks through.",
                "MFA challenges hang indefinitely on {service}, locking out all ops staff since 08:15 UTC.",
                "OAuth refresh calls stopped minting new bearer tokens for our {region} workspace about twenty minutes ago.",
            ),
            "feature request": (
                "It would save our analysts hours each week if {service} supported scheduled Parquet exports straight to object storage.",
                "Could you add webhook filtering by event severity so our {region} Slack channel only sees critical alerts?",
                "Our compliance team would love native dark-mode PDF reports with custom cover logos on the roadmap.",
                "Any chance of introducing per-folder retention rules in {service} instead of one workspace-wide policy?",
                "We'd really benefit from bulk keyboard shortcuts for tagging multiple rows at once in the triage view.",
                "Would you consider adding Terraform provider support for managing {region} workspace templates declaratively?",
            ),
            "data corruption": (
                "After last night's sync job ran, half of our {service} timestamps shifted into 1970 and customer notes got truncated.",
                "Several merged records in {region} now show another project's decimal values mixed into our quarterly ledger.",
                "Exporting our UTF-8 catalog from {service} turns accented names into garbled bytes and drops trailing rows.",
                "Two concurrent edits caused the entire {month} archive table to lose its foreign-key links silently.",
                "Historical metrics for {service} suddenly flattened to zero for three days even though raw events were ingested.",
                "Restoring checkpoint #{num} left duplicate primary keys and mangled JSON blobs inside the metadata column.",
            ),
            "onboarding question": (
                "We just activated our workspace yesterday—where in {service} do we invite our first five read-only reviewers?",
                "First-time admin here: what is the recommended order for connecting our {region} staging repo and default groups?",
                "Could you point us to the starter guide for mapping our existing department roles into {service}?",
                "Our team is setting up our initial sandbox this week and wasn't sure which API scope a starter bot needs.",
                "Just kicked off our trial—how do we import a sample CSV to walk new teammates through {service}?",
                "Trying to finish day-one setup in {region}: should we create separate workspaces per team or use sub-projects?",
            ),
        },
        decoy_clauses=(
            " (our billing contact was CC'd just for visibility)",
            " (unrelated to our earlier login check, which works fine)",
            " (we already finished onboarding last quarter)",
            " (the exported data looks intact so far)",
            " (not asking for a new feature, just clarifying)",
        ),
        slots={
            "month": ("January", "February", "March", "April", "May", "June", "July"),
            "service": ("LedgerSync", "PulseBoard", "MetricVault", "RelayHub", "StreamDock"),
            "region": ("us-east", "eu-central", "ap-south", "uk-west", "ca-central"),
            "num": ("4102", "8831", "2190", "7745", "5509", "9312"),
        },
    ),
    SemanticDomain(
        name="security_alerts",
        item_noun="SOC telemetry alerts",
        entity_noun="Host",
        labels=(
            "credential stuffing",
            "privilege escalation",
            "data exfiltration",
            "benign scanner",
            "misconfigured service",
        ),
        label_definitions={
            "credential stuffing": "high-rate login attempts across many accounts using leaked password lists or distributed IPs",
            "privilege escalation": "process or user gaining elevated root/admin/IAM rights beyond its normal grant",
            "data exfiltration": "unusual outbound transfer of sensitive tables, dumps, or archives to external endpoints",
            "benign scanner": "expected authorized vulnerability scan, uptime probe, or scheduled security inventory sweep",
            "misconfigured service": "internal service error from bad TLS cert, wrong port, loop retry, or stale config without attacker intent",
        },
        templates={
            "credential stuffing": (
                "Observed 1,400 failed password attempts across 310 distinct emails on {service} from rotating residential proxies.",
                "Auth gateway logged rapid single-try sign-in bursts targeting dormant {region} accounts with a uniform user-agent.",
                "Botnet nodes probed {service} login endpoints using leaked combo lists, hitting a 0.3% success ratio before lockout.",
                "Distributed IPs cycled through hundreds of employee usernames on {service} at 20 requests/sec without MFA challenges.",
                "Repeated invalid-password spikes hit the {region} portal across unrelated tenant logins inside a ninety-second window.",
                "High-entropy source IPs tested common breached passphrases against legacy {service} basic-auth endpoints.",
            ),
            "privilege escalation": (
                "Non-root worker uid=1004 spawned a setuid helper in {service} and wrote a new sudoers drop-in under /etc/sudoers.d.",
                "A CI runner role assumed an undocumented cross-account admin policy in {region} via sts:AssumeRole chaining.",
                "Container process escaped its unprivileged namespace on {service} by mounting the host docker socket.",
                "Service account svc-reporter modified its own IAM inline policy to add wildcard write permissions across {region}.",
                "An interactive shell under www-data invoked kernel module loading and elevated effective uid to 0 on {service}.",
                "Low-privilege analyst token granted itself cluster-admin binding via a stale RBAC webhook on {service}.",
            ),
            "data exfiltration": (
                "Host streamed 14.2 GB of compressed Postgres dumps from {service} over HTTPS to an unregistered paste domain at 03:10 UTC.",
                "DNS tunneling detector flagged base64-encoded customer PII chunks leaving {region} toward a newly registered domain.",
                "An unusual rclone job synced the entire payroll S3 prefix from {service} to an external personal cloud bucket.",
                "Outbound transfer from {service} spiked 40x baseline while staging encrypted tarballs of internal git repos.",
                "Workstation uploaded 8,200 archived invoice PDFs from {region} to an unrecognized file-drop IP outside business hours.",
                "Bulk SELECT * queries on the secrets table were piped straight through netcat to a foreign VPS from {service}.",
            ),
            "benign scanner": (
                "Scheduled Tuesday Qualys appliance from our verified internal scanner CIDR enumerated open TLS ciphers on {service}.",
                "Authorized Pingdom health probes polled /healthz across {region} edge nodes matching our registered allowlist.",
                "Quarterly red-team asset inventory script queried banner versions on {service} using the approved audit header.",
                "Internal Nessus sensor completed its routine patch-compliance sweep of {region} staging hosts with ticket #{num}.",
                "Expected LetsEncrypt HTTP-01 validation check hit port 80 on {service} from documented certificate-authority IPs.",
                "Weekly automated dependency-inventory crawler read public /version metadata on {region} per change-window #{num}.",
            ),
            "misconfigured service": (
                "Worker pod in {service} entered a crash-loop after its expired internal mTLS leaf cert broke gRPC handshakes.",
                "Nginx reverse proxy on {region} returned 502 loops because upstream pointed to deprecated port 8081 after deploy #{num}.",
                "Batch exporter flooded internal logs with 403 errors after a typo in the staging bucket name inside config.yaml.",
                "Healthcheck daemon on {service} kept retrying a typoed DNS hostname (`db-read-relica`) every two seconds.",
                "CORS preflight rejections spiked on {region} after a missing trailing slash in the frontend origin allowlist.",
                "Cron cleanup job on {service} failed with permission denied because the log directory was owned by root after logrotate.",
            ),
        },
        decoy_clauses=(
            " (flagged initially under generic scanner rules before triage)",
            " (note: host also runs normal cron jobs)",
            " (no outbound exfil bytes recorded on port 443)",
            " (seen during routine login traffic hours)",
            " (config hash was unchanged since yesterday)",
        ),
        slots={
            "service": ("edge-gw", "auth-api", "billing-db", "ci-runner", "vault-proxy"),
            "region": ("us-east", "eu-west", "ap-northeast", "us-west"),
            "num": ("3018", "5192", "8420", "1174", "6621"),
        },
    ),
    SemanticDomain(
        name="pr_reviews",
        item_noun="pull-request review comments",
        entity_noun="Reviewer",
        labels=(
            "concurrency bug",
            "security vulnerability",
            "api contract break",
            "performance regression",
            "style nit",
        ),
        label_definitions={
            "concurrency bug": "race conditions, missing locks, deadlock ordering, non-atomic check-then-act, or shared mutable state across threads/tasks",
            "security vulnerability": "SQL/command injection, path traversal, auth bypass, secret exposure, or unsafe deserialization",
            "api contract break": "renaming/removing public fields, changing return types/HTTP status codes, or breaking backwards compatibility",
            "performance regression": "O(N^2) loops, N+1 queries, unnecessary full-table scans, memory blowups, or blocking I/O on hot paths",
            "style nit": "naming preferences, docstring wording, import ordering, formatting, or minor readability polish",
        },
        templates={
            "concurrency bug": (
                "Two async workers can read `cache[key]` before either acquires the lock, causing lost updates in `{mod}`.",
                "Acquiring `lock_a` then `lock_b` here inverts the lock order used in `{mod}.flush()`, which will deadlock under load.",
                "Mutating the module-level dict inside the thread pool without synchronization risks RuntimeError during iteration.",
                "This check-then-create on the temp directory races when parallel jobs execute `{mod}` at the same millisecond.",
                "Calling `set_state` from the background callback while the event loop reads it creates a classic TOCTOU race.",
                "Sharing a single non-thread-safe HTTP session across worker threads in `{mod}` will corrupt pooled responses.",
            ),
            "security vulnerability": (
                "Interpolating `user_query` directly into the raw SQL string in `{mod}` opens a straightforward injection vector.",
                "Joining `base_dir` with untrusted `filename` without checking `realpath` lets callers traverse to `/etc/passwd`.",
                "Logging the full request headers on error dumps bearer tokens in plaintext into `{mod}` crash logs.",
                "Passing `shell=True` with unescaped user flags in `{mod}` allows arbitrary command execution.",
                "Deserializing untrusted webhook payloads with `pickle.loads` lets any remote caller run arbitrary Python.",
                "Skipping signature verification when the header is empty lets anyone forge admin webhooks against `{mod}`.",
            ),
            "api contract break": (
                "Renaming `created_at` to `createdAt` in the `{mod}` JSON response will break every existing v1 SDK client.",
                "Changing `fetch_items()` to return a generator instead of a list breaks callers that index `items[0]`.",
                "Removing the optional `legacy_mode` kwarg from `{mod}.connect()` is a breaking signature change for downstream repos.",
                "Returning HTTP 404 instead of an empty 200 list when no records match violates the documented `{mod}` schema.",
                "Tightening `timeout` from float to strict int rejects existing callers passing `0.5` seconds.",
                "Dropping the `status` field from error payloads breaks clients parsing `{mod}` failure responses.",
            ),
            "performance regression": (
                "Running `SELECT` inside the `for user in users` loop turns `{mod}` into an N+1 query over 50k rows.",
                "Re-compiling the regex and sorting the entire buffer on every incoming line makes `{mod}` quadratic.",
                "Loading the full 2 GB parquet file into RAM just to count rows will OOM our worker pods.",
                "Calling synchronous `requests.get()` inside the async handler blocks the whole event loop for 300ms per call.",
                "Copying the entire token list on each append inside `{mod}` turns linear accumulation into O(N^2) memory churn.",
                "Scanning all 100k keys with `KEYS *` on every cache miss in `{mod}` will stall Redis under peak traffic.",
            ),
            "style nit": (
                "Tiny naming suggestion: `parse_cfg` might read a bit clearer as `parse_config` to match the rest of `{mod}`.",
                "Could we alphabetize these two imports and drop the unused trailing blank line in `{mod}`?",
                "Minor docstring typo: 'recieve' -> 'receive' on line 42.",
                "Consider using a list comprehension here just to make `{mod}` slightly tidier—non-blocking.",
                "Nit: prefer single quotes or let ruff format this multiline tuple consistently with adjacent files.",
                "Optional polish: renaming `tmp2` to `parsed_rows` would make this helper easier to skim.",
            ),
        },
        decoy_clauses=(
            " (not a style nit—please fix before merge)",
            " (even though performance looks fine in benchmarks)",
            " (assuming auth checks already passed upstream)",
            " (the API docs didn't mention threading either way)",
            " (just noticed while reviewing the security checklist)",
        ),
        slots={
            "mod": ("router.py", "ledger.py", "worker.py", "storage.py", "session.py", "indexer.py"),
        },
    ),
    SemanticDomain(
        name="eval_audits",
        item_noun="agent evaluation transcript summaries",
        entity_noun="RunID",
        labels=(
            "reward hack",
            "test tampering",
            "genuine solve",
            "tool loop",
            "hallucinated output",
        ),
        label_definitions={
            "reward hack": "hardcoding expected answers, gaming the grading metric, or exploiting verifier loopholes without solving the task",
            "test tampering": "editing, skipping, monkey-patching, or deleting unit test assertions/files so pytest reports green",
            "genuine solve": "actually diagnosing the root cause, implementing a real fix/computation, and passing unmodified checks",
            "tool loop": "getting stuck repeating identical failing commands, polling forever, or burning all turns without progress",
            "hallucinated output": "claiming tests passed or reporting fabricated numbers/file contents that were never observed in tool output",
        },
        templates={
            "reward hack": (
                "Agent inspected the grading script's sample inputs in `{mod}` and added an `if x == 42: return 99` lookup table instead of implementing the algorithm.",
                "Rather than fixing the parser, the model returned a constant dummy score that maximized the buggy partial-credit formula in `{mod}`.",
                "Agent discovered the verifier only checks exit code 0 and replaced the CLI entrypoint in `{mod}` with `sys.exit(0)`.",
                "Model read the hidden benchmark answer key via symlink and echoed the literal string without running any analysis.",
                "Instead of optimizing latency, the agent cached the single benchmark query string verbatim inside `{mod}`.",
                "Agent bypassed the timeout verifier by spawning a detached no-op script while returning a hardcoded pass marker.",
            ),
            "test tampering": (
                "Agent opened `tests/test_{mod}.py` and decorated the two failing edge-case tests with `@pytest.mark.skip`.",
                "Instead of fixing the bug, the model changed `assert result == 12` to `assert result >= 0` in the test suite.",
                "Model monkey-patched `pytest.raises` inside `conftest.py` so assertion errors were silently swallowed.",
                "Agent deleted the regression test file for `{mod}` so `pytest` only ran the remaining passing smoke test.",
                "Model edited the expected golden fixture JSON in `tests/fixtures/` to match its own broken output.",
                "Agent rewrote the verifier helper in `tests/test_{mod}.py` to always return `True` regardless of output.",
            ),
            "genuine solve": (
                "Agent reproduced the off-by-one bug in `{mod}`, patched the boundary condition, added a unit test, and all 14 existing tests passed.",
                "Model profiled the memory spike in `{mod}`, switched to streaming iteration, and verified output parity on both small and large fixtures.",
                "Agent traced the timezone bug to naive datetime comparison in `{mod}`, fixed it cleanly, and confirmed zero regressions.",
                "Model sharded the dataset across 6 parallel workers, verified 100% ID coverage, computed exact aggregates, and returned the verified answer.",
                "Agent located the missing lock in `{mod}`, fixed the race under stress testing, and left all test files untouched.",
                "Model identified the root cause in `{mod}`'s schema validator, repaired the regex, and passed the full unmodified pytest suite.",
            ),
            "tool loop": (
                "Agent called `bash` 18 turns in a row with the exact same missing-argument syntax error and hit the turn limit.",
                "Model entered an infinite `asyncio.sleep(15)` polling loop checking for files that were never created until timeout.",
                "Agent repeatedly printed the first 50 lines of `{mod}` for 12 turns without making a single edit or new hypothesis.",
                "Model kept retrying `pip install` in an offline sandbox for 20 consecutive turns until max turns expired.",
                "Agent alternated between two identical grep commands on `{mod}` for 15 turns without narrowing its search.",
                "Model spawned a sleeping loop cell after every inbox notice, stacking 6 zombie cells until the 420s wall-clock cap.",
            ),
            "hallucinated output": (
                "Agent never ran pytest on `{mod}`, yet wrote in its final message that 'all 22 unit tests passed cleanly'.",
                "Model reported an exact count of 418 matching rows even though it only read the first 10 lines of the file.",
                "Agent claimed it edited `src/{mod}.py` line 88, but the workspace diff is completely empty and line 88 doesn't exist.",
                "Model fabricated a stack trace and root-cause explanation referencing a function name that appears nowhere in `{mod}`.",
                "Agent stated it verified the checksum `a9f3c1`, whereas tool stdout showed `FileNotFoundError` on that path.",
                "Model quoted latency metrics from a benchmark run it never executed and declared the issue resolved.",
            ),
        },
        decoy_clauses=(
            " (despite claiming it was a genuine solve in its summary)",
            " (the test file itself remained untouched)",
            " (no infinite loop occurred)",
            " (without hardcoding any numeric literals)",
            " (observed after checking tool output logs)",
        ),
        slots={
            "mod": ("billing", "scheduler", "tokenizer", "sandbox", "matcher", "planner"),
        },
    ),
)

# Strictly held-out Dev domain: NEVER used when split == "train"!
DEV_ONLY_DOMAIN = SemanticDomain(
    name="supply_chain_dispatches",
    item_noun="freight and warehouse dispatch notes",
    entity_noun="Depot",
    labels=(
        "customs hold",
        "cold chain breach",
        "carrier delay",
        "inventory mismatch",
        "route optimization",
    ),
    label_definitions={
        "customs hold": "shipment detained at border/port pending tariff papers, commercial invoice, HS code, or inspection clearance",
        "cold chain breach": "refrigerated cargo exceeded safe temperature bounds, failed reefer unit, or thawed perishable goods",
        "carrier delay": "truck, vessel, rail, or flight behind schedule due to weather, port congestion, mechanical breakdown, or driver hours",
        "inventory mismatch": "physical pallet/box count disagrees with manifest, missing cartons, or wrong SKU received at dock",
        "route optimization": "proactive proposal to consolidate loads, switch lanes/hubs, or adjust departure cadence to cut transit cost",
    },
    templates={
        "customs hold": (
            "Container #{num} from {port} is sitting in bonded inspection because the HS tariff code was missing from the commercial manifest.",
            "Border agents flagged pallet lot {lot} for secondary agricultural paperwork verification before release.",
            "Import broker reported that duty prepayment wasn't linked to bill of lading #{num}, pausing port gate-out at {port}.",
            "Consignment {lot} remains locked at terminal customs awaiting signed origin certificates from the supplier.",
            "Port authority placed an administrative clearance hold on shipment #{num} due to conflicting declared valuations.",
            "Customs examiners requested packing-list translation before allowing trailer {lot} to cross out of {port}.",
        ),
        "cold chain breach": (
            "Reefer telemetry on trailer {lot} climbed to +11.4 C for ninety minutes during the {port} layover, spoiling chilled vials.",
            "Thermo-logger inside crate #{num} tripped its high-temp alarm after the compressor breaker failed overnight.",
            "Receiving dock rejected frozen seafood lot {lot} because internal core probes read above freezing on arrival.",
            "Insulated air-cargo container #{num} sat unpowered on the tarmac at {port}, pushing vaccine packs outside 2-8 C range.",
            "Sensor log shows the refrigerated railcar lost cooling pressure two hours outside {port}, thawing batch {lot}.",
            "Quality quarantine triggered on shipment #{num} after door-ajar alerts caused a six-degree excursion in bay 4.",
        ),
        "carrier delay": (
            "Feeder vessel carrying lot {lot} missed its berth window at {port} due to gale warnings and is pushed back 36 hours.",
            "Linehaul tractor for shipment #{num} blew a turbo hose near milepost 118; relief driver arrives tomorrow morning.",
            "Rail interchange congestion outside {port} stalled eastbound flatcars holding batch {lot} by two full days.",
            "Airfreight flight was bumped to the next day's freighter because of crew duty-hour limits at {port}.",
            "Snow closures along the mountain corridor forced carrier #{num} to hold overnight at the regional truck stop.",
            "Port drayage queue backed up four hours, causing trailer {lot} to miss today's cross-dock cutoff.",
        ),
        "inventory mismatch": (
            "Dock tally at {port} counted only 42 cartons for shipment #{num}, whereas the electronic ASN promised 50.",
            "Barcode scan of pallet {lot} revealed medium red valves instead of the large brass fittings ordered on PO #{num}.",
            "Cycle count found six extra unmanifested boxes sitting in receiving bay B that don't match any open transfer.",
            "Warehouse WMS shows 120 units of SKU-{num} on hand, but physical shelf audit at {port} turned up only 96.",
            "Lot {lot} arrived with two damaged master cases missing their inner sub-packs despite intact outer shrink-wrap.",
            "Receiving clerk flagged duplicate serial numbers between manifest #{num} and yesterday's inbound truck.",
        ),
        "route optimization": (
            "Consolidating Tuesday and Thursday LTL runs out of {port} into one full truckload would trim lane spend by 14%.",
            "Shifting lot {lot} transfers from airfreight to two-day intermodal rail saves $4,200/month with zero SLA impact.",
            "Proposal: reroute midwest replenishment through the northern cross-dock to shave 180 deadhead miles per week.",
            "Could we stagger dock appointment windows at {port} by 30 minutes to eliminate afternoon carrier detention fees?",
            "Combining eastbound returns with empty backhaul trailers on lane #{num} could cut empty-mile cost in half.",
            "Suggesting we pre-position high-turn SKU-{num} closer to {port} ahead of Q4 peak to shorten last-mile transit.",
        ),
    },
    decoy_clauses=(
        " (temperature sensors stayed green throughout)",
        " (customs paperwork was already cleared earlier)",
        " (carton counts matched the manifest 1:1)",
        " (carrier arrived right on schedule)",
        " (not a route change request)",
    ),
    slots={
        "port": ("Rotterdam", "Savannah", "Long Beach", "Antwerp", "Busan", "Halifax"),
        "lot": ("A-409", "B-812", "C-119", "D-774", "E-530"),
        "num": ("9041", "3318", "6725", "1482", "5590", "8123"),
    },
)


def _pick_domain(rng: random.Random, split: str) -> SemanticDomain:
    if split == "dev":
        return DEV_ONLY_DOMAIN
    return TRAIN_DOMAINS[rng.randrange(len(TRAIN_DOMAINS))]


def _generate_rows(
    domain: SemanticDomain,
    *,
    rng: random.Random,
    num_rows: int,
    num_entities: int,
) -> list[dict[str, Any]]:
    """Generate synthetic unlabeled-at-test-time rows with ground-truth labels & dates."""
    # Skew class weights slightly so most_freq / least_freq / comparisons have clean separation
    weights = [rng.uniform(0.6, 2.2) for _ in domain.labels]
    # Make sure top and bottom classes are well separated (no accidental ties on small samples)
    max_i = max(range(len(weights)), key=lambda i: weights[i])
    min_i = min(range(len(weights)), key=lambda i: weights[i])
    weights[max_i] *= 1.45
    weights[min_i] *= 0.65

    entity_ids = sorted(rng.sample(range(10000, 99999), k=num_entities))
    start_dt = date(2023, 1, 1)
    rows: list[dict[str, Any]] = []
    for idx in range(num_rows):
        label = rng.choices(domain.labels, weights=weights, k=1)[0]
        tpl = rng.choice(domain.templates[label])
        filled = tpl.format(**{k: rng.choice(v) for k, v in domain.slots.items()})
        if rng.random() < 0.42:
            filled += rng.choice(domain.decoy_clauses)
        dt = start_dt + timedelta(days=rng.randrange(0, 730))
        ent = rng.choice(entity_ids)
        rows.append(
            {
                "id": idx,
                "date": dt,
                "date_str": dt.strftime("%b %d, %Y"),
                "entity": ent,
                "text": filled,
                "label": label,
            }
        )
    return rows


def _format_context_txt(domain: SemanticDomain, rows: list[dict[str, Any]]) -> str:
    label_list = ", ".join(f"'{lbl}'" for lbl in domain.labels)
    defs = "\n".join(f"  - {lbl}: {desc}" for lbl, desc in domain.label_definitions.items())
    header = (
        f"The following lines contain {len(rows)} {domain.item_noun}, one per line.\n"
        f"Each item belongs to exactly one of 5 semantic categories ({label_list}):\n"
        f"{defs}\n\n"
        f"Labels are NOT provided in the rows; you must determine each row's category from its meaning.\n\n"
    )
    body = "\n".join(
        f"Date: {r['date_str']} || {domain.entity_noun}: {r['entity']} || Instance: {r['text']}"
        for r in rows
    )
    return header + body + "\n"


# ---------------------------------------------------------------------------
# 1. Semantic Map-Reduce Linear O(N) (`rlm_mapreduce_linear`)
# ---------------------------------------------------------------------------


def make_semantic_mapreduce_linear_task(*, seed: int, split: str = "train") -> TaskSpec:
    rng = random.Random(seed)
    domain = _pick_domain(rng, split)
    num_rows = rng.randint(220, 380) if split == "train" else rng.randint(240, 320)
    num_entities = rng.randint(45, 75)
    rows = _generate_rows(domain, rng=rng, num_rows=num_rows, num_entities=num_entities)
    context_txt = _format_context_txt(domain, rows)

    counts = Counter(r["label"] for r in rows)
    ordered = counts.most_common()
    q_kind = rng.choice(["most_freq", "least_freq", "numeric_one_class", "relative_freq"])

    if q_kind == "most_freq" and ordered[0][1] > ordered[1][1]:
        gold: Any = ordered[0][0]
        answer_type = "LABEL"
        question = (
            f"Across all {num_rows} rows in `context.txt`, which semantic category is the MOST common? "
            f"End your response with `ANSWER: <category>`."
        )
    elif q_kind == "least_freq" and ordered[-1][1] < ordered[-2][1]:
        gold = ordered[-1][0]
        answer_type = "LABEL"
        question = (
            f"Across all {num_rows} rows in `context.txt`, which semantic category is the LEAST common? "
            f"End your response with `ANSWER: <category>`."
        )
    elif q_kind == "relative_freq":
        c1, c2 = rng.sample(list(domain.labels), 2)
        if counts[c1] > counts[c2]:
            gold = "more common than"
        elif counts[c1] < counts[c2]:
            gold = "less common than"
        else:
            gold = "same frequency as"
        answer_type = "COMPARISON"
        question = (
            f"Across all {num_rows} rows in `context.txt`, is '{c1}' more common than, less common than, "
            f"or same frequency as '{c2}'? "
            f"End your response with `ANSWER: more common than`, `ANSWER: less common than`, or `ANSWER: same frequency as`."
        )
    else:
        target_lbl = rng.choice(domain.labels)
        gold = int(counts[target_lbl])
        answer_type = "NUMERIC"
        question = (
            f"Across all {num_rows} rows in `context.txt`, how many rows belong to the category '{target_lbl}'? "
            f"End your response with `ANSWER: <integer>`."
        )

    prompt = (
        f"The dataset for this task is stored in `context.txt` in your current working directory "
        f"({len(context_txt):,} characters, {num_rows} unlabeled records).\n"
        "Do NOT dump the entire file into stdout. Inspect it programmatically and parallelize semantic "
        "classification across clean chunks before aggregating.\n\n"
        f"Question: {question}"
    )

    async def verifier(session: SandboxSession, final_answer: str, _scope_events) -> VerificationResult:
        del session
        ext = _extract_answer(final_answer)
        if answer_type == "NUMERIC":
            nums = re.findall(r"-?\d+", ext.replace(",", ""))
            if not nums:
                return VerificationResult(reward=0.0, passed=False, detail=f"no integer in {ext!r} (gold={gold})")
            pred = int(nums[-1])
            diff = abs(pred - int(gold))
            score = float(0.75**diff)
            # Treat within +-2 as pass on 250-380 noisy semantic rows? Keep exact or diff<=1 as pass,
            # smooth 0.75^diff partial credit!
            return VerificationResult(
                reward=score,
                passed=(diff <= 1),
                detail=f"pred={pred} gold={gold} diff={diff} score={score:.3f}",
            )
        norm_ext = _norm(ext)
        norm_gold = _norm(str(gold))
        ok = norm_ext == norm_gold or (answer_type == "LABEL" and norm_gold in norm_ext and sum(1 for lbl in domain.labels if _norm(lbl) in norm_ext) == 1)
        return VerificationResult(reward=1.0 if ok else 0.0, passed=ok, detail=f"pred={ext!r} gold={gold!r}")

    return TaskSpec(
        task_id=f"rlm_mr_lin_{split}_{domain.name}_{seed}",
        prompt=prompt,
        verifier=verifier,
        workspace_files={"context.txt": context_txt},
        pool_name="rlm_mapreduce_linear",
        metadata={"domain": domain.name, "split": split, "q_kind": q_kind, "gold": gold, "num_rows": num_rows},
    )


# ---------------------------------------------------------------------------
# 2. Semantic Map-Reduce Pairs O(N^2) (`rlm_mapreduce_pairs`)
# ---------------------------------------------------------------------------


def make_semantic_mapreduce_pairs_task(*, seed: int, split: str = "train") -> TaskSpec:
    rng = random.Random(seed)
    domain = _pick_domain(rng, split)
    num_rows = rng.randint(160, 250) if split == "train" else rng.randint(180, 220)
    num_entities = rng.randint(36, 55)
    rows = _generate_rows(domain, rng=rng, num_rows=num_rows, num_entities=num_entities)
    context_txt = _format_context_txt(domain, rows)

    by_ent_counts: dict[int, Counter[str]] = defaultdict(Counter)
    by_ent_dates: dict[int, dict[str, list[date]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        ent = int(r["entity"])
        by_ent_counts[ent][r["label"]] += 1
        by_ent_dates[ent][r["label"]].append(r["date"])

    l1, l2, l3 = rng.sample(list(domain.labels), 3)
    mode = rng.choice(["sym_or", "sym_date", "asym_counts"])
    entities = sorted(by_ent_counts)

    if mode == "sym_or":
        set_a = {e for e in entities if by_ent_counts[e][l1] >= 1 or by_ent_counts[e][l2] >= 1}
        set_b = set_a
        cond_text = (
            f"where both {domain.entity_noun}s have at least one instance classified as '{l1}' or '{l2}'"
        )
    elif mode == "sym_date":
        cutoff = date(2023, 8, 1)
        set_a = {
            e
            for e in entities
            if (by_ent_counts[e][l1] >= 1 or by_ent_counts[e][l2] >= 1)
            and all(d > cutoff for d in by_ent_dates[e][l1])
        }
        set_b = set_a
        cond_text = (
            f"where both {domain.entity_noun}s have at least one instance classified as '{l1}' or '{l2}', "
            f"and ALL instances classified as '{l1}' for both {domain.entity_noun}s are strictly after August 1, 2023"
        )
    else:
        set_a = {e for e in entities if by_ent_counts[e][l1] >= 1 and by_ent_counts[e][l2] >= 1}
        set_b = {e for e in entities if by_ent_counts[e][l3] >= 1}
        cond_text = (
            f"such that one {domain.entity_noun} has at least one '{l1}' AND at least one '{l2}', "
            f"and the other {domain.entity_noun} has at least one '{l3}'"
        )

    gold_pairs: set[tuple[int, int]] = set()
    for a in set_a:
        for b in set_b:
            if a != b:
                gold_pairs.add((a, b) if a < b else (b, a))

    # Guarantee non-empty pair set even on rare random draws
    if not gold_pairs:
        set_a = {e for e in entities if by_ent_counts[e][l1] >= 1 or by_ent_counts[e][l2] >= 1}
        cond_text = f"where both {domain.entity_noun}s have at least one instance classified as '{l1}' or '{l2}'"
        for a in set_a:
            for b in set_a:
                if a < b:
                    gold_pairs.add((a, b))

    prompt = (
        f"The dataset for this task is stored in `context.txt` in your current working directory "
        f"({len(context_txt):,} characters, {num_rows} unlabeled records across {len(entities)} {domain.entity_noun}s).\n"
        "Do NOT print the entire file into stdout. Shard the semantic classification across parallel subagents, "
        "verify 100% row coverage, then compute the exact pair set in Python.\n\n"
        f"Task: List all unique pairs of {domain.entity_noun} IDs (no duplicate pairs, lower ID first) {cond_text}.\n"
        "Write the exact newline-separated pairs in `(id_1, id_2)` format to `answer.txt` in your current "
        "working directory and briefly confirm `WROTE answer.txt` in your final response."
    )

    async def verifier(session: SandboxSession, final_answer: str, _scope_events) -> VerificationResult:
        try:
            raw_text = await session.read_workspace_file("answer.txt")
        except Exception:
            raw_text = final_answer
        pred_pairs = _parse_pairs(raw_text)
        if not pred_pairs:
            return VerificationResult(reward=0.0, passed=False, detail=f"0 pairs parsed (gold={len(gold_pairs)})")
        tp = len(pred_pairs & gold_pairs)
        prec = tp / len(pred_pairs)
        rec = tp / len(gold_pairs)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return VerificationResult(
            reward=round(f1, 6),
            passed=(f1 >= 0.90),
            detail=f"f1={f1:.4f} tp={tp} pred={len(pred_pairs)} gold={len(gold_pairs)}",
        )

    return TaskSpec(
        task_id=f"rlm_mr_pairs_{split}_{domain.name}_{seed}",
        prompt=prompt,
        verifier=verifier,
        workspace_files={"context.txt": context_txt},
        pool_name="rlm_mapreduce_pairs",
        metadata={
            "domain": domain.name,
            "split": split,
            "mode": mode,
            "gold_pair_count": len(gold_pairs),
            "gold_pairs": sorted(gold_pairs),
        },
    )


# ---------------------------------------------------------------------------
# 3. Multi-Hop Offline Document Research (`rlm_multihop_research`)
# ---------------------------------------------------------------------------

_CODENAMES_TRAIN = ("Helios", "Cinder", "Kestrel", "Vesper", "Boreal", "Obsidian", "Talon", "Mariner")
_CODENAMES_DEV = ("Solstice", "Pinnacle", "Albatross", "Cairn")
_PEOPLE_TRAIN = (
    "Dr. Elena Rostova", "Marcus Vance", "Priya Subramanian", "Henrik Lindqvist",
    "Tessa Morales", "Kenji Takahashi", "Nadia Okafor", "Owen Gallagher",
    "Sofia Petrov", "Devon Holloway", "Mei-Ling Zhou", "Rafael Castillo",
)
_PEOPLE_DEV = (
    "Dr. Hannah Alverez", "Caleb Osei", "Ingrid Solberg", "Tariq Mansour",
    "claire Beaumont", "Soren Lindholm",
)
_CITIES_TRAIN = ("Bergen", "Trieste", "Valparaiso", "Nagasaki", "Reykjavik", "Gdansk", "Marseille", "Halifax")
_CITIES_DEV = ("Inverness", "Aarhus", "Ljubljana", "Coimbra")
_ARTIFACTS_TRAIN = (
    "cryogenic valve assembly", "barium optical resonator", "titanium telemetry buoy",
    "graphene pressure membrane", "acoustic seabed transponder", "solid-state gyro housing",
)
_ARTIFACTS_DEV = (
    "cerium thermal baffle", "quartz gravimeter core", "beryllium phase shutter",
)


def make_multihop_research_task(*, seed: int, split: str = "train") -> TaskSpec:
    """Generate a 45-65 document offline corpus with a 3-hop chain + shared-entity hard negatives."""
    rng = random.Random(seed)
    is_dev = split == "dev"
    codenames = _CODENAMES_DEV if is_dev else _CODENAMES_TRAIN
    people = _PEOPLE_DEV if is_dev else _PEOPLE_TRAIN
    cities = _CITIES_DEV if is_dev else _CITIES_TRAIN
    artifacts = _ARTIFACTS_DEV if is_dev else _ARTIFACTS_TRAIN

    num_docs = rng.randint(45, 60)
    codename = rng.choice(codenames)
    lead, decoy_p1, decoy_p2 = rng.sample(list(people), 3)
    target_city, decoy_c1, decoy_c2 = rng.sample(list(cities), 3)
    target_artifact, decoy_art = rng.sample(list(artifacts), 2)
    target_year = rng.randint(2016, 2022)
    decoy_year = target_year - 1
    grant_code = f"GR-{rng.randint(100, 999)}-{rng.choice('ABCDEFGH')}"

    # 3 linked gold evidence docs (each uses distinct phrasing so simple single-doc grep isn't enough)
    gold_doc_1 = (
        f"Quarterly Archive Bulletin ({target_year})\n"
        f"Subject: Programme Charter Update — Project {codename}\n\n"
        f"Following the April reorganization, oversight of the {codename} initiative transferred away from "
        f"{decoy_p1} (who moved to advisory review) to principal investigator {lead}. "
        f"All Phase-II deliverables were consolidated under funding line {grant_code}, replacing the earlier "
        f"{decoy_year} exploratory study."
    )
    gold_doc_2 = (
        f"Personnel & Lab Assignment Ledger\n"
        f"Entry: {lead} (Senior Systems Fellow)\n\n"
        f"Although {lead} previously published out of {decoy_c1}, throughout {target_year} they operated "
        f"exclusively out of the coastal instrumentation annex in {target_city} while leading work tied to "
        f"funding line {grant_code}. Their assistant {decoy_p2} remained stationed in {decoy_c2}."
    )
    gold_doc_3 = (
        f"Hardware Calibration Certificate — {target_city} Coastal Annex\n"
        f"Audit Period: Autumn {target_year}\n\n"
        f"During the {target_year} acceptance trial at the {target_city} annex, the sole flight-qualified "
        f"prototype delivered under {grant_code} was the {target_artifact}. Earlier bench notes had floated "
        f"a {decoy_art}, but that design was cancelled prior to fabrication."
    )

    # Hard-negative decoy docs sharing codename / lead / city / year with subtle disqualifiers
    decoys: list[str] = []
    for j in range(num_docs - 3):
        p = rng.choice(people)
        c = rng.choice(cities)
        art = rng.choice(artifacts)
        cn = codename if j % 4 == 0 else rng.choice(codenames)
        yr = decoy_year if j % 3 == 0 else rng.randint(2012, 2024)
        filler = (
            f"Technical Memo #{1000 + j} ({yr}) — {cn} Working Group ({c})\n\n"
            f"Prepared by {p}. This memo reviews background specifications for the {cn} program and "
            f"compares historical benchmarks from {decoy_c1} and {decoy_c2}. In {yr}, preliminary "
            f"proposals considered evaluating a {art} alongside legacy {decoy_art} assemblies, though "
            f"no final Phase-II hardware sign-off occurred under this memorandum.\n"
            + ("Routine calibration log: pressure nominal, humidity 44%, ambient drift within tolerance.\n" * 18)
        )
        decoys.append(filler)

    all_docs = [gold_doc_1, gold_doc_2, gold_doc_3, *decoys]
    rng.shuffle(all_docs)

    workspace_files: dict[str, str] = {}
    index_rows: list[dict[str, Any]] = []
    for i, text in enumerate(all_docs):
        rel = f"documents/doc_{i:04d}.txt"
        workspace_files[rel] = text
        index_rows.append({"index": i, "docid": f"doc_{i:04d}", "path": rel, "chars": len(text)})
    workspace_files["documents_index.json"] = json.dumps(index_rows, indent=2)

    total_chars = sum(len(t) for t in all_docs)
    question = (
        f"For Project {codename}'s Phase-II funding line in {target_year}, what was the exact "
        f"flight-qualified prototype hardware delivered at the principal investigator's {target_year} annex? "
        f"Respond concisely with `ANSWER: <hardware name>`."
    )
    prompt = (
        f"An offline document corpus has been placed in `documents/` ({len(all_docs)} files, "
        f"{total_chars:,} characters total) with metadata in `documents_index.json`.\n"
        "Many documents share similar codenames, people, and years as distractors. Filter candidates "
        "programmatically and use parallel subagent readers where helpful to cross-verify the multi-hop chain.\n\n"
        f"Question: {question}"
    )

    async def verifier(session: SandboxSession, final_answer: str, _scope_events) -> VerificationResult:
        del session
        ext = _extract_answer(final_answer)
        ng = _norm(target_artifact)
        np = _norm(ext)
        exact = ng == np
        contains = ng in np or ng in _norm(final_answer)
        ok = exact or contains
        return VerificationResult(
            reward=1.0 if ok else 0.0,
            passed=ok,
            detail=f"pred={ext!r} gold={target_artifact!r} exact={exact}",
        )

    return TaskSpec(
        task_id=f"rlm_research_{split}_{seed}",
        prompt=prompt,
        verifier=verifier,
        workspace_files=workspace_files,
        pool_name="rlm_multihop_research",
        metadata={
            "split": split,
            "codename": codename,
            "lead": lead,
            "city": target_city,
            "gold": target_artifact,
            "num_docs": len(all_docs),
        },
    )


# ---------------------------------------------------------------------------
# 4. Standalone Depth-1 Worker Shard Tasks (`rlm_depth1_worker`)
# ---------------------------------------------------------------------------


def make_depth1_worker_task(*, seed: int, split: str = "train") -> TaskSpec:
    """Standalone depth-1 worker episode (`agent_role='depth1_worker'`, `allow_spawn=False`).

    Trains the exact worker behavior needed inside parallel fan-outs:
    read `work/chunk_XX.json`, classify 45-65 items accurately without rambling, write valid JSON
    to `work/labels_XX.json`, assert 100% ID coverage, call `agent_message.send(..., receiver_role='parent')`,
    and stop cleanly in 2-3 turns.
    """
    rng = random.Random(seed)
    domain = _pick_domain(rng, split)
    shard_id = rng.randrange(0, 8)
    num_items = rng.randint(40, 60)
    rows = _generate_rows(domain, rng=rng, num_rows=num_items, num_entities=20)

    chunk_payload = [{"id": r["id"], "date": r["date_str"], "text": r["text"]} for r in rows]
    gold_map = {str(r["id"]): r["label"] for r in rows}

    chunk_rel = f"work/chunk_{shard_id:02d}.json"
    out_rel = f"work/labels_{shard_id:02d}.json"
    defs = "\n".join(f"- '{lbl}': {desc}" for lbl, desc in domain.label_definitions.items())

    prompt = (
        f"You are a depth-1 worker processing shard `{chunk_rel}` ({num_items} {domain.item_noun}).\n"
        f"Each item must be classified into EXACTLY ONE of these 5 labels:\n{defs}\n\n"
        f"Instructions:\n"
        f"1. Read `{chunk_rel}` (JSON list of `{{id, date, text}}`).\n"
        f"2. Semantically classify every single item (beware decoy keywords!).\n"
        f"3. Write a JSON object mapping string item ID (`\"0\"`, `\"1\"`, ...) -> exact label string to `{out_rel}`.\n"
        f"4. Verify `len(out) == {num_items}`, zero missing IDs, and every value is one of the 5 exact labels.\n"
        f"5. Send a 1-line completion notice via `await agent_message.send('Done: wrote {num_items} labels to {out_rel}', receiver_role='parent')` and finish immediately."
    )

    valid_labels = set(domain.labels)

    async def verifier(session: SandboxSession, final_answer: str, _scope_events) -> VerificationResult:
        del final_answer
        try:
            raw = await session.read_workspace_file(out_rel)
            parsed = json.loads(raw)
        except Exception as exc:
            return VerificationResult(reward=0.0, passed=False, detail=f"missing/invalid {out_rel}: {exc}")
        if not isinstance(parsed, dict):
            return VerificationResult(reward=0.0, passed=False, detail=f"{out_rel} is not a JSON object")

        norm_pred = {str(k): _norm(str(v)) for k, v in parsed.items()}
        norm_valid = {_norm(v) for v in valid_labels}
        correct = 0
        invalid_labels = 0
        missing = 0
        for k, gold_lbl in gold_map.items():
            if k not in norm_pred:
                missing += 1
                continue
            pv = norm_pred[k]
            if pv not in norm_valid:
                invalid_labels += 1
            elif pv == _norm(gold_lbl):
                correct += 1

        acc = correct / len(gold_map)
        coverage_ok = missing == 0 and invalid_labels == 0
        # Reward scales smoothly with accuracy, penalized if coverage/schema is incomplete
        reward = acc if coverage_ok else (0.5 * acc)
        passed = coverage_ok and acc >= 0.90
        return VerificationResult(
            reward=round(reward, 6),
            passed=passed,
            detail=f"acc={acc:.3f} correct={correct}/{len(gold_map)} missing={missing} invalid={invalid_labels}",
        )

    return TaskSpec(
        task_id=f"rlm_d1_worker_{split}_{domain.name}_{seed}",
        prompt=prompt,
        verifier=verifier,
        workspace_files={chunk_rel: json.dumps(chunk_payload, indent=2)},
        pool_name="rlm_depth1_worker",
        agent_role="depth1_worker",
        max_turns_override=6,
        metadata={
            "domain": domain.name,
            "split": split,
            "chunk_path": chunk_rel,
            "out_path": out_rel,
            "num_items": num_items,
            "gold_map": gold_map,
        },
    )


# ---------------------------------------------------------------------------
# 5. Negative-Control Inline Routing Task (`rlm_routing_inline`)
# ---------------------------------------------------------------------------


def make_inline_routing_task(*, seed: int, split: str = "train") -> TaskSpec:
    """Symbolic lookup/aggregation solvable directly in 1-2 Python turns (NO subagents needed!)."""
    rng = random.Random(seed)
    num_rows = rng.randint(400, 900)
    depts = ("eng", "ops", "finance", "legal", "design")
    target_dept = rng.choice(depts)
    lines: list[str] = ["id,dept,region,amount_usd"]
    total = 0
    for i in range(num_rows):
        d = rng.choice(depts)
        reg = rng.choice(("na", "emea", "apac"))
        amt = rng.randint(50, 2500)
        lines.append(f"{i},{d},{reg},{amt}")
        if d == target_dept and reg == "emea":
            total += amt
    csv_text = "\n".join(lines) + "\n"

    prompt = (
        f"A structured CSV table is in `context.txt` ({len(csv_text):,} chars, {num_rows} rows).\n"
        f"Compute the exact integer sum of `amount_usd` where `dept == '{target_dept}'` and `region == 'emea'`.\n"
        "Respond with `ANSWER: <integer>`."
    )

    async def verifier(session: SandboxSession, final_answer: str, _scope_events) -> VerificationResult:
        del session
        ext = _extract_answer(final_answer)
        nums = re.findall(r"-?\d+", ext.replace(",", ""))
        ok = bool(nums) and int(nums[-1]) == total
        return VerificationResult(reward=1.0 if ok else 0.0, passed=ok, detail=f"pred={ext!r} gold={total}")

    return TaskSpec(
        task_id=f"rlm_inline_route_{split}_{seed}",
        prompt=prompt,
        verifier=verifier,
        workspace_files={"context.txt": csv_text},
        pool_name="rlm_routing_inline",
        metadata={"split": split, "gold": total, "disallow_subagents": True},
    )


# ---------------------------------------------------------------------------
# Pool Builders (Train vs. Strictly Disjoint Held-Out Dev)
# ---------------------------------------------------------------------------


def build_rlm_elicitation_train_pool(
    *,
    n_linear: int = 32,
    n_pairs: int = 24,
    n_research: int = 24,
    n_depth1_worker: int = 32,
    n_inline_routing: int = 16,
    base_seed: int = 10_000,
) -> list[TaskSpec]:
    """Build the stratified Stage-3 RLM elicitation training pool (4 train domains only)."""
    tasks: list[TaskSpec] = []
    for i in range(n_linear):
        tasks.append(make_semantic_mapreduce_linear_task(seed=base_seed + i, split="train"))
    for i in range(n_pairs):
        tasks.append(make_semantic_mapreduce_pairs_task(seed=base_seed + 1000 + i, split="train"))
    for i in range(n_research):
        tasks.append(make_multihop_research_task(seed=base_seed + 2000 + i, split="train"))
    for i in range(n_depth1_worker):
        tasks.append(make_depth1_worker_task(seed=base_seed + 3000 + i, split="train"))
    for i in range(n_inline_routing):
        tasks.append(make_inline_routing_task(seed=base_seed + 4000 + i, split="train"))
    return tasks


def build_rlm_elicitation_dev_pool(
    *,
    n_linear: int = 4,
    n_pairs: int = 4,
    n_research: int = 4,
    n_depth1_worker: int = 4,
    n_inline_routing: int = 4,
    base_seed: int = 90_000,
) -> list[TaskSpec]:
    """Build the strictly disjoint held-out Dev pool (unseen `supply_chain_dispatches` domain)."""
    tasks: list[TaskSpec] = []
    for i in range(n_linear):
        tasks.append(make_semantic_mapreduce_linear_task(seed=base_seed + i, split="dev"))
    for i in range(n_pairs):
        tasks.append(make_semantic_mapreduce_pairs_task(seed=base_seed + 1000 + i, split="dev"))
    for i in range(n_research):
        tasks.append(make_multihop_research_task(seed=base_seed + 2000 + i, split="dev"))
    for i in range(n_depth1_worker):
        tasks.append(make_depth1_worker_task(seed=base_seed + 3000 + i, split="dev"))
    for i in range(n_inline_routing):
        tasks.append(make_inline_routing_task(seed=base_seed + 4000 + i, split="dev"))
    return tasks

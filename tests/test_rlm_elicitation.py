"""Unit tests for Workstream 2 & 3: synthetic RLM elicitation tasks, zero leakage, and reward shaping."""

from __future__ import annotations

import json

import pytest

from inkling_prime_rl.rewards import shape_episode_reward
from inkling_prime_rl.rollout import EpisodeMetrics
from inkling_prime_rl.sandbox_pool import LocalSandboxPool
from inkling_prime_rl.tasks.rlm_elicitation import (
    DEV_ONLY_DOMAIN,
    TRAIN_DOMAINS,
    build_rlm_elicitation_dev_pool,
    build_rlm_elicitation_train_pool,
    make_depth1_worker_task,
    make_inline_routing_task,
    make_multihop_research_task,
    make_semantic_mapreduce_linear_task,
    make_semantic_mapreduce_pairs_task,
)


def test_zero_domain_and_label_leakage_between_train_and_dev() -> None:
    train_pool = build_rlm_elicitation_train_pool(
        n_linear=8, n_pairs=6, n_research=6, n_depth1_worker=8, n_inline_routing=4
    )
    dev_pool = build_rlm_elicitation_dev_pool(
        n_linear=4, n_pairs=4, n_research=4, n_depth1_worker=4, n_inline_routing=4
    )

    train_domain_names = {t.metadata["domain"] for t in train_pool if "domain" in t.metadata}
    dev_domain_names = {t.metadata["domain"] for t in dev_pool if "domain" in t.metadata}
    assert train_domain_names <= {d.name for d in TRAIN_DOMAINS}
    assert dev_domain_names == {DEV_ONLY_DOMAIN.name}
    assert train_domain_names.isdisjoint(dev_domain_names)

    train_labels = {lbl for d in TRAIN_DOMAINS for lbl in d.labels}
    dev_labels = set(DEV_ONLY_DOMAIN.labels)
    assert train_labels.isdisjoint(dev_labels)

    # Research entities must be disjoint across train vs dev
    train_codenames = {t.metadata["codename"] for t in train_pool if t.pool_name == "rlm_multihop_research"}
    dev_codenames = {t.metadata["codename"] for t in dev_pool if t.pool_name == "rlm_multihop_research"}
    assert train_codenames.isdisjoint(dev_codenames)

    train_cities = {t.metadata["city"] for t in train_pool if t.pool_name == "rlm_multihop_research"}
    dev_cities = {t.metadata["city"] for t in dev_pool if t.pool_name == "rlm_multihop_research"}
    assert train_cities.isdisjoint(dev_cities)


def test_semantic_corpora_defeat_naive_label_keyword_regex() -> None:
    """Confirm label names are NOT trivially leaked verbatim into row text."""
    for d in (*TRAIN_DOMAINS, DEV_ONLY_DOMAIN):
        exact_hits = 0
        total = 0
        for lbl, tpls in d.templates.items():
            for tpl in tpls:
                total += 1
                if lbl.lower() in tpl.lower():
                    exact_hits += 1
        assert exact_hits / max(total, 1) < 0.15, f"Domain {d.name} leaked label strings into templates!"


@pytest.mark.asyncio
async def test_all_five_elicitation_task_verifiers() -> None:
    pool = LocalSandboxPool(pool_size=2)
    await pool.start()
    try:
        # 1. Linear map-reduce (dev unseen domain)
        t_lin = make_semantic_mapreduce_linear_task(seed=91001, split="dev")
        async with pool.acquire(workspace_files=t_lin.workspace_files) as s:
            v_ok = await t_lin.verifier(s, f"ANSWER: {t_lin.metadata['gold']}", [])
            assert v_ok.passed and v_ok.reward == 1.0
            v_bad = await t_lin.verifier(s, "ANSWER: completely_wrong_value", [])
            assert not v_bad.passed and v_bad.reward == 0.0

        # 2. Pairwise map-reduce F1 via answer.txt
        t_pairs = make_semantic_mapreduce_pairs_task(seed=91002, split="dev")
        gold_pairs = t_pairs.metadata["gold_pairs"]
        assert len(gold_pairs) > 0
        async with pool.acquire(workspace_files=t_pairs.workspace_files) as s:
            await s.write_workspace_files(
                {"answer.txt": "\n".join(f"({a}, {b})" for a, b in gold_pairs) + "\n"}
            )
            v_ok = await t_pairs.verifier(s, "WROTE answer.txt", [])
            assert v_ok.passed and v_ok.reward == pytest.approx(1.0)
            # Half the pairs -> recall=0.5, prec=1.0 -> F1 = 2/3
            half = gold_pairs[: max(1, len(gold_pairs) // 2)]
            await s.write_workspace_files(
                {"answer.txt": "\n".join(f"({a}, {b})" for a, b in half) + "\n"}
            )
            v_half = await t_pairs.verifier(s, "WROTE answer.txt", [])
            assert 0.0 < v_half.reward < 1.0

        # 3. Multi-hop document research
        t_res = make_multihop_research_task(seed=91003, split="dev")
        assert "documents_index.json" in t_res.workspace_files
        async with pool.acquire(workspace_files=t_res.workspace_files) as s:
            v_ok = await t_res.verifier(s, f"ANSWER: {t_res.metadata['gold']}", [])
            assert v_ok.passed and v_ok.reward == 1.0
            v_bad = await t_res.verifier(s, "ANSWER: nonexistent widget", [])
            assert not v_bad.passed and v_bad.reward == 0.0

        # 4. Standalone depth1_worker task
        t_d1 = make_depth1_worker_task(seed=91004, split="dev")
        assert t_d1.agent_role == "depth1_worker"
        assert t_d1.max_turns_override == 6
        async with pool.acquire(workspace_files=t_d1.workspace_files) as s:
            await s.write_workspace_files(
                {t_d1.metadata["out_path"]: json.dumps(t_d1.metadata["gold_map"])}
            )
            v_ok = await t_d1.verifier(s, "Done", [])
            assert v_ok.passed and v_ok.reward == pytest.approx(1.0)

        # 5. Inline routing negative control
        t_inline = make_inline_routing_task(seed=91005, split="dev")
        assert t_inline.metadata["disallow_subagents"] is True
        async with pool.acquire(workspace_files=t_inline.workspace_files) as s:
            v_ok = await t_inline.verifier(s, f"ANSWER: {t_inline.metadata['gold']}", [])
            assert v_ok.passed and v_ok.reward == 1.0
    finally:
        await pool.close()


def test_rlm_orchestration_reward_shaping_ordering() -> None:
    clean_event_driven = EpisodeMetrics(
        turns=5,
        tool_calls=4,
        sub_calls=6,
        rlm_spawn_many_calls=1,
        rlm_end_turn_calls=2,
        sleep_poll_calls=0,
        tmp_path_leaks=0,
        rlm_attr_errors=0,
        total_root_assistant_tokens=2000,
    )
    messy_sleep_polling = EpisodeMetrics(
        turns=25,
        tool_calls=24,
        sub_calls=6,
        rlm_spawn_calls=6,
        rlm_spawn_many_calls=0,
        rlm_end_turn_calls=0,
        sleep_poll_calls=4,
        tmp_path_leaks=1,
        rlm_attr_errors=1,
        total_root_assistant_tokens=12000,
    )
    r_clean = shape_episode_reward(base_reward=1.0, passed=True, metrics=clean_event_driven)
    r_messy = shape_episode_reward(base_reward=1.0, passed=True, metrics=messy_sleep_polling)
    r_partial = shape_episode_reward(base_reward=0.80, passed=False, metrics=clean_event_driven)
    r_fail = shape_episode_reward(base_reward=0.0, passed=False, metrics=clean_event_driven)

    assert r_fail == 0.0
    assert 0.0 < r_partial < r_messy < r_clean
    assert r_messy >= 0.78  # exact solve floor preserved

    # Over-spawning on inline negative control is penalized relative to clean inline solve
    inline_clean = EpisodeMetrics(turns=2, tool_calls=1, sub_calls=0, total_root_assistant_tokens=400)
    inline_overspawn = EpisodeMetrics(
        turns=4, tool_calls=3, sub_calls=4, rlm_spawn_many_calls=1, rlm_end_turn_calls=1, total_root_assistant_tokens=900
    )
    r_in_clean = shape_episode_reward(
        base_reward=1.0, passed=True, metrics=inline_clean, disallow_subagents=True
    )
    r_in_over = shape_episode_reward(
        base_reward=1.0, passed=True, metrics=inline_overspawn, disallow_subagents=True
    )
    assert r_in_clean > r_in_over


def test_stage3b_stratified_quotas_bucket_mapping() -> None:
    from inkling_prime_rl.train import AsyncLagRolloutPipeline

    # Legacy Stage 1 coarse quotas continue grouping all non-scope rlm_* under "rlm"
    legacy_quotas = {"termgrade": 3, "scale800": 2, "rlm": 2, "scope": 1}
    assert AsyncLagRolloutPipeline._bucket_key("rlm_mapreduce_linear", legacy_quotas) == "rlm"
    assert AsyncLagRolloutPipeline._bucket_key("rlm_depth1_worker", legacy_quotas) == "rlm"
    assert AsyncLagRolloutPipeline._bucket_key("rlm_scope", legacy_quotas) == "scope"

    # Stage 3b exact per-family quotas match pool_name directly
    stage3b_quotas = {
        "rlm_mapreduce_linear": 1,
        "rlm_mapreduce_pairs": 1,
        "rlm_multihop_research": 1,
        "rlm_depth1_worker": 2,
        "rlm_routing_inline": 1,
        "termgrade": 1,
        "scale800": 1,
    }
    for key in stage3b_quotas:
        assert AsyncLagRolloutPipeline._bucket_key(key, stage3b_quotas) == key

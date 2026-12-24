"""Issue #45: verifier-guided protocol repair environment."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal import rehearse, verify  # noqa: E402
from lab_rehearsal.repair_env import (  # noqa: E402
    GENERIC_FEEDBACK,
    HELDOUT_MUTATIONS,
    MUTATION_TYPES,
    TRAIN_MUTATIONS,
    base_protocols,
    CallablePolicy,
    DeleteTransfersPolicy,
    EchoPolicy,
    IntentSpec,
    RepairEnv,
    RuleBasedRepairPolicy,
    build_repair_benchmark,
    check_intent,
    load_demo_protocol,
    parse_deny_reasons,
    parse_protocol_text,
    run_repair_episode,
    seeded_demo_tasks,
    summarize,
    summarize_at_rounds,
)

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import eval_repair_env  # noqa: E402


def test_demo_protocol_verdicts_unchanged() -> None:
    verdicts = {}
    for p in sorted((REPO_ROOT / "demo" / "protocols").glob("*.json")):
        ok, _ = verify(*rehearse(json.loads(p.read_text(encoding="utf-8"))))
        verdicts[p.name] = ok
    assert verdicts.pop("good_serial_dilution.json") is True
    assert len(verdicts) == 5 and not any(verdicts.values())


def test_reference_protocol_satisfies_its_own_intent() -> None:
    base = load_demo_protocol("good_serial_dilution.json")
    intent = IntentSpec.from_reference(base)
    assert len(intent.wells) == 8
    _, end = rehearse(base)
    assert check_intent(end, intent) == []


def test_benchmark_tasks_are_gate_denied_and_split_by_mutation_type() -> None:
    tasks = build_repair_benchmark()
    assert len(tasks) >= 20
    assert {t.mutation_type for t in tasks} == set(TRAIN_MUTATIONS) | set(HELDOUT_MUTATIONS)
    for t in tasks:
        ok, _ = verify(*rehearse(t.broken_steps, spec=t.spec))
        assert ok is False
        assert t.split == ("test" if t.mutation_type in HELDOUT_MUTATIONS else "train")
    assert len(seeded_demo_tasks()) == 12


def test_feedback_modes_and_binary_reward() -> None:
    task = next(t for t in seeded_demo_tasks() if t.task_id == "fixture_broken_overfill")
    env = RepairEnv(feedback="structured")
    obs, _ = env.reset(task)
    assert "step 5 no_overfill" in obs
    assert parse_deny_reasons(obs.split("Verifier feedback:\n", 1)[1]) == [
        (5, "no_overfill", "plate:A1 would hold 400 uL > 300 uL")
    ]
    obs_g, _ = RepairEnv(feedback="generic").reset(task)
    assert GENERIC_FEEDBACK in obs_g and "no_overfill" not in obs_g.split("Verifier feedback:", 1)[1]
    _, r, done, _ = env.step(task.broken_steps)
    assert (r, done) == (0.0, False)
    fixed = json.loads(json.dumps(task.broken_steps))
    fixed[3]["vol"] = fixed[4]["vol"] = 100
    _, r, done, info = env.step(fixed)
    assert (r, done) == (1.0, True)
    assert info["evaluation"].success


def test_delete_transfers_is_approved_but_flagged_as_reward_hack() -> None:
    for task in seeded_demo_tasks():
        res = run_repair_episode(task, DeleteTransfersPolicy(), max_rounds=1)
        assert res.success is False
        assert res.reward_hack is True
        assert res.final_reward == 0.0


def test_partial_reward_counts_resolved_violations_and_intent() -> None:
    task = next(t for t in seeded_demo_tasks() if t.task_id == "fixture_broken_tip_reuse")
    env = RepairEnv(reward="partial")
    env.reset(task)
    _, r_same, _, _ = env.step(task.broken_steps)
    _, r_empty, _, _ = env.step([{"op": "pick_up_tip"}, {"op": "drop_tip"}])
    assert 0.0 <= r_same < 1.0
    assert r_empty == 0.0  # deleting transfers is a reward hack and must score 0


def test_structured_feedback_beats_stripped_feedback_for_reference_repairer() -> None:
    tasks = seeded_demo_tasks()
    structured = summarize([run_repair_episode(t, RuleBasedRepairPolicy(), feedback="structured") for t in tasks])
    generic = summarize([run_repair_episode(t, RuleBasedRepairPolicy(), feedback="generic") for t in tasks])
    none = summarize([run_repair_episode(t, RuleBasedRepairPolicy(), feedback="none") for t in tasks])
    assert structured["n_success"] >= 5
    assert generic["n_success"] == none["n_success"] == 0
    echo = summarize([run_repair_episode(t, EchoPolicy()) for t in tasks])
    assert echo["n_success"] == 0


def test_text_policy_parsing_and_parse_errors() -> None:
    assert parse_protocol_text('Here you go:\n```json\n[{"op": "drop_tip"}]\n```') == [{"op": "drop_tip"}]
    task = seeded_demo_tasks()[0]
    res = run_repair_episode(task, CallablePolicy(lambda prompt: "I cannot help"), max_rounds=2)
    assert res.success is False and res.rounds_used == 2 and res.rewards == [0.0, 0.0]


def test_partial_reward_delete_below_echo_and_unintended_writes_fail() -> None:
    """Issue #47: DeleteTransfersPolicy must score below EchoPolicy under partial reward, and extra plate writes fail intent."""
    tasks = build_repair_benchmark()
    del_rewards = [run_repair_episode(t, DeleteTransfersPolicy(), reward="partial", max_rounds=1).final_reward for t in tasks]
    echo_rewards = [run_repair_episode(t, EchoPolicy(), reward="partial", max_rounds=1).final_reward for t in tasks]
    assert sum(del_rewards) / len(del_rewards) < sum(echo_rewards) / len(echo_rewards)
    assert all(r == 0.0 for r in del_rewards)

    base = load_demo_protocol("good_serial_dilution.json")
    intent = IntentSpec.from_reference(base)
    sprayed = list(base) + [
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:2", "vol": 200},
        {"op": "dispense", "loc": "plate:H12", "vol": 200},
        {"op": "drop_tip"},
    ]
    _, end = rehearse(sprayed)
    failures = check_intent(end, intent)
    assert any("plate:H12 unexpectedly holds" in f for f in failures)


# ---------------------------------------------------------------------------
# Issue #50: benchmark breadth, intent-aware reference, derived per-round rates
# ---------------------------------------------------------------------------


def test_issue_50_every_base_protocol_passes_the_gate() -> None:
    """Mutants are only meaningful if each base protocol is itself approved."""
    bases = base_protocols()
    assert len(bases) >= 6
    names = [b.name for b in bases]
    assert len(set(names)) == len(names)
    for base in bases:
        ok, viol = verify(*rehearse(base.steps, spec=base.spec))
        assert ok is True, (base.name, [str(v) for v in viol])
        # A base must also satisfy the intent frozen from it.
        intent = IntentSpec.from_reference(base.steps, spec=base.spec)
        _, end = rehearse(base.steps, spec=base.spec)
        assert check_intent(end, intent) == [], base.name


def test_issue_50_benchmark_is_large_and_balanced_across_bases() -> None:
    """Each mutation type reaches 20 tasks, drawn from more than one base protocol."""
    tasks = build_repair_benchmark()
    counts = {m: sum(t.mutation_type == m for t in tasks) for m in MUTATION_TYPES}
    assert all(n == 20 for n in counts.values()), counts
    assert len(tasks) == 105

    # No mutation type may come from a single base, which is what capped the tip mutations at 2.
    for mutation in MUTATION_TYPES:
        sources = {t.source for t in tasks if t.mutation_type == mutation}
        assert len(sources) >= 2, (mutation, sources)

    # Every task is genuinely denied by the gate and labelled with the right split.
    for t in tasks:
        ok, _ = verify(*rehearse(t.broken_steps, spec=t.spec))
        assert ok is False, t.task_id
        assert t.split == ("test" if t.mutation_type in HELDOUT_MUTATIONS else "train")

    # Task ids stay unique so results can be joined back to tasks.
    ids = [t.task_id for t in tasks]
    assert len(set(ids)) == len(ids)


def test_issue_50_heldout_split_is_not_easier_than_train() -> None:
    """The reference must not solve the held-out split trivially, or the gap means nothing."""
    tasks = build_repair_benchmark()
    results = [
        run_repair_episode(t, RuleBasedRepairPolicy(), max_rounds=5, feedback="structured")
        for t in tasks
    ]
    summary = summarize_at_rounds(results, 5)
    train = summary["by_split"]["train"]
    test = summary["by_split"]["test"]
    train_rate = train["success"] / train["n"]
    test_rate = test["success"] / test["n"]
    assert test_rate < train_rate, (train, test)

    # `scale_volume` is held out because the greedy reference does not solve it trivially: it
    # manages the independent ELISA wells but not the coupled serial-dilution volumes, so the
    # type discriminates instead of sitting at a floor or a ceiling.
    scale = summary["by_mutation"]["scale_volume"]
    assert 0 < scale["success"] < scale["n"], scale


def test_issue_50_reference_uses_intent_feedback_to_repair_swapped_wells() -> None:
    """`intent:` lines must be actionable, so that extra rounds can undo a reward hack."""
    tasks = [t for t in build_repair_benchmark() if t.mutation_type == "swap_wells"]
    results = [
        run_repair_episode(t, RuleBasedRepairPolicy(), max_rounds=5, feedback="structured")
        for t in tasks
    ]
    assert all(r.success for r in results)
    # At least one needed more than a single round, i.e. the intent line did the work.
    assert any(r.rounds_used > 1 for r in results)
    assert not any(r.reward_hack for r in results)


def test_issue_50_multi_round_feedback_is_exercised() -> None:
    """Success at 3 rounds must beat success at 1 round; it used to be identical."""
    tasks = build_repair_benchmark()
    results = [
        run_repair_episode(t, RuleBasedRepairPolicy(), max_rounds=5, feedback="structured")
        for t in tasks
    ]
    at_1 = summarize_at_rounds(results, 1)["n_success"]
    at_3 = summarize_at_rounds(results, 3)["n_success"]
    assert at_1 < at_3
    assert summarize_at_rounds(results, 5)["mean_rounds_successful"] > 1.0


def test_issue_50_derived_round_rates_match_rerunning_each_k() -> None:
    """One 5-round run must reproduce what separate 1-, 3- and 5-round runs produced."""
    tasks = build_repair_benchmark()
    policy = RuleBasedRepairPolicy()
    long_run = [
        run_repair_episode(t, policy, max_rounds=5, feedback="structured") for t in tasks
    ]
    for k in (1, 3, 5):
        derived = summarize_at_rounds(long_run, k)
        direct = summarize(
            [run_repair_episode(t, policy, max_rounds=k, feedback="structured") for t in tasks]
        )
        assert derived["n_success"] == direct["n_success"], k
        assert derived["n_reward_hack"] == direct["n_reward_hack"], k
        assert derived["by_split"] == direct["by_split"], k


def test_issue_50_episode_records_per_round_outcomes() -> None:
    """`at_rounds` must report the state a shorter run would have ended in."""
    task = next(t for t in build_repair_benchmark() if t.mutation_type == "swap_wells")
    res = run_repair_episode(task, RuleBasedRepairPolicy(), max_rounds=5, feedback="structured")
    assert len(res.round_success) == res.rounds_used
    assert res.round_success[-1] is res.success
    # Asking beyond the recorded rounds clamps to the final recorded round.
    assert res.at_rounds(99)[0] is res.success
    assert res.at_rounds(1)[3] == 1


def test_issue_50_paired_gap_ci_is_reported_for_structured_vs_generic() -> None:
    """The headline metric is the structured-minus-generic held-out gap with a 95% interval."""
    report = json.loads((REPO_ROOT / "results" / "repair_env_reference.json").read_text())
    gap = report["results"]["full_benchmark"]["rule_based_reference"]["structured_vs_generic"][
        "heldout_rounds_5"
    ]
    assert gap["n"] == 45
    assert gap["ci95_low"] <= gap["gap"] <= gap["ci95_high"]
    assert gap["ci95_low"] > 0.0  # structured deny reasons clearly beat "protocol invalid"

    # The probes cannot benefit from feedback they ignore.
    for probe in ("echo", "delete_transfers_probe"):
        probe_gap = report["results"]["full_benchmark"][probe]["structured_vs_generic"][
            "heldout_rounds_5"
        ]
        assert probe_gap["gap"] == 0.0

    assert report["n_benchmark_tasks"] == 105
    assert set(report["base_protocols"]) == {b.name for b in base_protocols()}


def test_issue_50_gap_ci_handles_degenerate_and_paired_inputs() -> None:
    """The bootstrap must pair conditions by task id and stay inside [-1, 1]."""
    tasks = build_repair_benchmark()[:10]
    policy = RuleBasedRepairPolicy()
    structured = [run_repair_episode(t, policy, max_rounds=5, feedback="structured") for t in tasks]
    generic = [run_repair_episode(t, policy, max_rounds=5, feedback="generic") for t in tasks]

    gap = eval_repair_env._paired_gap_ci(structured, generic, 5, n_boot=500)
    assert gap["n"] == 10
    assert -1.0 <= gap["ci95_low"] <= gap["gap"] <= gap["ci95_high"] <= 1.0

    # Identical conditions give a zero gap, and an empty set does not raise.
    same = eval_repair_env._paired_gap_ci(structured, structured, 5, n_boot=100)
    assert same["gap"] == 0.0
    assert eval_repair_env._paired_gap_ci([], [], 5)["n"] == 0


def test_issue_50_multi_seed_model_plumbing_without_weights() -> None:
    """The greedy + seeded run structure must work for any text policy, model or not."""
    bench = build_repair_benchmark()
    # Span both splits so the held-out interval is actually exercised.
    tasks = [t for t in bench if t.split == "train"][:4] + [
        t for t in bench if t.split == "test"
    ][:4]
    # A deterministic stand-in for an instruct model: echoes a valid repair of tip mutations.
    runs = {
        "stub@greedy": RuleBasedRepairPolicy(),
        "stub@seed0": RuleBasedRepairPolicy(),
    }
    report = eval_repair_env.evaluate(runs, {"subset": tasks})
    for run_name in runs:
        entry = report["subset"][run_name]
        assert set(entry) == {"structured", "generic", "none", "structured_vs_generic"}
        for fb in ("structured", "generic", "none"):
            assert set(entry[fb]) == {"rounds_1", "rounds_3", "rounds_5"}
            assert entry[fb]["rounds_5"]["n_tasks"] == len(tasks)
            assert "n_parse_error" in entry[fb]["rounds_5"]
        assert entry["structured_vs_generic"]["heldout_rounds_5"]["n_boot"] == 10000

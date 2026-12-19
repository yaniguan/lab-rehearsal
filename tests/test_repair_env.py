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
    TRAIN_MUTATIONS,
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
)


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

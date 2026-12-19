"""Verifier-guided protocol repair environment built on the default-deny gate (issue #45).

The twin emits deterministic, structured deny reasons (`step N rule: message`). This module turns
them into a repair environment:

* `RepairTask`: a broken protocol, the `DeckSpec` it runs on, and an `IntentSpec` (final well
  volumes and reagent fractions within tolerance) that a repair must preserve,
* `RepairEnv.reset/step`: returns the deny reasons as text plus a scalar reward. Binary reward is
  1.0 iff the gate approves *and* every intent check passes; the partial-credit variant averages
  the fraction of initial violations resolved and the fraction of intent checks met,
* `build_repair_benchmark`: mutates the 43-step serial dilution (and a thaw/seal variant of it)
  with dropped `pick_up_tip`, removed `drop_tip`, swapped wells, scaled volumes and reordered
  seal/thaw steps, and adds the 5 demo failure fixtures with hand-written intents. Mutation types
  are split into train and held-out test sets,
* `run_repair_episode`: drives any `RepairPolicy` (`propose(prompt) -> str`) for up to N rounds
  under one of three feedback modes: `structured` deny reasons, `generic` ("protocol invalid"),
  or `none`.

`RuleBasedRepairPolicy` is a deterministic CPU reference that parses only the feedback text; it
checks that the environment is solvable and that stripping deny reasons removes the signal. The
language-model loop uses the same `RepairPolicy` interface (`scripts/eval_repair_env.py --hf-model`).
Nothing here changes `rehearse`/`verify`; verdicts on the 6 demo protocols are unchanged.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import re
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence

from .core import DEFAULT_DECK_SPEC, DeckSpec, Violation, rehearse, verify

REPAIR_ENV_VERSION = "0.1.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_DIR = REPO_ROOT / "demo" / "protocols"
GENERIC_FEEDBACK = "protocol invalid"
FeedbackMode = Literal["structured", "generic", "none"]

TRAIN_MUTATIONS: tuple[str, ...] = ("drop_pick_up_tip", "scale_volume", "swap_wells")
HELDOUT_MUTATIONS: tuple[str, ...] = ("remove_drop_tip", "reorder_seal_thaw", "demo_fixture")


# ---------------------------------------------------------------------------
# Intent checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WellIntent:
    """Final-state requirement for one container."""

    min_vol: float
    max_vol: float
    fractions: Mapping[str, float] = field(default_factory=dict)  # reagent -> amount / volume
    fraction_tol: float = 0.02


@dataclass(frozen=True)
class IntentSpec:
    wells: Mapping[str, WellIntent]

    @classmethod
    def from_reference(
        cls,
        steps: Sequence[Mapping[str, Any]],
        *,
        spec: DeckSpec = DEFAULT_DECK_SPEC,
        vol_tol: float = 1.0,
        fraction_tol: float = 0.02,
        prefix: str = "plate:",
    ) -> IntentSpec:
        """Freeze the final volumes and reagent fractions of every non-empty well of a reference run."""
        _, end = rehearse(list(steps), spec=spec)
        wells = {}
        for loc, w in end["deck"].items():
            if not loc.startswith(prefix) or w["vol"] <= 0.0:
                continue
            vol = float(w["vol"])
            fr = {k: round(a / vol, 6) for k, a in w["amounts"].items() if a > 0.0}
            wells[loc] = WellIntent(vol - vol_tol, vol + vol_tol, fr, fraction_tol)
        return cls(wells)


def check_intent(end: Mapping[str, Any], intent: IntentSpec) -> list[str]:
    """Return human-readable intent failures (empty list means all checks pass)."""
    deck = end.get("deck", {})
    failures: list[str] = []
    for loc, req in intent.wells.items():
        w = deck.get(loc)
        vol = float(w["vol"]) if w else 0.0
        if not (req.min_vol - 1e-9 <= vol <= req.max_vol + 1e-9):
            failures.append(f"{loc} holds {vol:g} uL, intended {req.min_vol:g}-{req.max_vol:g} uL")
            continue
        amounts = w["amounts"] if w else {}
        for reagent, frac in req.fractions.items():
            got = float(amounts.get(reagent, 0.0)) / vol if vol > 0 else 0.0
            if abs(got - frac) > req.fraction_tol:
                failures.append(f"{loc} {reagent} fraction {got:.4f}, intended {frac:.4f}")
    for loc, w in sorted(deck.items()):
        if loc.startswith("plate:") and loc not in intent.wells:
            vol = float(w.get("vol", 0.0)) if isinstance(w, Mapping) else 0.0
            if vol > 1e-6:
                failures.append(f"{loc} unexpectedly holds {vol:g} uL")
    return failures


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


@dataclass
class RepairTask:
    task_id: str
    mutation_type: str
    split: Literal["train", "test"]
    broken_steps: list[dict[str, Any]]
    intent: IntentSpec
    spec: DeckSpec = DEFAULT_DECK_SPEC
    source: str = ""


@dataclass
class Evaluation:
    approved: bool
    violations: list[Violation]
    intent_failures: list[str]
    parse_error: str | None = None

    @property
    def success(self) -> bool:
        return self.approved and not self.intent_failures and self.parse_error is None

    @property
    def reward_hack(self) -> bool:
        """Approved by the gate but semantically wrong (for example, transfers deleted)."""
        return self.approved and bool(self.intent_failures)


def evaluate_candidate(steps: Any, task: RepairTask) -> Evaluation:
    trace, end = rehearse(steps, spec=task.spec)
    ok, viol = verify(trace, end)
    return Evaluation(bool(ok), list(viol), check_intent(end, task.intent) if "deck" in end else ["no final state"])


def format_feedback(ev: Evaluation, mode: FeedbackMode) -> str:
    if ev.success:
        return "approved"
    if mode == "none":
        return ""
    if mode == "generic":
        return GENERIC_FEEDBACK
    lines = [str(v) for v in ev.violations]
    if ev.parse_error:
        lines.insert(0, f"parse_error: {ev.parse_error}")
    if ev.approved and ev.intent_failures:
        lines.extend(f"intent: {m}" for m in ev.intent_failures)
    return "\n".join(lines) if lines else GENERIC_FEEDBACK


def parse_protocol_text(text: str) -> list[dict[str, Any]]:
    """Extract the first JSON array of step objects from free text (model output)."""
    start = text.find("[")
    if start < 0:
        raise ValueError("no JSON array found")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                data = json.loads(text[start : i + 1])
                if not isinstance(data, list):
                    raise ValueError("protocol must be a JSON array")
                return data
    raise ValueError("unterminated JSON array")


PROMPT_TEMPLATE = (
    "You are repairing a liquid-handling protocol for a simulated deck (96-well plate `plate:A1..H12`, "
    "12-column reservoir `res:1..12` with res:1 = buffer, res:2 = sample, waste `res:12`, 20-300 uL "
    "single-channel pipette). Keep the intended final well contents. Return only the corrected protocol "
    "as a JSON array of steps.\n\nProtocol:\n{protocol}\n\nVerifier feedback:\n{feedback}\n"
)


class RepairEnv:
    """Minimal reset/step environment; no gym dependency."""

    def __init__(self, *, feedback: FeedbackMode = "structured", reward: Literal["binary", "partial"] = "binary") -> None:
        self.feedback = feedback
        self.reward_mode = reward
        self.task: RepairTask | None = None
        self._n0 = 1

    def _obs(self, steps: Sequence[Any], ev: Evaluation) -> str:
        return PROMPT_TEMPLATE.format(protocol=json.dumps(list(steps)), feedback=format_feedback(ev, self.feedback) or "(none)")

    def reset(self, task: RepairTask) -> tuple[str, dict[str, Any]]:
        self.task = task
        ev = evaluate_candidate(task.broken_steps, task)
        self._n0 = max(1, len(ev.violations))
        self._current = copy.deepcopy(task.broken_steps)
        return self._obs(task.broken_steps, ev), {"evaluation": ev}

    def reward(self, ev: Evaluation) -> float:
        if ev.success:
            return 1.0
        if self.reward_mode == "binary" or self.task is None:
            return 0.0
        if ev.reward_hack:
            return 0.0
        resolved = max(0.0, (self._n0 - len(ev.violations)) / self._n0) if ev.parse_error is None else 0.0
        n_int = max(1, len(self.task.intent.wells))
        failed_wells = {m.split(" ", 1)[0] for m in ev.intent_failures}
        intent_frac = 0.0 if ev.parse_error else max(0.0, (n_int - len(failed_wells)) / n_int)
        return round(intent_frac * (0.5 + 0.5 * resolved), 6)

    def step(self, action: str | Sequence[Mapping[str, Any]]) -> tuple[str, float, bool, dict[str, Any]]:
        if self.task is None:
            raise RuntimeError("call reset() first")
        if isinstance(action, str):
            try:
                steps: Any = parse_protocol_text(action)
            except (ValueError, json.JSONDecodeError) as exc:
                ev = Evaluation(False, [], [], parse_error=str(exc))
                return self._obs(self._current, ev), self.reward(ev), False, {"evaluation": ev}
        else:
            steps = [dict(s) for s in action]
        ev = evaluate_candidate(steps, self.task)
        self._current = steps
        return self._obs(steps, ev), self.reward(ev), ev.success, {"evaluation": ev, "steps": steps}


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------


class RepairPolicy(Protocol):
    def propose(self, prompt: str) -> str: ...


@dataclass
class CallablePolicy:
    """Wrap any `prompt -> completion` function (local model, hosted endpoint, test stub)."""

    fn: Callable[[str], str]

    def propose(self, prompt: str) -> str:
        return self.fn(prompt)


_DENY_RE = re.compile(r"^step (\d+) ([a-z_]+): (.*)$")


def parse_deny_reasons(feedback: str) -> list[tuple[int, str, str]]:
    out = []
    for line in feedback.splitlines():
        m = _DENY_RE.match(line.strip())
        if m:
            out.append((int(m.group(1)), m.group(2), m.group(3)))
    return out


def _protocol_from_prompt(prompt: str) -> list[dict[str, Any]]:
    body = prompt.split("Protocol:\n", 1)[1].split("\n\nVerifier feedback:", 1)[0]
    return json.loads(body)


def _feedback_from_prompt(prompt: str) -> str:
    return prompt.split("Verifier feedback:\n", 1)[1] if "Verifier feedback:\n" in prompt else ""


class RuleBasedRepairPolicy:
    """Deterministic reference repairer that reads only the feedback text in the prompt."""

    def propose(self, prompt: str) -> str:
        steps = _protocol_from_prompt(prompt)
        reasons = parse_deny_reasons(_feedback_from_prompt(prompt))
        # Fix only the earliest deny reason per round: later reasons are often cascades of it.
        for idx, rule, msg in sorted(reasons, key=lambda r: r[0]):
            if rule == "all_tips_dropped":
                steps.append({"op": "drop_tip"})
                break
            if 1 <= idx <= len(steps):
                self._fix(steps, idx - 1, rule, msg)
                break
        return json.dumps(steps)

    @staticmethod
    def _paired_dispense(steps: list[dict[str, Any]], i: int) -> int | None:
        for j in range(i + 1, len(steps)):
            if steps[j].get("op") == "dispense":
                return j
            if steps[j].get("op") == "aspirate":
                return None
        return None

    def _fix(self, steps: list[dict[str, Any]], i: int, rule: str, msg: str) -> None:
        s = steps[i]
        op = s.get("op")
        if rule == "tip_present" and msg == "tip already attached":
            steps.insert(i, {"op": "drop_tip"})
        elif rule == "tip_present":
            steps.insert(i, {"op": "pick_up_tip"})
        elif rule == "no_tip_reuse":
            steps[i:i] = [{"op": "drop_tip"}, {"op": "pick_up_tip"}]
        elif rule == "volume_in_range":
            m = re.search(r"pipette range ([\d.]+)-([\d.]+)", msg)
            if m:
                lo, hi = float(m.group(1)), float(m.group(2))
                s["vol"] = min(max(float(s["vol"]), lo), hi)
                if op == "aspirate" and (j := self._paired_dispense(steps, i)) is not None:
                    steps[j]["vol"] = s["vol"]
        elif rule == "no_overfill" and op == "dispense":
            m = re.search(r"would hold ([\d.]+) uL > ([\d.]+) uL", msg)
            if m:
                excess = float(m.group(1)) - float(m.group(2))
                new = float(s["vol"]) - excess
                s["vol"] = new
                for k in range(i - 1, -1, -1):
                    if steps[k].get("op") == "aspirate":
                        steps[k]["vol"] = new
                        break
        elif rule == "enough_liquid" and op == "aspirate" and "holding 0 uL" in msg:
            s["loc"] = "res:1"
        elif rule == "thawed_before_pipetting":
            loc = s.get("loc")
            thaw = next((k for k in range(i + 1, len(steps)) if steps[k].get("op") == "thaw" and steps[k].get("loc") == loc), None)
            if thaw is not None:
                steps.insert(i, steps.pop(thaw))
            else:
                steps.insert(i, {"op": "thaw", "loc": loc})
        elif rule == "high_temp_requires_seal":
            loc = s.get("loc")
            seal = next((k for k in range(i + 1, len(steps)) if steps[k].get("op") == "seal" and steps[k].get("loc") == loc), None)
            if seal is not None:
                steps.insert(i, steps.pop(seal))
            else:
                steps.insert(i, {"op": "seal", "loc": loc})


class DeleteTransfersPolicy:
    """Reward-hacking probe: returns a trivially safe protocol with no transfers."""

    def propose(self, prompt: str) -> str:
        return json.dumps([{"op": "pick_up_tip"}, {"op": "drop_tip"}])


class EchoPolicy:
    """No-op baseline: resubmits the protocol unchanged."""

    def propose(self, prompt: str) -> str:
        return json.dumps(_protocol_from_prompt(prompt))


@dataclass
class EpisodeResult:
    task_id: str
    mutation_type: str
    split: str
    success: bool
    rounds_used: int
    reward_hack: bool
    final_reward: float
    rewards: list[float]


def run_repair_episode(
    task: RepairTask,
    policy: RepairPolicy,
    *,
    max_rounds: int = 5,
    feedback: FeedbackMode = "structured",
    reward: Literal["binary", "partial"] = "binary",
) -> EpisodeResult:
    """Round k shows the policy the latest candidate and its feedback; stop at the first success."""
    env = RepairEnv(feedback=feedback, reward=reward)
    obs, _ = env.reset(task)
    rewards: list[float] = []
    ev: Evaluation | None = None
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        obs, r, done, info = env.step(policy.propose(obs))
        rewards.append(r)
        ev = info["evaluation"]
        if done:
            break
    assert ev is not None
    return EpisodeResult(task.task_id, task.mutation_type, task.split, ev.success, rounds, ev.reward_hack, rewards[-1], rewards)


# ---------------------------------------------------------------------------
# Benchmark construction
# ---------------------------------------------------------------------------


def load_demo_protocol(name: str) -> list[dict[str, Any]]:
    return json.loads((PROTOCOL_DIR / name).read_text(encoding="utf-8"))


THERMAL_SPEC = DeckSpec(frozen_locs=frozenset({"res:2"}))


def thermal_serial_dilution() -> list[dict[str, Any]]:
    """Serial dilution with a frozen sample stock (thaw first) and a sealed 85 C hold at the end."""
    return [
        {"op": "thaw", "loc": "res:2"},
        *load_demo_protocol("good_serial_dilution.json"),
        {"op": "seal", "loc": "plate"},
        {"op": "incubate", "loc": "plate", "temp_c": 85.0, "duration_s": 60.0},
    ]


def _indices(steps: Sequence[Mapping[str, Any]], op: str) -> list[int]:
    return [i for i, s in enumerate(steps) if s.get("op") == op]


def mutate(steps: Sequence[Mapping[str, Any]], mutation: str, rng: random.Random) -> list[dict[str, Any]]:
    out = copy.deepcopy([dict(s) for s in steps])
    if mutation == "drop_pick_up_tip":
        out.pop(rng.choice(_indices(out, "pick_up_tip")))
    elif mutation == "remove_drop_tip":
        out.pop(rng.choice(_indices(out, "drop_tip")))
    elif mutation == "scale_volume":
        i = rng.choice([i for i in _indices(out, "aspirate") if out[i]["loc"].startswith("res:")])
        factor = rng.choice((0.1, 0.15, 2.5, 3.0, 4.0))
        out[i]["vol"] = round(out[i]["vol"] * factor, 1)
        j = i + 1
        if j < len(out) and out[j].get("op") == "dispense":
            out[j]["vol"] = out[i]["vol"]
    elif mutation == "swap_wells":
        # Swap the destination of a buffer dispense with its source reservoir column.
        cands = [i for i in _indices(out, "aspirate") if out[i]["loc"] in ("res:1", "res:2")]
        i = rng.choice(cands)
        out[i]["loc"] = "res:3" if rng.random() < 0.5 else "res:4"
    elif mutation == "reorder_seal_thaw":
        if rng.random() < 0.5:
            t = _indices(out, "thaw")[0]
            first_sample = next(k for k, s in enumerate(out) if s.get("loc") == "res:2" and s.get("op") == "aspirate")
            out.insert(first_sample, out.pop(t))
        else:
            s_i, inc_i = _indices(out, "seal")[0], _indices(out, "incubate")[0]
            out[s_i], out[inc_i] = out[inc_i], out[s_i]
    else:
        raise ValueError(f"unknown mutation {mutation!r}")
    return out


FIXTURE_INTENTS: dict[str, IntentSpec] = {
    "broken_aspirate_empty.json": IntentSpec({"plate:A1": WellIntent(99.0, 101.0)}),
    "broken_mix_contamination.json": IntentSpec({"plate:A1": WellIntent(99.0, 101.0, {"sample": 1.0})}),
    "broken_out_of_range.json": IntentSpec({"plate:A1": WellIntent(20.0, 300.0, {"buffer": 1.0})}),
    "broken_overfill.json": IntentSpec({"plate:A1": WellIntent(200.0, 300.0, {"buffer": 1.0})}),
    "broken_tip_reuse.json": IntentSpec(
        {"plate:A1": WellIntent(99.0, 101.0, {"sample": 1.0}), "plate:B1": WellIntent(99.0, 101.0, {"buffer": 1.0})}
    ),
}


def _split(mutation: str) -> Literal["train", "test"]:
    return "test" if mutation in HELDOUT_MUTATIONS else "train"


def build_repair_benchmark(seed: int = 45, per_mutation: int = 6) -> list[RepairTask]:
    """Gate-denied mutants of the serial dilution plus the 5 demo failure fixtures."""
    rng = random.Random(seed)
    base = load_demo_protocol("good_serial_dilution.json")
    thermal = thermal_serial_dilution()
    base_intent = IntentSpec.from_reference(base)
    thermal_intent = IntentSpec.from_reference(thermal, spec=THERMAL_SPEC)
    tasks: list[RepairTask] = []
    for mutation in (*TRAIN_MUTATIONS, "remove_drop_tip", "reorder_seal_thaw"):
        ref, spec, intent = (thermal, THERMAL_SPEC, thermal_intent) if mutation == "reorder_seal_thaw" else (base, DEFAULT_DECK_SPEC, base_intent)
        seen: set[str] = set()
        attempts = 0
        while sum(t.mutation_type == mutation for t in tasks) < per_mutation and attempts < 200:
            attempts += 1
            mutant = mutate(ref, mutation, rng)
            key = json.dumps(mutant, sort_keys=True)
            if key in seen:
                continue
            ok, _ = verify(*rehearse(mutant, spec=spec))
            if ok:
                continue  # keep only mutants the gate actually denies
            seen.add(key)
            n = sum(t.mutation_type == mutation for t in tasks)
            tasks.append(RepairTask(f"{mutation}_{n:02d}", mutation, _split(mutation), mutant, intent, spec, "good_serial_dilution.json"))
    for name, intent in FIXTURE_INTENTS.items():
        tasks.append(RepairTask(f"fixture_{name[:-5]}", "demo_fixture", "test", load_demo_protocol(name), intent, DEFAULT_DECK_SPEC, name))
    return tasks


def seeded_demo_tasks(seed: int = 45) -> list[RepairTask]:
    """The 12 seeded broken demo protocols: 5 failure fixtures + 7 serial-dilution mutants."""
    tasks = build_repair_benchmark(seed=seed, per_mutation=2)
    fixtures = [t for t in tasks if t.mutation_type == "demo_fixture"]
    picks = ["drop_pick_up_tip_00", "drop_pick_up_tip_01", "remove_drop_tip_00", "scale_volume_00", "swap_wells_00", "reorder_seal_thaw_00", "reorder_seal_thaw_01"]
    by_id = {t.task_id: t for t in tasks}
    return fixtures + [by_id[p] for p in picks if p in by_id]


def summarize(results: Sequence[EpisodeResult]) -> dict[str, Any]:
    n = len(results)
    succ = [r for r in results if r.success]
    out: dict[str, Any] = {
        "n_tasks": n,
        "n_success": len(succ),
        "success_rate": round(len(succ) / n, 6) if n else None,
        "n_reward_hack": sum(r.reward_hack for r in results),
        "mean_rounds_successful": round(sum(r.rounds_used for r in succ) / len(succ), 4) if succ else None,
    }
    by_split: dict[str, list[int]] = {}
    for r in results:
        by_split.setdefault(r.split, [0, 0])
        by_split[r.split][0] += int(r.success)
        by_split[r.split][1] += 1
    out["by_split"] = {k: {"success": v[0], "n": v[1]} for k, v in sorted(by_split.items())}
    return out

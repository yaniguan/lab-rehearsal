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

# `scale_volume` is held out on purpose: the rule-based reference cannot solve it, because the
# volumes of a serial dilution are coupled across steps and a greedy one-fix-per-round repairer
# oscillates. Keeping a type the reference solves 0/n on the held-out side stops the test split
# from being easier than train, which is what made an earlier train/test gap meaningless.
TRAIN_MUTATIONS: tuple[str, ...] = ("drop_pick_up_tip", "remove_drop_tip", "swap_wells")
HELDOUT_MUTATIONS: tuple[str, ...] = ("scale_volume", "reorder_seal_thaw", "demo_fixture")
MUTATION_TYPES: tuple[str, ...] = (
    "drop_pick_up_tip",
    "remove_drop_tip",
    "swap_wells",
    "scale_volume",
    "reorder_seal_thaw",
)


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
_INTENT_FRACTION_RE = re.compile(
    r"^intent: (\S+) (\S+) fraction ([\d.]+), intended ([\d.]+)$"
)
_INTENT_VOLUME_RE = re.compile(
    r"^intent: (\S+) holds ([\d.]+) uL, intended ([\d.]+)-([\d.]+) uL$"
)
_INTENT_UNEXPECTED_RE = re.compile(r"^intent: (\S+) unexpectedly holds ([\d.]+) uL$")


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

    # Reservoir holding each stock reagent on the default deck, used to undo a swapped source.
    REAGENT_SOURCES: dict[str, str] = {"buffer": "res:1", "sample": "res:2"}

    def propose(self, prompt: str) -> str:
        steps = _protocol_from_prompt(prompt)
        feedback = _feedback_from_prompt(prompt)
        reasons = parse_deny_reasons(feedback)
        # Fix only the earliest deny reason per round: later reasons are often cascades of it.
        for idx, rule, msg in sorted(reasons, key=lambda r: r[0]):
            if rule == "all_tips_dropped":
                steps.append({"op": "drop_tip"})
                break
            if 1 <= idx <= len(steps):
                self._fix(steps, idx - 1, rule, msg)
                break
        else:
            # The gate approved but the result is semantically wrong: repair one intent failure.
            # Without this, a gate-satisfying but intent-violating edit is a terminal reward hack
            # and extra rounds cannot help.
            self._fix_intent(steps, feedback)
        return json.dumps(steps)

    @staticmethod
    def _feeding_transfer(steps: list[dict[str, Any]], dest: str) -> tuple[int, int] | None:
        """Index of the last `(aspirate, dispense)` pair whose dispense targets `dest`."""
        for j in range(len(steps) - 1, -1, -1):
            if steps[j].get("op") != "dispense" or steps[j].get("loc") != dest:
                continue
            for i in range(j - 1, -1, -1):
                if steps[i].get("op") == "aspirate":
                    return i, j
            return None
        return None

    def _fix_intent(self, steps: list[dict[str, Any]], feedback: str) -> None:
        for line in feedback.splitlines():
            line = line.strip()

            m_frac = _INTENT_FRACTION_RE.match(line)
            if m_frac:
                dest, reagent, got, want = m_frac.groups()
                # A reagent that should be present but is missing means the feeding aspirate was
                # pointed at the wrong reservoir; send it back to the stock holding that reagent.
                if float(got) < float(want) and reagent in self.REAGENT_SOURCES:
                    pair = self._feeding_transfer(steps, dest)
                    if pair is not None:
                        steps[pair[0]]["loc"] = self.REAGENT_SOURCES[reagent]
                        return

            m_vol = _INTENT_VOLUME_RE.match(line)
            if m_vol:
                dest, got_s, lo_s, hi_s = m_vol.groups()
                got, lo, hi = float(got_s), float(lo_s), float(hi_s)
                pair = self._feeding_transfer(steps, dest)
                if pair is not None:
                    i, j = pair
                    target = (lo + hi) / 2.0
                    delta = round(target - got, 1)
                    new_vol = round(float(steps[j].get("vol", 0.0)) + delta, 1)
                    if new_vol > 0.0:
                        steps[i]["vol"] = new_vol
                        steps[j]["vol"] = new_vol
                        return

            m_unexp = _INTENT_UNEXPECTED_RE.match(line)
            if m_unexp:
                dest = m_unexp.group(1)
                # A write to a well the intent does not mention: drop that dispense and the
                # aspirate feeding it so the plate matches the intended layout.
                pair = self._feeding_transfer(steps, dest)
                if pair is not None:
                    for k in sorted(pair, reverse=True):
                        steps.pop(k)
                    return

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
    round_success: list[bool] = field(default_factory=list)
    round_reward_hack: list[bool] = field(default_factory=list)
    round_parse_error: list[bool] = field(default_factory=list)

    def at_rounds(self, k: int) -> tuple[bool, bool, bool, int]:
        """State a `k`-round run of this episode would have ended in.

        Episodes stop at the first success, so a single `max_rounds` run contains every shorter
        run as a prefix: truncating at `k` gives exactly the `k`-round outcome and there is no
        need to re-run the episode once per `k`.
        """
        if not self.round_success:
            return self.success, self.reward_hack, False, self.rounds_used
        idx = min(k, len(self.round_success)) - 1
        return (
            self.round_success[idx],
            self.round_reward_hack[idx],
            self.round_parse_error[idx],
            idx + 1,
        )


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
    round_success: list[bool] = []
    round_hack: list[bool] = []
    round_parse_error: list[bool] = []
    ev: Evaluation | None = None
    rounds = 0
    for rounds in range(1, max_rounds + 1):
        obs, r, done, info = env.step(policy.propose(obs))
        rewards.append(r)
        ev = info["evaluation"]
        round_success.append(ev.success)
        round_hack.append(ev.reward_hack)
        round_parse_error.append(ev.parse_error is not None)
        if done:
            break
    assert ev is not None
    return EpisodeResult(
        task.task_id,
        task.mutation_type,
        task.split,
        ev.success,
        rounds,
        ev.reward_hack,
        rewards[-1],
        rewards,
        round_success,
        round_hack,
        round_parse_error,
    )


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


def elisa_assay(
    wells: Sequence[str], incubate_s: float, stop_s: float = 120.0
) -> list[dict[str, Any]]:
    """Coat/stop ELISA assay over `wells`, matching the co-execution assay shape."""
    steps: list[dict[str, Any]] = []
    for w in wells:
        steps += [
            {"op": "pick_up_tip"},
            {"op": "aspirate", "loc": "res:1", "vol": 100.0},
            {"op": "dispense", "loc": w, "vol": 100.0},
            {"op": "drop_tip"},
        ]
    steps.append({"op": "incubate", "loc": wells[0], "temp_c": 37.0, "duration_s": incubate_s})
    for w in wells:
        steps += [
            {"op": "pick_up_tip"},
            {"op": "aspirate", "loc": "res:2", "vol": 50.0},
            {"op": "dispense", "loc": w, "vol": 50.0},
            {"op": "mix", "loc": w, "vol": 50.0, "reps": 3},
            {"op": "drop_tip"},
        ]
    steps.append({"op": "incubate", "loc": wells[0], "temp_c": 25.0, "duration_s": stop_s})
    steps += [
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": wells[0], "vol": 20.0},
        {"op": "dispense", "loc": "res:12", "vol": 20.0},
        {"op": "drop_tip"},
    ]
    return steps


def thermal_elisa_assay(wells: Sequence[str], incubate_s: float) -> list[dict[str, Any]]:
    """ELISA assay on a frozen sample stock, finished with a sealed 85 C hold."""
    return [
        {"op": "thaw", "loc": "res:2"},
        *elisa_assay(wells, incubate_s),
        {"op": "seal", "loc": wells[0]},
        {"op": "incubate", "loc": wells[0], "temp_c": 85.0, "duration_s": 60.0},
    ]


@dataclass(frozen=True)
class BaseProtocol:
    """A passing reference protocol that mutations are derived from."""

    name: str
    steps: list[dict[str, Any]]
    spec: DeckSpec


def base_protocols() -> list[BaseProtocol]:
    """Passing reference protocols spanning serial dilution, thermal and ELISA assay shapes.

    Mutating several bases rather than only the 43-step serial dilution is what lets each
    mutation type reach a usable task count: the dilution alone carries too few tip steps.
    """
    return [
        BaseProtocol(
            "serial_dilution", load_demo_protocol("good_serial_dilution.json"), DEFAULT_DECK_SPEC
        ),
        BaseProtocol("thermal_dilution", thermal_serial_dilution(), THERMAL_SPEC),
        BaseProtocol("elisa_a2", elisa_assay(["plate:A1", "plate:A2"], 1800.0), DEFAULT_DECK_SPEC),
        BaseProtocol(
            "elisa_b3",
            elisa_assay(["plate:B1", "plate:B2", "plate:B3"], 1500.0),
            DEFAULT_DECK_SPEC,
        ),
        BaseProtocol(
            "elisa_c4",
            elisa_assay(["plate:C1", "plate:C2", "plate:C3", "plate:C4"], 1200.0),
            DEFAULT_DECK_SPEC,
        ),
        BaseProtocol(
            "thermal_elisa", thermal_elisa_assay(["plate:D1", "plate:D2"], 900.0), THERMAL_SPEC
        ),
        BaseProtocol(
            "thermal_elisa_e3",
            thermal_elisa_assay(["plate:E1", "plate:E2", "plate:E3"], 600.0),
            THERMAL_SPEC,
        ),
        BaseProtocol(
            "thermal_elisa_f4",
            thermal_elisa_assay(["plate:F1", "plate:F2", "plate:F3", "plate:F4"], 300.0),
            THERMAL_SPEC,
        ),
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
            # Move the thaw to some point at or after the first sample draw, so the sample is
            # pipetted while still frozen. Any later insertion point is a distinct defect.
            t = _indices(out, "thaw")[0]
            first_sample = next(
                k for k, s in enumerate(out) if s.get("loc") == "res:2" and s.get("op") == "aspirate"
            )
            step = out.pop(t)
            at = rng.randint(first_sample - 1, len(out))
            out.insert(at, step)
        else:
            # Push the seal after one of the thermal holds it is meant to precede.
            s_i = _indices(out, "seal")[0]
            later = [k for k in _indices(out, "incubate") if k > s_i]
            inc_i = rng.choice(later) if later else _indices(out, "incubate")[0]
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


def build_repair_benchmark(
    seed: int = 45,
    per_mutation: int = 20,
    bases: Sequence[BaseProtocol] | None = None,
) -> list[RepairTask]:
    """Gate-denied mutants of every base protocol plus the 5 demo failure fixtures.

    Mutants are drawn from each base in turn, so a mutation type that one base cannot support
    (`reorder_seal_thaw` needs a thaw and a seal) is still filled from the bases that can.
    """
    rng = random.Random(seed)
    all_bases = list(bases) if bases is not None else base_protocols()
    intents = {
        b.name: IntentSpec.from_reference(b.steps, spec=b.spec) for b in all_bases
    }
    tasks: list[RepairTask] = []

    for mutation in MUTATION_TYPES:
        made = 0
        seen: set[str] = set()
        # Round-robin the bases so no single base dominates a mutation type.
        for cycle in range(per_mutation):
            if made >= per_mutation:
                break
            for base in all_bases:
                if made >= per_mutation:
                    break
                for _ in range(40):
                    try:
                        mutant = mutate(base.steps, mutation, rng)
                    except (IndexError, StopIteration, ValueError, KeyError):
                        break  # this base cannot carry this mutation
                    key = f"{base.name}:" + json.dumps(mutant, sort_keys=True)
                    if key in seen:
                        continue
                    ok, _ = verify(*rehearse(mutant, spec=base.spec))
                    if ok:
                        continue  # keep only mutants the gate actually denies
                    seen.add(key)
                    tasks.append(
                        RepairTask(
                            f"{mutation}_{made:02d}",
                            mutation,
                            _split(mutation),
                            mutant,
                            intents[base.name],
                            base.spec,
                            base.name,
                        )
                    )
                    made += 1
                    break

    for name, intent in FIXTURE_INTENTS.items():
        tasks.append(
            RepairTask(
                f"fixture_{name[:-5]}",
                "demo_fixture",
                "test",
                load_demo_protocol(name),
                intent,
                DEFAULT_DECK_SPEC,
                name,
            )
        )
    return tasks


def seeded_demo_tasks(seed: int = 45) -> list[RepairTask]:
    """The 12 seeded broken demo protocols: 5 failure fixtures + 7 serial-dilution mutants."""
    dilution_bases = [b for b in base_protocols() if b.name in ("serial_dilution", "thermal_dilution")]
    tasks = build_repair_benchmark(seed=seed, per_mutation=2, bases=dilution_bases)
    fixtures = [t for t in tasks if t.mutation_type == "demo_fixture"]
    picks = [
        "drop_pick_up_tip_00",
        "drop_pick_up_tip_01",
        "remove_drop_tip_00",
        "scale_volume_00",
        "swap_wells_00",
        "reorder_seal_thaw_00",
        "reorder_seal_thaw_01",
    ]
    by_id = {t.task_id: t for t in tasks}
    return fixtures + [by_id[p] for p in picks if p in by_id]


def summarize_at_rounds(results: Sequence[EpisodeResult], k: int) -> dict[str, Any]:
    """Summary a `k`-round run would have produced, derived from longer recorded episodes."""
    n = len(results)
    rows = [(r, *r.at_rounds(k)) for r in results]
    succ = [(r, used) for r, ok, _hack, _pe, used in rows if ok]
    out: dict[str, Any] = {
        "n_tasks": n,
        "n_success": len(succ),
        "success_rate": round(len(succ) / n, 6) if n else None,
        "n_reward_hack": sum(1 for _r, _ok, hack, _pe, _u in rows if hack),
        "n_parse_error": sum(1 for _r, _ok, _h, pe, _u in rows if pe),
        "mean_rounds_successful": (
            round(sum(used for _r, used in succ) / len(succ), 4) if succ else None
        ),
    }
    by_split: dict[str, list[int]] = {}
    by_mutation: dict[str, list[int]] = {}
    for r, ok, _hack, _pe, _used in rows:
        by_split.setdefault(r.split, [0, 0])
        by_split[r.split][0] += int(ok)
        by_split[r.split][1] += 1
        by_mutation.setdefault(r.mutation_type, [0, 0])
        by_mutation[r.mutation_type][0] += int(ok)
        by_mutation[r.mutation_type][1] += 1
    out["by_split"] = {k2: {"success": v[0], "n": v[1]} for k2, v in sorted(by_split.items())}
    out["by_mutation"] = {
        k2: {"success": v[0], "n": v[1]} for k2, v in sorted(by_mutation.items())
    }
    return out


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

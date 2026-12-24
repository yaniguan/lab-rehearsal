"""Evaluate repair policies on the verifier-guided repair benchmark (issue #45).

Default (CPU, no model): runs the deterministic rule-based reference repairer and two probes
(`echo` = resubmit unchanged, `delete_transfers` = reward-hacking probe) under three feedback
modes (structured deny reasons / generic "protocol invalid" / none) at 1, 3 and 5 rounds, on
the 12 seeded demo tasks and on the full benchmark, and writes
`results/repair_env_reference.json`.

With `--hf-model <id>` it runs an instruct model through `transformers` (optional dependency,
intended for a GPU node) with the same loop and writes `results/repair_env_<model>.json`.
`--export-tasks PATH` writes the benchmark as JSONL for use as a separate post-training task.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import random
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal import rehearse, verify  # noqa: E402
from lab_rehearsal.repair_env import (  # noqa: E402
    HELDOUT_MUTATIONS,
    REPAIR_ENV_VERSION,
    TRAIN_MUTATIONS,
    CallablePolicy,
    DeleteTransfersPolicy,
    EchoPolicy,
    EpisodeResult,
    RepairPolicy,
    RuleBasedRepairPolicy,
    base_protocols,
    build_repair_benchmark,
    run_repair_episode,
    seeded_demo_tasks,
    summarize_at_rounds,
)

FEEDBACK_MODES = ("structured", "generic", "none")
ROUNDS = (1, 3, 5)


def demo_verdicts() -> dict[str, bool]:
    out = {}
    for p in sorted((REPO_ROOT / "demo" / "protocols").glob("*.json")):
        ok, _ = verify(*rehearse(json.loads(p.read_text(encoding="utf-8"))))
        out[p.name] = ok
    return out


def _paired_gap_ci(
    structured: Sequence[EpisodeResult],
    generic: Sequence[EpisodeResult],
    k: int,
    *,
    n_boot: int = 10000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Bootstrap a 95% interval for the structured-minus-generic success gap at `k` rounds.

    The two conditions run the same tasks, so the bootstrap resamples task indices and keeps
    both conditions paired within a resample.
    """
    by_task: dict[str, int] = {}
    pairs: list[tuple[int, int]] = []
    for s_res in structured:
        by_task[s_res.task_id] = len(pairs)
        pairs.append((int(s_res.at_rounds(k)[0]), 0))
    for g_res in generic:
        idx = by_task.get(g_res.task_id)
        if idx is not None:
            pairs[idx] = (pairs[idx][0], int(g_res.at_rounds(k)[0]))

    n = len(pairs)
    if n == 0:
        return {"gap": None, "ci95_low": None, "ci95_high": None, "n": 0}
    point = sum(a - b for a, b in pairs) / n

    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        total = 0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            total += a - b
        draws.append(total / n)
    draws.sort()
    return {
        "gap": round(point, 6),
        "ci95_low": round(draws[int(0.025 * n_boot)], 6),
        "ci95_high": round(draws[int(0.975 * n_boot) - 1], 6),
        "n": n,
        "n_boot": n_boot,
    }


def evaluate(policies: dict[str, RepairPolicy], tasks_by_set: dict[str, list[Any]]) -> dict[str, Any]:
    """Run each policy once at `max(ROUNDS)` rounds and derive every shorter-round summary.

    Episodes stop at the first success, so one 5-round run already contains the 1- and 3-round
    outcomes as prefixes. Re-running per `k` only repeated work (and, for a model policy, cost).
    """
    out: dict[str, Any] = {}
    max_rounds = max(ROUNDS)
    for set_name, tasks in tasks_by_set.items():
        for pname, policy in policies.items():
            episodes: dict[str, list[EpisodeResult]] = {}
            for fb in FEEDBACK_MODES:
                res = [
                    run_repair_episode(t, policy, max_rounds=max_rounds, feedback=fb)
                    for t in tasks
                ]
                episodes[fb] = res
                for rounds in ROUNDS:
                    out.setdefault(set_name, {}).setdefault(pname, {}).setdefault(fb, {})[
                        f"rounds_{rounds}"
                    ] = summarize_at_rounds(res, rounds)

            # Headline comparison: does a structured deny reason beat "protocol invalid"?
            heldout = {
                fb: [r for r in rs if r.split == "test"] for fb, rs in episodes.items()
            }
            out[set_name][pname]["structured_vs_generic"] = {
                "heldout_rounds_5": _paired_gap_ci(
                    heldout["structured"], heldout["generic"], max_rounds
                ),
                "all_tasks_rounds_5": _paired_gap_ci(
                    episodes["structured"], episodes["generic"], max_rounds
                ),
            }
    return out


def hf_policies(
    model_id: str,
    *,
    max_new_tokens: int = 2048,
    n_seeds: int = 3,
    temperature: float = 0.7,
) -> dict[str, RepairPolicy]:  # pragma: no cover - needs model weights and a GPU
    """One greedy decode run plus `n_seeds` sampled runs of the same instruct model.

    Loads the weights once and reuses them across runs; each sampled run reseeds `torch` so the
    run is reproducible from the recorded seed.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

    def _make(label: str, seed: int | None) -> RepairPolicy:
        def _gen(prompt: str) -> str:
            if seed is not None:
                torch.manual_seed(seed)
            msgs = [{"role": "user", "content": prompt}]
            ids = tok.apply_chat_template(
                msgs, add_generation_prompt=True, return_tensors="pt"
            ).to(model.device)
            out = model.generate(
                ids,
                max_new_tokens=max_new_tokens,
                do_sample=seed is not None,
                temperature=temperature if seed is not None else None,
            )
            return tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)

        return CallablePolicy(_gen)

    policies: dict[str, RepairPolicy] = {f"{model_id}@greedy": _make("greedy", None)}
    for s in range(n_seeds):
        policies[f"{model_id}@seed{s}"] = _make(f"seed{s}", s)
    return policies


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-model", default=None)
    ap.add_argument("--export-tasks", default=None)
    ap.add_argument(
        "--seeds",
        type=int,
        default=3,
        help="Sampled decode runs in addition to greedy, for --hf-model (default: 3).",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for the seeded --hf-model runs (default: 0.7).",
    )
    ap.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="Generation budget per repair round for --hf-model (default: 2048).",
    )
    args = ap.parse_args(argv)

    seeded = seeded_demo_tasks()
    full = build_repair_benchmark()
    if args.export_tasks:
        with Path(args.export_tasks).open("w", encoding="utf-8") as fh:
            for t in full:
                fh.write(
                    json.dumps(
                        {
                            "task_id": t.task_id,
                            "mutation_type": t.mutation_type,
                            "split": t.split,
                            "broken_steps": t.broken_steps,
                            "intent": {k: asdict(v) for k, v in t.intent.wells.items()},
                            "frozen_locs": sorted(t.spec.frozen_locs),
                        }
                    )
                    + "\n"
                )

    if args.hf_model:  # pragma: no cover
        policies = hf_policies(
            args.hf_model,
            max_new_tokens=args.max_new_tokens,
            n_seeds=args.seeds,
            temperature=args.temperature,
        )
        out_path = REPO_ROOT / "results" / f"repair_env_{args.hf_model.replace('/', '__')}.json"
    else:
        policies = {
            "rule_based_reference": RuleBasedRepairPolicy(),
            "echo": EchoPolicy(),
            "delete_transfers_probe": DeleteTransfersPolicy(),
        }
        out_path = REPO_ROOT / "results" / "repair_env_reference.json"

    report = {
        "benchmark": "verifier_guided_protocol_repair",
        "repair_env_version": REPAIR_ENV_VERSION,
        "environment": {"python_version": platform.python_version(), "platform": platform.platform()},
        "train_mutations": list(TRAIN_MUTATIONS),
        "heldout_mutations": list(HELDOUT_MUTATIONS),
        "n_seeded_tasks": len(seeded),
        "seeded_task_ids": [t.task_id for t in seeded],
        "n_benchmark_tasks": len(full),
        "base_protocols": {
            b.name: {"n_steps": len(b.steps), "frozen_locs": sorted(b.spec.frozen_locs)}
            for b in base_protocols()
        },
        "benchmark_task_sources": {
            s: sum(t.source == s for t in full) for s in sorted({t.source for t in full})
        },
        "benchmark_task_counts": {m: sum(t.mutation_type == m for t in full) for m in sorted({t.mutation_type for t in full})},
        "demo_protocol_verdicts": demo_verdicts(),
        "results": evaluate(policies, {"seeded_12": seeded, "full_benchmark": full}),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    s = report["results"]["seeded_12"]
    for pname in policies:
        print(
            f"{pname}: seeded 5 rounds structured={s[pname]['structured']['rounds_5']['n_success']}/12 "
            f"generic={s[pname]['generic']['rounds_5']['n_success']}/12 none={s[pname]['none']['rounds_5']['n_success']}/12"
        )
    fb = report["results"]["full_benchmark"]
    for pname in policies:
        gap = fb[pname]["structured_vs_generic"]["heldout_rounds_5"]
        print(
            f"{pname}: held-out structured-minus-generic gap at 5 rounds = "
            f"{gap['gap']:+.4f} (95% CI {gap['ci95_low']:+.4f}..{gap['ci95_high']:+.4f}, n={gap['n']})"
        )
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

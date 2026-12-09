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
import sys
from typing import Any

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
    RepairPolicy,
    RuleBasedRepairPolicy,
    build_repair_benchmark,
    run_repair_episode,
    seeded_demo_tasks,
    summarize,
)

FEEDBACK_MODES = ("structured", "generic", "none")
ROUNDS = (1, 3, 5)


def demo_verdicts() -> dict[str, bool]:
    out = {}
    for p in sorted((REPO_ROOT / "demo" / "protocols").glob("*.json")):
        ok, _ = verify(*rehearse(json.loads(p.read_text(encoding="utf-8"))))
        out[p.name] = ok
    return out


def evaluate(policies: dict[str, RepairPolicy], tasks_by_set: dict[str, list[Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for set_name, tasks in tasks_by_set.items():
        for pname, policy in policies.items():
            for fb in FEEDBACK_MODES:
                for rounds in ROUNDS:
                    res = [run_repair_episode(t, policy, max_rounds=rounds, feedback=fb) for t in tasks]
                    out.setdefault(set_name, {}).setdefault(pname, {}).setdefault(fb, {})[f"rounds_{rounds}"] = summarize(res)
    return out


def hf_policy(model_id: str, max_new_tokens: int = 2048) -> RepairPolicy:  # pragma: no cover - needs a model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

    def _gen(prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
        return tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)

    return CallablePolicy(_gen)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-model", default=None)
    ap.add_argument("--export-tasks", default=None)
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
        policies: dict[str, RepairPolicy] = {args.hf_model: hf_policy(args.hf_model)}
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
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluate the 96-well deck twin against the BioProBench `ERR` split (issue #49).

Reads the gitignored `data/bioprobench/ERR_test.json` (`eval_only=true`, `CC-BY-NC-4.0`) and
writes `results/bioprobench_err.json` with, per subset and per error `type`:

  * the converted-record counts and how many corrupted/corrected pairs convert identically,
  * the 2x2 paired confusion of corrupted vs corrected twin verdicts,
  * per-rule violation histograms,
  * the paired-detection headline (right-direction flips minus wrong-direction flips).

Raw `PASS`/`BLOCK` counts per subset are reported too, but they are not a detection signal: the
block rate is driven by how far each record's quantities sit outside the single-P300 96-well
envelope, not by whether the record carries an injected error. Paired detection is the metric.

Usage:
    python scripts/eval_bioprobench_err.py [--data PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal.core import rehearse, verify  # noqa: E402
from lab_rehearsal.open_datasets import from_bioprobench_parsed  # noqa: E402

DEFAULT_DATA_PATH = REPO_ROOT / "data" / "bioprobench" / "ERR_test.json"
DEFAULT_OUT_PATH = REPO_ROOT / "results" / "bioprobench_err.json"

ERROR_TYPES = ("parameter", "reagent", "operation")


def _rehearse_variant(
    record: Mapping[str, Any], variant: str
) -> tuple[list[dict[str, Any]] | None, tuple[tuple[str, str], ...], bool | None, list[str]]:
    """Convert and rehearse one ERR variant, returning (steps, unmodelled_sig, verdict, rules)."""
    try:
        parsed = from_bioprobench_parsed(record, variant=variant)
    except ValueError:
        return None, (), None, []
    if not parsed.steps:
        # No deck step survived conversion, but the `unmodelled` markers still say what the
        # record contained, so they are reported rather than discarded with the record.
        return None, parsed.unmodelled_signature(), None, []
    trace, end = rehearse(parsed.steps, spec=parsed.spec)
    approved, violations = verify(trace, end)
    rules = [str(v["rule"]) for v in violations]
    return parsed.steps, parsed.unmodelled_signature(), bool(approved), rules


def evaluate_err_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate paired twin verdicts over BioProBench `ERR` records."""
    clean_verdicts: Counter[str] = Counter()
    corrupt_verdicts: Counter[str] = Counter()
    clean_rules: Counter[str] = Counter()
    corrupt_rules: Counter[str] = Counter()
    unconvertible: Counter[str] = Counter()
    unconvertible_fields: Counter[str] = Counter()

    per_type: dict[str, dict[str, Any]] = {
        t: {
            "paired_records": 0,
            "identical_steps": 0,
            "identical_steps_and_unmodelled": 0,
            "confusion": Counter(),
            "right_direction_flips": 0,
            "wrong_direction_flips": 0,
            "unmodelled_fields": Counter(),
        }
        for t in ERROR_TYPES
    }

    for record in records:
        err_type = str(record.get("type", "unknown"))
        is_clean = bool(record.get("is_correct"))

        cand_steps, cand_unmod, cand_ok, cand_rules = _rehearse_variant(record, "candidate")
        if cand_steps is None:
            unconvertible["clean" if is_clean else "corrupted"] += 1
            unconvertible_fields.update(f for f, _v in cand_unmod)
            continue

        if is_clean:
            clean_verdicts["PASS" if cand_ok else "BLOCK"] += 1
            clean_rules.update(cand_rules)
            continue

        corrupt_verdicts["PASS" if cand_ok else "BLOCK"] += 1
        corrupt_rules.update(cand_rules)

        corr_steps, corr_unmod, corr_ok, _ = _rehearse_variant(record, "corrected")
        bucket = per_type.setdefault(
            err_type,
            {
                "paired_records": 0,
                "identical_steps": 0,
                "identical_steps_and_unmodelled": 0,
                "confusion": Counter(),
                "right_direction_flips": 0,
                "wrong_direction_flips": 0,
                "unmodelled_fields": Counter(),
            },
        )
        bucket["paired_records"] += 1
        bucket["unmodelled_fields"].update(f for f, _v in cand_unmod)

        if corr_steps is not None and corr_steps == cand_steps:
            bucket["identical_steps"] += 1
            if corr_unmod == cand_unmod:
                bucket["identical_steps_and_unmodelled"] += 1

        key = f"corrupted_{'PASS' if cand_ok else 'BLOCK'}__corrected_"
        key += "UNCONVERTIBLE" if corr_ok is None else ("PASS" if corr_ok else "BLOCK")
        bucket["confusion"][key] += 1

        if cand_ok is False and corr_ok is True:
            bucket["right_direction_flips"] += 1
        elif cand_ok is True and corr_ok is False:
            bucket["wrong_direction_flips"] += 1

    right = sum(b["right_direction_flips"] for b in per_type.values())
    wrong = sum(b["wrong_direction_flips"] for b in per_type.values())
    paired_total = sum(b["paired_records"] for b in per_type.values())

    return {
        "total_records": len(records),
        "subsets": {
            "corrupted": {
                "converted_records": sum(corrupt_verdicts.values()),
                "twin_pass": corrupt_verdicts["PASS"],
                "twin_block": corrupt_verdicts["BLOCK"],
                "rules": dict(sorted(corrupt_rules.items())),
            },
            "clean": {
                "converted_records": sum(clean_verdicts.values()),
                "twin_pass": clean_verdicts["PASS"],
                "twin_block": clean_verdicts["BLOCK"],
                "rules": dict(sorted(clean_rules.items())),
            },
            "unconvertible": dict(sorted(unconvertible.items())),
            "unconvertible_unmodelled_fields": dict(sorted(unconvertible_fields.items())),
        },
        "per_error_type": {
            t: {
                "paired_records": b["paired_records"],
                "identical_steps": b["identical_steps"],
                "identical_steps_and_unmodelled": b["identical_steps_and_unmodelled"],
                "confusion": dict(sorted(b["confusion"].items())),
                "right_direction_flips": b["right_direction_flips"],
                "wrong_direction_flips": b["wrong_direction_flips"],
                "unmodelled_fields": dict(sorted(b["unmodelled_fields"].items())),
            }
            for t, b in sorted(per_type.items())
        },
        "paired_detection": {
            "paired_records": paired_total,
            "right_direction_flips": right,
            "wrong_direction_flips": wrong,
            "net_detection": right - wrong,
            "block_rate_corrupted": _rate(corrupt_verdicts["BLOCK"], sum(corrupt_verdicts.values())),
            "block_rate_clean": _rate(clean_verdicts["BLOCK"], sum(clean_verdicts.values())),
        },
    }


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = ap.parse_args(argv)

    if not args.data.exists():
        print(
            f"missing {args.data}\n"
            "BioProBench is eval-only (CC-BY-NC-4.0) and is not redistributed in this repo.\n"
            "Download ERR_test.json from https://huggingface.co/datasets/BioProBench/BioProBench",
            file=sys.stderr,
        )
        return 2

    records = json.loads(args.data.read_text())
    if not isinstance(records, list):
        print(f"{args.data} must contain a JSON list of ERR records", file=sys.stderr)
        return 2

    report = evaluate_err_records(records)
    report["source"] = {
        "dataset_id": "bioprobench",
        "split": args.data.name,
        "eval_only": True,
        "spdx": "CC-BY-NC-4.0",
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    det = report["paired_detection"]
    print(f"wrote {args.out}")
    print(
        f"paired records {det['paired_records']}, "
        f"right-direction flips {det['right_direction_flips']}, "
        f"wrong-direction flips {det['wrong_direction_flips']}, "
        f"net {det['net_detection']}"
    )
    print(
        f"block rate corrupted {det['block_rate_corrupted']} vs clean {det['block_rate_clean']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

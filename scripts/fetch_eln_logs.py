"""Download and SHA-256 verify public Chemotion ELN archives & API samples into gitignored data/.

Datasets fetched:
  1. The Chemotion Files - Case 001 (`10.5281/zenodo.10577628`, `CC-BY-4.0`)
  2. The Chemotion Files - Case 002 (`10.5281/zenodo.10890293`, `CC-BY-4.0`)
  3. Optional live query against Chemotion Repository Public REST API (`/api/v1/public/reactions`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal.eln_log_pipeline import (
    parse_chemotion_api_reactions,
    parse_chemotion_archive,
    rehearse_eln_reaction,
)

CHEMOTION_PUBLIC_API_URL = (
    "https://www.chemotion-repository.net/api/v1/public/reactions?offset=0&limit=5"
)


@dataclass(frozen=True)
class ZenodoELNArtifact:
    """Verified Zenodo Chemotion ELN archival bundle with pinned SHA-256 digest."""

    record_id: str
    doi: str
    spdx_license: str
    cache_prefix: str
    filename: str
    url: str
    sha256: str
    size_bytes: int


ZENODO_ELN_ARTIFACTS: tuple[ZenodoELNArtifact, ...] = (
    ZenodoELNArtifact(
        record_id="10577628",
        doi="10.5281/zenodo.10577628",
        spdx_license="CC-BY-4.0",
        cache_prefix="10577628_The_Chemotion_Files_Case_001_v02.zip",
        filename="The_Chemotion_Files_Case_001_v02.zip",
        url="https://zenodo.org/api/records/10577628/files/The_Chemotion_Files_Case_001_v02.zip/content",
        sha256="8ef9285206edd022154415f1e004c6dfbb09406e75ffe7259c13f9c5527b79ff",
        size_bytes=149525,
    ),
    ZenodoELNArtifact(
        record_id="10890293",
        doi="10.5281/zenodo.10890293",
        spdx_license="CC-BY-4.0",
        cache_prefix="10890293_The_Chemotion_Files-Case_002_v02.zip",
        filename="The_Chemotion_Files-Case_002_v02.zip",
        url="https://zenodo.org/api/records/10890293/files/The_Chemotion_Files-Case_002_v02.zip/content",
        sha256="82ed85f92bac952847b7bafcb0fde714f6102e388bcd7948a6e04023a94cf461",
        size_bytes=2270779,
    ),
)


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> None:
    """Verify file SHA-256 digest or raise ValueError (fail-closed)."""
    actual = compute_sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for '{path.name}': expected {expected_sha256}, got {actual}."
        )


def fetch_eln_artifact(
    spec: ZenodoELNArtifact,
    dest_dir: Path,
    *,
    cache_dir: Path | None = None,
    timeout_s: float = 60.0,
) -> Path:
    """Download (or seed from `cache_dir`) a Chemotion Zenodo archive and verify SHA-256."""
    rec_dir = dest_dir / f"zenodo_{spec.record_id}"
    rec_dir.mkdir(parents=True, exist_ok=True)
    target = rec_dir / spec.filename

    if target.exists():
        verify_sha256(target, spec.sha256)
        return target

    if cache_dir is not None:
        for cand in (cache_dir / spec.cache_prefix, cache_dir / spec.filename):
            if cand.exists():
                shutil.copy2(cand, target)
                verify_sha256(target, spec.sha256)
                return target

    tmp_target = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "lab-rehearsal-eln-fetcher/0.2"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_target.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f)

    try:
        verify_sha256(tmp_target, spec.sha256)
    except ValueError:
        tmp_target.unlink(missing_ok=True)
        raise

    tmp_target.replace(target)
    return target


def fetch_all_eln_archives(
    data_dir: Path,
    *,
    cache_dir: Path | None = None,
) -> dict[str, Path]:
    """Fetch and SHA-256 verify all pinned Zenodo Chemotion ELN archives."""
    out: dict[str, Path] = {}
    for spec in ZENODO_ELN_ARTIFACTS:
        out[spec.record_id] = fetch_eln_artifact(spec, data_dir, cache_dir=cache_dir)
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for fetching and rehearsing Chemotion ELN archival exports."""
    parser = argparse.ArgumentParser(
        description="Fetch and SHA-256 verify Chemotion ELN Zenodo archives and rehearse."
    )
    parser.add_argument(
        "--data-dir",
        default=str(REPO_ROOT / "data" / "eln_logs"),
        help="Target gitignored directory (default: data/eln_logs).",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional local Zenodo cache directory to seed downloads before network fetch.",
    )
    parser.add_argument(
        "--fetch-public-api",
        action="store_true",
        help="Also query live Chemotion Repository /api/v1/public/reactions.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON summary.",
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    archives = fetch_all_eln_archives(data_dir, cache_dir=cache_dir)

    reports_json: list[dict[str, Any]] = []
    for rec_id, zip_path in sorted(archives.items()):
        records = parse_chemotion_archive(zip_path, archive_license="CC-BY-4.0")
        for rec in records:
            rep = rehearse_eln_reaction(rec)
            reports_json.append(rep.to_dict())

    if args.fetch_public_api:
        req = urllib.request.Request(
            CHEMOTION_PUBLIC_API_URL,
            headers={"User-Agent": "lab-rehearsal-eln-fetcher/0.2"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            api_payload = json.loads(resp.read().decode("utf-8"))
        api_path = data_dir / "chemotion_public_api_sample.json"
        api_path.write_text(json.dumps(api_payload, indent=2) + "\n", encoding="utf-8")
        for rec in parse_chemotion_api_reactions(api_payload):
            reports_json.append(rehearse_eln_reaction(rec).to_dict())

    if args.json:
        print(
            json.dumps(
                {
                    "verified_archives": {k: str(v) for k, v in archives.items()},
                    "reports": reports_json,
                },
                indent=2,
            )
        )
    else:
        for rep_d in reports_json:
            verdict = "APPROVED" if rep_d["approved_for_automation"] else "DENIED"
            print(
                f"[{verdict}] {rep_d['record_name']} ({rep_d['source_format']}, "
                f"{rep_d['license_gate']['spdx_license']}): "
                f"peak_fill={rep_d['peak_fill_fraction']:.1%}, "
                f"hazards={len(rep_d['hazards'])}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

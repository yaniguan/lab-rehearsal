# ELN Reaction & Bench Operation History Pipeline

`lab_rehearsal.eln_log_pipeline` provides a fail-closed ingestion, provenance-audit, and pre-automation digital-twin rehearsal pipeline for real Electronic Lab Notebook (ELN) and structured chemical reaction repositories.

## Supported Public ELN & Reaction Schemas

| Source Format | Public Dataset / Endpoint | SPDX License |
| :--- | :--- | :--- |
| **`chemotion_archive`** | Chemotion ELN Archival Exports: Case 001 ([`https://doi.org/10.5281/zenodo.10577628`](https://doi.org/10.5281/zenodo.10577628)) & Case 002 ([`https://doi.org/10.5281/zenodo.10890293`](https://doi.org/10.5281/zenodo.10890293)) (`export.json`, `description.txt`) | `CC-BY-4.0` |
| **`chemotion_api`** | Chemotion Repository Public REST API ([`https://www.chemotion-repository.net/`](https://www.chemotion-repository.net/), `/api/v1/public/reactions`) | Per-record (`CC-BY-4.0` / `CC-BY-SA-4.0`) |
| **`ord_json`** | Open Reaction Database (`ORD`) Schema ([`https://github.com/open-reaction-database/ord-schema`](https://github.com/open-reaction-database/ord-schema)) | `CC-BY-SA-4.0` |

## Three-Stage Architecture

1. **Provenance, Revision & Fail-Closed License Gate (`evaluate_eln_license_gate`)**:
   - Extracts Chemotion `Labimotion::ElementKlass` (`base_revision`, `current_revision`), `Sample` thermophysical metadata (`density`, `boiling_point`, `purity`, `deprecated_solvent`, `created_at`, `updated_at`), `Container` hierarchical `ancestry` trees, and analytical `Attachment` MD5/SHA-256 checksums cross-checked against `.zip` archive contents and `description.txt`.
   - Parses Chemotion REST API `taggable_data` (`queued_at`, `doi_reg_at`, `published_at`, `publication_lead_time_days`, `products_rinchi`) and maps per-record licenses (`"CC BY"` -> `CC-BY-4.0`, `"CC BY-SA"` -> `CC-BY-SA-4.0`) while fail-closed rejecting missing, `NOASSERTION`, `is_top_secret`, or non-commercial records.

2. **Procedural Bench-Step Extractor & Mass/Volume Discrepancy Auditor**:
   - Extracts chronological `addition`, `heating_cooling`, `stirring`, `quench`, `extraction`, and `evaporation` steps from structured Chemotion `Reaction` join tables, Quill Delta prose (`description`, `observation`), Chemotion API envelopes, and ORD `inputs` / `conditions` / `workups`.
   - Computes per-sample dosing drift (`real_amount_value - target_amount_value`), flagging unrecorded actual weights and relative drift exceeding `max_dosing_drift_pct` (`10%` default).

3. **Digital-Twin Vessel Trajectory & Safety Rehearsal (`rehearse_eln_reaction`)**:
   - Simulates continuous vessel fill fraction (`liquid_volume_ml / vessel_capacity_ml`) against container overflow and working headspace limits (`80%` default).
   - Evaluates unsealed thermal boiling-point margins (`boiling_point_margin_c = active_boiling_point_c - temperature_c`), semi-adiabatic `quench` exotherm temperature spikes (hydride/organometallic/strong-acid quenches, dropwise vs dump addition, ice-bath cooling), and Antoine vapor-pressure open-vessel evaporation losses (`antoine_evaporation_rate_ul_per_min`).
   - Lowers liquid additions, mixing, sealing, and incubation into `lab_rehearsal.core` micro-steps (`rehearse(...)`) and emits a fail-closed `ELNRehearsalReport` (`approved_for_automation`).

## CLI Usage

```bash
# Download and SHA-256 verify Zenodo 10577628 & 10890293 into gitignored data/eln_logs/
python scripts/fetch_eln_logs.py --json

# Rehearse Chemotion archival exports, Chemotion API payloads, or ORD JSON reactions
python -m lab_rehearsal.eln_log_pipeline \
  --input tests/fixtures/chemotion_case001_excerpt.json \
  --json
```

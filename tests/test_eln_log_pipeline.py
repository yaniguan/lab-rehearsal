"""Tests for the ELN reaction & bench operation history rehearsal pipeline."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal.eln_log_pipeline import (
    evaluate_eln_license_gate,
    parse_chemotion_api_reactions,
    parse_chemotion_archive,
    parse_chemotion_boiling_point_c,
    parse_eln_source,
    parse_ord_reactions,
    rehearse_eln_reaction,
)
from lab_rehearsal.eln_log_pipeline import (
    main as eln_cli_main,
)

FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
CHEMOTION_FIXTURE = FIXTURES_DIR / "chemotion_case001_excerpt.json"


def test_license_gate_maps_cc_licenses_and_fails_closed_on_missing_or_nc() -> None:
    cc_by = evaluate_eln_license_gate("CC BY")
    assert cc_by.passed is True
    assert cc_by.spdx_license == "CC-BY-4.0"
    assert cc_by.commercial_use_ok is True

    cc_by_sa = evaluate_eln_license_gate("CC BY-SA")
    assert cc_by_sa.passed is True
    assert cc_by_sa.spdx_license == "CC-BY-SA-4.0"
    assert cc_by_sa.commercial_use_ok is True

    missing = evaluate_eln_license_gate(None)
    assert missing.passed is False
    assert missing.spdx_license == "NOASSERTION"
    assert missing.reason == "missing_license"

    unknown = evaluate_eln_license_gate("Proprietary Internal ELN")
    assert unknown.passed is False

    nc_blocked = evaluate_eln_license_gate("CC BY-NC", require_commercial_ok=True)
    assert nc_blocked.passed is False
    assert nc_blocked.spdx_license == "CC-BY-NC-4.0"

    secret_blocked = evaluate_eln_license_gate("CC BY", is_top_secret=True)
    assert secret_blocked.passed is False
    assert secret_blocked.reason == "top_secret_record_blocked"


def test_chemotion_case001_002_fixture_revisions_containers_attachments_and_rehearsal() -> None:
    assert CHEMOTION_FIXTURE.stat().st_size < 25_000
    records = parse_eln_source(CHEMOTION_FIXTURE)
    assert len(records) == 1
    rec = records[0]

    assert rec.source_format == "chemotion_archive"
    assert rec.license_gate.passed is True
    assert rec.license_gate.spdx_license == "CC-BY-4.0"

    # Verify Labimotion::ElementKlass base_revision & current_revision parsing
    klass_by_name = {ek.name: ek for ek in rec.element_klasses}
    assert "sample" in klass_by_name and "reaction" in klass_by_name
    assert klass_by_name["sample"].base_revision == "00d43816382b4f5723791d4bea4517e4dcfb0b6e"
    assert klass_by_name["sample"].current_revision == 0

    # Verify Sample boiling-point range parsing (34.6...Infinity -> 34.6 C, 65.0..67.0 -> 65.0 C)
    bp_by_label = {s.short_label: s.boiling_point_c for s in rec.samples}
    assert bp_by_label["TFE-100"] == pytest.approx(34.6)
    assert bp_by_label["TFE-101"] == pytest.approx(65.0)
    assert bp_by_label["TFE-96"] == pytest.approx(116.0)
    assert parse_chemotion_boiling_point_c("-Infinity...Infinity") is None

    # Verify Container ancestry tree reconstruction (root depth=0 -> analyses child depth=1)
    roots = [c for c in rec.containers if c.depth == 0]
    children = [c for c in rec.containers if c.depth == 1]
    assert len(roots) == 4
    assert len(children) == 4
    assert all(len(r.children_ids) == 1 for r in roots)

    # Verify Attachment checksums
    assert len(rec.attachments) >= 3
    assert all(a.checksum and len(a.checksum) >= 32 for a in rec.attachments)

    # Rehearse safe ambient panel preparation
    report = rehearse_eln_reaction(rec)
    assert report.approved_for_automation is True
    assert report.core_verify_passed is True
    assert len(report.blocking_hazards) == 0
    assert report.min_boiling_point_margin_c == pytest.approx(9.6)  # 34.6 C - 25.0 C


def test_chemotion_structured_reaction_dosing_discrepancy_and_boilover_gate() -> None:
    export_payload = {
        "license": "CC-BY-4.0",
        "Labimotion::ElementKlass": {},
        "Sample": {
            "s-sm": {
                "short_label": "RX-SM1",
                "name": "4-bromobenzaldehyde",
                "target_amount_value": 1.00,
                "target_amount_unit": "g",
                "real_amount_value": 1.28,  # +28% dosing drift (> 10% limit)
                "real_amount_unit": "g",
                "purity": 0.98,
                "deprecated_solvent": "DCM",
                "molecular_mass": 185.02,
                "created_at": "2025-02-01T10:00:00Z",
                "updated_at": "2025-02-01T10:15:00Z",
            },
            "s-solv": {
                "short_label": "RX-DCM",
                "name": "dichloromethane",
                "target_amount_value": 20.0,
                "target_amount_unit": "mL",
                "real_amount_value": 20.2,
                "real_amount_unit": "mL",
                "density": 1.325,
                "boiling_point": "39.6..40.0",
                "purity": 0.999,
                "deprecated_solvent": "",
            },
        },
        "Reaction": {
            "rxn-001": {
                "short_label": "RXN-001",
                "solvent": "dichloromethane",
                "temperature": {"userText": "55 °C", "valueUnit": "°C", "data": []},
                "duration": "2 h",
                "description": {
                    "ops": [
                        {
                            "insert": "Stirred at 55 °C; quenched with 15 mL water; extracted with 20 mL DCM; concentrated under reduced pressure."
                        }
                    ]
                },
                "purification": ["Extraction", "Evaporation"],
                "rinchi_string": "RInChI=1.00.1S/<>C7H5BrO/d+",
            }
        },
        "ReactionsStartingMaterialSample": {
            "j1": {"reaction_id": "rxn-001", "sample_id": "s-sm"}
        },
        "ReactionsSolventSample": {
            "j2": {"reaction_id": "rxn-001", "sample_id": "s-solv"}
        },
        "Container": {
            "c-root": {
                "ancestry": "",
                "parent_id": None,
                "containable_id": "rxn-001",
                "containable_type": "Reaction",
                "container_type": "round_bottom_flask",
                "extended_metadata": {"capacity_ml": 100.0},
            }
        },
        "Attachment": {},
    }
    records = parse_chemotion_archive(export_payload)
    assert len(records) == 1
    rec = records[0]

    op_types = [s.op_type for s in rec.steps]
    assert {"addition", "heating_cooling", "stirring", "quench", "extraction", "evaporation"} <= set(op_types)

    sm_disc = next(d for d in rec.dosing_discrepancies if d.label == "RX-SM1")
    assert sm_disc.drift_value == pytest.approx(0.28)
    assert sm_disc.drift_pct == pytest.approx(28.0)
    assert sm_disc.issue is not None and "deprecated_solvent_field:DCM" in sm_disc.issue

    report = rehearse_eln_reaction(rec)
    assert report.approved_for_automation is False
    hazard_rules = {h.rule for h in report.blocking_hazards}
    # 55 C unsealed in DCM (bp 39.6 C) + 28% dosing drift must both block automation!
    assert "dosing_mass_volume_discrepancy" in hazard_rules
    assert "boiling_point_headspace_hazard" in hazard_rules
    assert report.total_evaporated_ml > 10.0


def test_chemotion_public_api_reactions_provenance_and_unlicensed_rejection() -> None:
    api_payload = {
        "reactions": [
            {
                "id": 13585,
                "pub_id": 47227,
                "name": "PAK-196",
                "embargo": "PAK_2024-10-15",
                "published_at": "2026-11-27",
                "taggable_data": {
                    "doi": "10.14272/reaction/SA-FUHFF-UHFFFADPSC-AYLTXXDZXM",
                    "license": "CC BY",
                    "queued_at": "2024-10-15T07:20:11.526+00:00",
                    "doi_reg_at": "2026-11-27T09:22:20.342+01:00",
                    "published_at": "2026-11-27T09:22:24.515+01:00",
                    "products_rinchi": {
                        "rinchi_string": "RInChI=1.00.1S/<>C18H44O6Si4/d+",
                        "rinchi_web_key": "Web-RInChIKey=AYLTXXDZXMAHBBONG-NUHFFFADPSCTJSA",
                    },
                },
            },
            {
                "id": 99999,
                "name": "UNLICENSED-RXN",
                "taggable_data": {
                    "queued_at": "2025-01-01T00:00:00Z",
                    "license": "",
                },
            },
        ]
    }
    recs = parse_chemotion_api_reactions(api_payload)
    assert len(recs) == 2

    rep_ok = rehearse_eln_reaction(recs[0])
    assert rep_ok.approved_for_automation is True
    assert rep_ok.license_gate.spdx_license == "CC-BY-4.0"
    assert rep_ok.provenance["publication_lead_time_days"] > 700.0
    assert "rinchi_web_key" in rep_ok.provenance["products_rinchi"]

    rep_denied = rehearse_eln_reaction(recs[1])
    assert rep_denied.approved_for_automation is False
    assert any(h.rule == "license_gate_denied" for h in rep_denied.blocking_hazards)


def test_ord_json_procedural_lowering_quench_exotherm_and_overflow_hazards() -> None:
    safe_ord = {
        "dataset_id": "ord_dataset-safe001",
        "license": "CC-BY-SA-4.0",
        "reactions": [
            {
                "reaction_id": "ord-safe-reduction",
                "setup": {"vessel": {"type": "ROUND_BOTTOM_FLASK", "volume": {"value": 100.0, "units": "MILLILITER"}}},
                "inputs": {
                    "solvent_thf": {
                        "addition_order": 1,
                        "components": [
                            {
                                "identifiers": [{"type": "NAME", "value": "tetrahydrofuran"}],
                                "reaction_role": "SOLVENT",
                                "amount": {"volume": {"value": 25.0, "units": "MILLILITER"}},
                            }
                        ],
                    },
                    "ketone_substrate": {
                        "addition_order": 2,
                        "components": [
                            {
                                "identifiers": [{"type": "NAME", "value": "acetophenone"}],
                                "reaction_role": "REACTANT",
                                "amount": {"mass": {"value": 1.2, "units": "GRAM"}},
                            }
                        ],
                    },
                },
                "conditions": {
                    "temperature": {"setpoint": {"value": 0.0, "units": "CELSIUS"}},
                    "stirring": {"type": "STIR_BAR"},
                },
                "outcomes": [{"reaction_time": {"value": 30.0, "units": "MINUTE"}}],
                "workups": [
                    {
                        "type": "QUENCH",
                        "details": "Quenched dropwise at 0 C over 10 min",
                        "duration": {"value": 10.0, "units": "MINUTE"},
                        "temperature": {"setpoint": {"value": 0.0, "units": "CELSIUS"}},
                        "input": {
                            "components": [
                                {
                                    "identifiers": [{"type": "NAME", "value": "water"}],
                                    "amount": {"volume": {"value": 5.0, "units": "MILLILITER"}},
                                }
                            ]
                        },
                    },
                    {
                        "type": "EXTRACTION",
                        "input": {
                            "components": [
                                {
                                    "identifiers": [{"type": "NAME", "value": "ethyl_acetate"}],
                                    "amount": {"volume": {"value": 20.0, "units": "MILLILITER"}},
                                }
                            ]
                        },
                    },
                    {"type": "CONCENTRATION", "duration": {"value": 15.0, "units": "MINUTE"}},
                ],
            }
        ],
    }
    safe_recs = parse_ord_reactions(safe_ord)
    safe_rep = rehearse_eln_reaction(safe_recs[0])
    assert safe_rep.approved_for_automation is True
    assert safe_rep.license_gate.spdx_license == "CC-BY-SA-4.0"
    assert safe_rep.peak_fill_fraction < 0.80

    # Unsafe ORD reaction: 25 mL flask, LiAlH4 in diethyl ether, rapid dump quench of 20 mL HCl -> exotherm + overflow!
    unsafe_ord = {
        "reaction_id": "ord-unsafe-lialh4-quench",
        "license": "CC-BY-SA-4.0",
        "setup": {"vessel": {"type": "ROUND_BOTTOM_FLASK", "volume": {"value": 25.0, "units": "MILLILITER"}}},
        "inputs": {
            "ether": {
                "addition_order": 1,
                "components": [
                    {
                        "identifiers": [{"type": "NAME", "value": "diethyl_ether"}],
                        "reaction_role": "SOLVENT",
                        "amount": {"volume": {"value": 15.0, "units": "MILLILITER"}},
                    }
                ],
            },
            "hydride": {
                "addition_order": 2,
                "components": [
                    {
                        "identifiers": [{"type": "NAME", "value": "LiAlH4"}],
                        "reaction_role": "REAGENT",
                        "amount": {"mass": {"value": 2.5, "units": "GRAM"}},
                    }
                ],
            },
        },
        "conditions": {
            "temperature": {"setpoint": {"value": 25.0, "units": "CELSIUS"}},
            "stirring": {"type": "STIR_BAR"},
        },
        "workups": [
            {
                "type": "QUENCH",
                "details": "Rapidly poured aqueous HCl",
                "duration": {"value": 10.0, "units": "SECOND"},
                "input": {
                    "components": [
                        {
                            "identifiers": [{"type": "NAME", "value": "HCl"}],
                            "amount": {"volume": {"value": 15.0, "units": "MILLILITER"}},
                        }
                    ]
                },
            }
        ],
    }
    unsafe_recs = parse_ord_reactions(unsafe_ord)
    unsafe_rep = rehearse_eln_reaction(unsafe_recs[0])
    assert unsafe_rep.approved_for_automation is False
    rules = {h.rule for h in unsafe_rep.blocking_hazards}
    assert "quench_exotherm_hazard" in rules
    assert "vessel_overflow" in rules


def test_cli_and_fetch_eln_logs_sha256_guard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = eln_cli_main(["--input", str(CHEMOTION_FIXTURE), "--json", "--strict-exit"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["record_count"] == 1
    assert payload["approved_count"] == 1

    spec = importlib.util.spec_from_file_location(
        "fetch_eln_logs", REPO_ROOT / "scripts" / "fetch_eln_logs.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    bad_zip = tmp_path / "corrupt.zip"
    bad_zip.write_bytes(b"not-a-valid-chemotion-archive")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod.verify_sha256(bad_zip, "f" * 64)

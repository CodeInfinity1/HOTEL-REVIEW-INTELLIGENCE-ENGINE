"""Unit + integration tests for prism.profiles (M7, Phase P6).

Covers the deterministic rule-based profile parser: dims/archetype/hard-
constraint/category-prior recovery, weight normalization, validation,
JSON persistence, the build orchestrator, and the golden facts named in
EXECUTION_PLAN.md (P01 matches the toolkit's own sample; P08/P20/P32/P44
carry accessibility as a hard constraint, not a weight).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from prism import config, data_io, profiles

# --------------------------------------------------------------------------
# parse_profile — single-record behavior
# --------------------------------------------------------------------------
def test_parse_profile_p01_matches_toolkit_sample():
    """P01's parse must match the toolkit's literal sample schema output
    (archetype, desired_dims) verbatim -- the one ground-truth example the
    organizers themselves published (Hackathon Participant Toolkit)."""
    record = {
        "profile_id": "P01",
        "description": (
            "Solo female traveler, safety-conscious, wants a central, "
            "walkable base, keen on local culture and markets."
        ),
    }
    spec = profiles.parse_profile(record)

    assert spec.profile_id == "P01"
    assert spec.archetype == "solo_female_culture"
    assert spec.desired_dims == ("safety", "local_culture", "location_central")


def test_parse_profile_weights_sum_to_one():
    record = {"profile_id": "P02", "description": "Corporate road-warrior, needs rock-solid WiFi and meeting space, wants a quiet room for calls, mid-range expense-account budget, values a central location near the office district."}
    spec = profiles.parse_profile(record)
    assert set(spec.weights) == {"location", "wifi_work", "quiet"}
    assert pytest.approx(sum(spec.weights.values()), abs=1e-9) == 1.0
    for w in spec.weights.values():
        assert w == pytest.approx(1.0 / 3.0)


def test_parse_profile_meeting_space_does_not_trigger_spa():
    """Regression: naive substring match on 'spa' inside 'meeting space'."""
    record = {"profile_id": "P50", "description": "Corporate road-warrior, mid-range expense-account budget, values a central location near the office district, needs rock-solid WiFi and meeting space."}
    spec = profiles.parse_profile(record)
    assert "spa" not in spec.weights
    assert spec.category_prior == "4-star"


@pytest.mark.parametrize("profile_id", ["P08", "P20", "P32", "P44"])
def test_parse_profile_accessibility_is_hard_constraint_not_weight(profile_id):
    """EXECUTION_PLAN.md M7 golden: wheelchair profiles carry accessibility
    as a hard constraint, never a weight."""
    raw = {p["profile_id"]: p for p in data_io.load_raw_profiles()}
    spec = profiles.parse_profile(raw[profile_id])
    assert spec.hard_constraints == ("accessibility",)
    assert "accessibility" not in spec.weights
    assert "accessibility" in spec.desired_dims


def test_parse_profile_no_budget_language_leaves_category_prior_none():
    record = {"profile_id": "P06", "description": "Discerning traveler, values privacy and refinement, wants a world-class spa, expects impeccable five-star service."}
    spec = profiles.parse_profile(record)
    assert spec.category_prior is None


def test_parse_profile_source_text_is_preserved():
    record = {"profile_id": "P99", "description": "A quiet room and great value."}
    spec = profiles.parse_profile(record)
    assert spec.source_text == record["description"]


def test_parse_profile_raises_on_no_matched_dims():
    record = {"profile_id": "P00", "description": "Traveler with no recognizable preferences whatsoever."}
    with pytest.raises(ValueError, match="no known aspect"):
        profiles.parse_profile(record)


# --------------------------------------------------------------------------
# dim_display_label
# --------------------------------------------------------------------------
def test_dim_display_label_overrides():
    assert profiles.dim_display_label("culture") == "local_culture"
    assert profiles.dim_display_label("location") == "location_central"


def test_dim_display_label_default_identity():
    assert profiles.dim_display_label("spa") == "spa"
    assert profiles.dim_display_label("safety") == "safety"


# --------------------------------------------------------------------------
# parse_profiles — corpus-wide
# --------------------------------------------------------------------------
def test_parse_profiles_covers_full_corpus():
    raw = data_io.load_raw_profiles()
    specs = profiles.parse_profiles(raw)
    assert len(specs) == config.EXPECTED_N_PROFILES
    assert {s.profile_id for s in specs} == {p["profile_id"] for p in raw}
    for spec in specs:
        assert len(spec.desired_dims) >= 1
        if spec.weights:
            assert sum(spec.weights.values()) == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------
# validate_profiles
# --------------------------------------------------------------------------
def test_validate_profiles_ok_on_real_corpus():
    specs = profiles.parse_profiles(data_io.load_raw_profiles())
    report = profiles.validate_profiles(specs)
    assert report.ok
    assert report.n_profiles == config.EXPECTED_N_PROFILES


def test_validate_profiles_flags_duplicate_profile_id():
    spec = profiles.parse_profile({"profile_id": "P01", "description": "A quiet room and great value."})
    report = profiles.validate_profiles([spec, spec])
    assert not report.ok
    assert any(i.code == "duplicate_profile_id" for i in report.errors)


def test_validate_profiles_flags_unnormalized_weights():
    bad = profiles.PreferenceSpec(
        profile_id="PX", archetype="x", desired_dims=("value",),
        weights={"value": 2.0}, hard_constraints=(), category_prior=None,
        source_text="x",
    )
    report = profiles.validate_profiles([bad])
    assert not report.ok
    assert any(i.code == "weights_not_normalized" for i in report.errors)


def test_validate_profiles_flags_weight_key_outside_vocabulary():
    bad = profiles.PreferenceSpec(
        profile_id="PX", archetype="x", desired_dims=("nonsense",),
        weights={"nonsense": 1.0}, hard_constraints=(), category_prior=None,
        source_text="x",
    )
    report = profiles.validate_profiles([bad])
    assert not report.ok
    assert any(i.code == "invalid_weight_aspect" for i in report.errors)


def test_validate_profiles_flags_hard_constraint_double_counted_as_weight():
    bad = profiles.PreferenceSpec(
        profile_id="PX", archetype="x", desired_dims=("accessibility",),
        weights={"accessibility": 1.0}, hard_constraints=("accessibility",),
        category_prior=None, source_text="x",
    )
    report = profiles.validate_profiles([bad])
    assert not report.ok
    assert any(i.code == "hard_constraint_also_weighted" for i in report.errors)


def test_validate_profiles_flags_invalid_category_prior():
    bad = profiles.PreferenceSpec(
        profile_id="PX", archetype="x", desired_dims=("value",),
        weights={"value": 1.0}, hard_constraints=(), category_prior="2-star",
        source_text="x",
    )
    report = profiles.validate_profiles([bad])
    assert not report.ok
    assert any(i.code == "invalid_category_prior" for i in report.errors)


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------
def test_write_and_load_profiles_parsed_round_trip(tmp_path):
    specs = profiles.parse_profiles(data_io.load_raw_profiles()[:5])
    out = profiles.write_profiles_parsed(specs, tmp_path / "profiles_parsed.json")
    loaded = profiles.load_profiles_parsed(out)

    assert [s.profile_id for s in loaded] == sorted(s.profile_id for s in specs)
    by_id = {s.profile_id: s for s in loaded}
    for original in specs:
        rt = by_id[original.profile_id]
        assert rt.archetype == original.archetype
        assert rt.desired_dims == original.desired_dims
        assert rt.weights == pytest.approx(original.weights)
        assert rt.hard_constraints == original.hard_constraints
        assert rt.category_prior == original.category_prior


def test_write_profiles_parsed_is_deterministic_and_human_readable(tmp_path):
    specs = profiles.parse_profiles(data_io.load_raw_profiles()[:3])
    out1 = profiles.write_profiles_parsed(specs, tmp_path / "a.json")
    out2 = profiles.write_profiles_parsed(specs, tmp_path / "b.json")
    assert out1.read_text() == out2.read_text()
    # human-reviewable: valid indented JSON, not a single minified line.
    assert "\n" in out1.read_text()
    json.loads(out1.read_text())


def test_load_profiles_parsed_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        profiles.load_profiles_parsed(tmp_path / "absent.json")


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------
def test_build_profiles_writes_artifact_and_reports_ok(tmp_path):
    out_path = tmp_path / "profiles_parsed.json"
    result = profiles.build_profiles(
        records=data_io.load_raw_profiles(), output_path=out_path, write=True, strict=True,
    )
    assert result.report.ok
    assert result.output_path == out_path
    assert out_path.exists()
    assert len(result.specs) == config.EXPECTED_N_PROFILES


def test_build_profiles_strict_raises_on_integrity_error():
    class _BadSpecRecords(list):
        pass

    records = [{"profile_id": "P01", "description": "A quiet room and great value."}] * 2
    with pytest.raises(profiles.ProfilesIntegrityError):
        profiles.build_profiles(records=records, write=False, strict=True)


def test_build_profiles_no_write_leaves_no_file(tmp_path):
    out_path = tmp_path / "profiles_parsed.json"
    profiles.build_profiles(records=data_io.load_raw_profiles(), output_path=out_path, write=False)
    assert not out_path.exists()


# --------------------------------------------------------------------------
# CLI (mirrors tests/test_credibility.py's stage-script smoke pattern)
# --------------------------------------------------------------------------
def _load_stage_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "07_parse_profiles.py"
    spec = importlib.util.spec_from_file_location("stage07", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stage07_cli_runs_end_to_end(tmp_path):
    stage07 = _load_stage_module()
    out_path = tmp_path / "profiles_parsed.json"
    exit_code = stage07.main(["--output", str(out_path)])
    assert exit_code == 0
    assert out_path.exists()

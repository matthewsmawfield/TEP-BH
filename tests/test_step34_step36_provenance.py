"""Provenance and single-branch consistency regression tests for Step 34 -> Step 36 -> Step 50."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def _load(name: str) -> dict:
    with open(RESULTS_DIR / name, "r") as f:
        return json.load(f)


def test_step34_exports_complete_branch_provenance():
    s34 = _load("step_34_solve_interior.json")
    branches = s34.get("branches", {})
    assert len(branches) >= 6
    required_fields = {
        "branch_id", "g", "coupling", "gb_source", "phi_c", "Q_eff",
        "T_max", "N_min", "N_tilde_min", "regular", "monotone_well", "profile",
    }
    for bid, rec in branches.items():
        assert required_fields.issubset(rec.keys()), f"Missing fields in {bid}"
        prof = rec["profile"]
        assert len(prof["r"]) == len(prof["phi"]) >= 200
        assert prof["r"][0] < 1e-4 and prof["r"][-1] >= 100.0


def test_step36_enforces_branch_provenance_and_full_profiles():
    s34 = _load("step_34_solve_interior.json")
    s36 = _load("step_36_phantom_mass_critical.json")

    unstr = s36["unstretched_space_temporal_metric_at_g_crit"]
    # Canonical Sotiriou-Zhou full profile must be present and EHT-compatible
    sz = unstr["sGB_SZ_full_profile_eta_0p30"]
    assert sz["profile_method"] == "analytic_full_profile"
    assert abs(sz["phantom_mass_percent"] - 5.798) < 0.05
    assert abs(sz["eht"]["M87"]["sigma_tep"]) < 0.05

    # Every Step 34 branch in Step 36 must match Step 34 provenance exactly
    s36_branches = unstr["step34_solved_branches"]
    assert set(s36_branches.keys()) == set(s34["branches"].keys())
    for bid, rec36 in s36_branches.items():
        rec34 = s34["branches"][bid]
        assert rec36["profile_method"] == "solved_bvp_cubic_spline"
        assert rec36["coupling"] == rec34["coupling"]
        assert rec36["gb_source"] == rec34["gb_source"]
        assert abs(rec36["g"] - rec34["g"]) < 1e-12
        assert abs(rec36["Q_eff"] - rec34["Q_eff"]) < 1e-12
        assert abs(rec36["T_max"] - rec34["T_max"]) < 1e-9

    # At least one single regular monotone branch must be simultaneously
    # conservatively dark (T_max > 1000) AND EHT 2-sigma compatible on its own phi(r)
    joint_pass = [
        bid for bid, rec in s36_branches.items()
        if rec["regular"]
        and rec["monotone_well"]
        and rec["passes_conservative_darkness"]
        and rec["passes_eht_2sigma"]
    ]
    assert len(joint_pass) >= 2, f"Expected >=2 jointly dark + EHT-compatible branches, got {joint_pass}"


def test_step50_matches_step34_branches():
    s34 = _load("step_34_solve_interior.json")
    s50 = _load("step_50_darkness_threshold.json")
    for key, b50 in s50["benchmarks"].items():
        bid = b50["branch_id"]
        assert bid in s34["branches"]
        assert abs(b50["T_max"] - s34["branches"][bid]["T_max"]) < 1e-9
        assert abs(b50["Q_eff"] - s34["branches"][bid]["Q_eff"]) < 1e-12

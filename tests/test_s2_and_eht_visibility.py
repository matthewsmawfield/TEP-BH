import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_step39_scalar_q_eht_visibility_fit():
    d = json.loads((RESULTS / "step_39_eht_visibility_fit.json").read_text())
    assert d["version"] == "v3"

    # Vector cancellation diagnostic recorded and avoided
    assert d["m87_fit"]["vector_cancellation_diagnostic"]["min_qvec_over_mean_q"] < 0.2
    assert d["sgra_fit"]["vector_cancellation_diagnostic"]["min_qvec_over_mean_q"] < 0.5

    # Smooth, non-degenerate joint intervals
    jf = d["joint_fit"]
    sm = jf["smoothness_diagnostic"]
    assert sm["non_degenerate_1sigma_vis"] is True
    assert sm["non_degenerate_1sigma_marg"] is True
    assert sm["max_adjacent_delta_chi2_marg"] < 0.5
    assert jf["sigma1"][1] > jf["sigma1"][0]

    # Operative positive phantom-mass branches consistent within 1-sigma (calib-marginalized)
    bev = jf["branch_evaluations"]
    sz = bev["unstretched_positive_phantom_SZ_eta_0p30"]
    bvp = bev["unstretched_positive_phantom_BVP_phi0_0p5"]
    ret = bev["retired_isotropic_conformal_contraction"]
    assert sz["delta_shadow"] > 0.05
    assert bvp["delta_shadow"] > 0.07
    assert ret["delta_shadow"] < -0.05
    assert sz["in_1sigma_calib_marginalized"] is True
    assert bvp["in_1sigma_calib_marginalized"] is True
    assert ret["delta_chi2_calib_marginalized"] > sz["delta_chi2_calib_marginalized"]


def test_steps44_to_49_coherent_s2_weak_field_gate():
    s44 = json.loads((RESULTS / "step_44_gr_fit.json").read_text())
    s46 = json.loads((RESULTS / "step_46_tep_transfer.json").read_text())
    s48 = json.loads((RESULTS / "step_48_likelihood.json").read_text())
    s49 = json.loads((RESULTS / "step_49_posterior.json").read_text())

    # Full 14-parameter GR baseline with reference-frame drift + transverse Doppler
    assert s44["n_params"] == 14
    assert s44["include_transverse_doppler"] is True
    assert s44["reference_epoch_yr"] == 2009.0
    for key in ("vx0 (arcsec/yr)", "vy0 (arcsec/yr)", "v_rad0 (km/s)"):
        assert key in s44["best_fit"]
    rel = s44["pericentre_relativistic_redshift"]
    assert 95.0 < rel["v_transverse_doppler_peri_kms"] < 115.0
    assert 200.0 < rel["v_total_ordinary_rel_peri_kms"] < 225.0

    # Coherence between step 44, step 46, and step 48
    assert abs(s44["chi2"] - s46["comparison"]["chi2_GR"]) < 1e-6
    assert abs(s46["chi2"] - s48["chi2"]["TEP"]) < 1e-6
    assert abs(s44["chi2"] - s48["chi2"]["GR"]) < 1e-6
    assert s48["n_params"] == {"GR": 14, "TEP": 15}

    # Locked eta = 0.30 passes weak-field consistency gate within 1-sigma
    locked = s46["comparison"]["locked_eta_0p30_equal_params"]
    assert locked["consistent_within_1sigma"] is True
    assert locked["sigma_vs_GR"] < 1.0

    # Injection-recovery validation passes and ablation catches missing transverse Doppler
    val = s46["injection_recovery_validation"]
    assert val["synthetic_gr_eta_0p00"]["passed"] is True
    assert val["synthetic_tep_eta_0p30"]["passed"] is True
    assert val["synthetic_tep_eta_0p50"]["passed"] is True
    assert val["ablation_omitting_transverse_doppler_on_gr"]["fails_null_control_as_expected"] is True

    # Exact profile 95% CL crossing (not clamped at grid boundary)
    prof = s46["comparison"]["profile_likelihood_eta_scan"]
    assert 0.9 < prof["eta_upper_68cl"] < 1.15
    assert 3.3 < prof["eta_upper_95cl"] < 3.7

    # MCMC posterior uses full 15-parameter baseline and agrees with profile likelihood
    assert set(["vx0", "vy0", "v_rad0", "eta_TEP"]).issubset(s49["posterior_stats"].keys())
    assert s49["n_samples"] >= 100000
    assert 0.50 < s49["posterior_stats"]["eta_TEP"]["median"] < 0.95
    assert s49["convergence_r_hat"]["eta_TEP"] < 1.15

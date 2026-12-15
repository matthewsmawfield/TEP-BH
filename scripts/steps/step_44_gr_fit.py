#!/usr/bin/env python3
"""Step 01 (Inference): Reproduce the conventional GR fit to S-star data.

Fits the standard 14-parameter GR point-mass model to the S2 astrometry and
spectroscopy (Gillessen et al. 2017, VizieR J/ApJ/837/30), including:
  - Central mass M_BH and distance R0 (with published R0 prior)
  - 6 orbital elements (a, e, i, omega, Omega, T, t_peri)
  - Full 5-parameter reference-frame nuisance vector required by the data
    provider's ReadMe (x0, y0, vx0, vy0 at reference epoch t_ref = 2009.0,
    and spectroscopic zero-point v_rad0)
  - Complete ordinary 1PN/SR relativistic redshift: gravitational redshift
    z_grav = 1/sqrt(1 - R_s/r) - 1 PLUS special-relativistic transverse-
    Doppler time dilation z_td = v^2 / (2 c^2) from instantaneous 3D speed
    v^2 = GM(2/r - 1/a).

Outputs:
  data/processed/sstar_gr_fit.json
  results/step_44_gr_fit.json
  logs/step_44_gr_fit.log
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.linalg import pinv
from scipy.optimize import least_squares

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "steps"))

from bh_common import (
    ensure_dirs,
    make_step_logger,
    print_status,
    write_json,
    finalize_result,
    PROCESSED_DIR,
    RESULTS_DIR,
)

STEP_ID = "step_44_gr_fit"

# Exact SI constants
G_SI = 6.67430e-11
C_SI = 2.99792458e8
M_SUN_KG = 1.98847e30
AU_M = 1.495978707e11
T_REF_YR = 2009.0  # Reference epoch per Gillessen+ 2017 / Plewa+ 2015 ReadMe

PARAM_NAMES_GR = [
    "M_BH (M_sun)",
    "R0 (pc)",
    "a (arcsec)",
    "e",
    "i (deg)",
    "omega (deg)",
    "Omega (deg)",
    "T (yr)",
    "t_peri (yr)",
    "x0 (arcsec)",
    "y0 (arcsec)",
    "vx0 (arcsec/yr)",
    "vy0 (arcsec/yr)",
    "v_rad0 (km/s)",
]


def gr_orbit_with_precession(params, t_arr, include_transverse_doppler=True, return_r3d=False):
    """Keplerian orbit with 1PN Schwarzschild precession and full ordinary
    relativistic redshift (gravitational + special-relativistic transverse Doppler).

    Roemer light-travel time delay (~4-6 days across the S2 orbit) changes
    radial velocities by < 1.5 km/s away from pericentre and is subdominant to
    the 10-30 km/s VLT 2017 RV uncertainties; both gravitational redshift
    (~109.5 km/s at pericentre) and transverse Doppler (~103.5 km/s at
    pericentre) are included explicitly.
    """
    t_arr = np.asarray(t_arr, dtype=float)
    a = params["a_arcsec"]
    e = params["eccentricity"]
    R0 = params.get("R0_pc", 8320.0)
    M_BH = params.get("M_BH_Msun", 4.297e6)
    T = params["T_orb_yr"]
    t_peri = params["t_peri_yr"]

    a_AU = a * R0
    a_m = a_AU * AU_M
    GM = G_SI * M_BH * M_SUN_KG
    R_s_m = 2.0 * GM / C_SI**2

    # Schwarzschild pericentre precession
    d_omega_per_orbit = 6.0 * np.pi * GM / (C_SI**2 * a_m * (1.0 - e**2))
    d_omega_per_yr = d_omega_per_orbit / T
    omega_0 = np.radians(params["omega_deg"])
    omega_t = omega_0 + d_omega_per_yr * (t_arr - t_peri)

    inc = np.radians(params["inclination_deg"])
    Omega = np.radians(params["Omega_deg"])

    n_motion = 2.0 * np.pi / T
    M_anom = n_motion * (t_arr - t_peri)
    E = M_anom.copy()
    for _ in range(100):
        E = M_anom + e * np.sin(E)

    cos_nu = (np.cos(E) - e) / (1.0 - e * np.cos(E))
    sin_nu = np.sqrt(1.0 - e**2) * np.sin(E) / (1.0 - e * np.cos(E))
    nu = np.arctan2(sin_nu, cos_nu)
    r_arcsec = a * (1.0 - e**2) / (1.0 + e * np.cos(nu))
    r_m = r_arcsec * R0 * AU_M

    x_orb = r_arcsec * np.cos(nu)
    y_orb = r_arcsec * np.sin(nu)
    x_per = x_orb * np.cos(omega_t) - y_orb * np.sin(omega_t)
    y_per = x_orb * np.sin(omega_t) + y_orb * np.cos(omega_t)

    x_sky = x_per * np.cos(Omega) - y_per * np.cos(inc) * np.sin(Omega)
    y_sky = x_per * np.sin(Omega) + y_per * np.cos(inc) * np.cos(Omega)

    # Keplerian radial velocity (exact SI)
    v_K_kms = (np.sqrt(GM / (a_m * (1.0 - e**2))) * np.sin(inc)) / 1000.0
    v_rad = v_K_kms * (np.cos(nu + omega_t) + e * np.cos(omega_t))

    # Ordinary relativistic redshift: gravitational + transverse Doppler
    c_kms = C_SI / 1000.0
    z_grav = 1.0 / np.sqrt(np.maximum(1.0 - R_s_m / r_m, 1e-12)) - 1.0
    v_grav = c_kms * z_grav
    if include_transverse_doppler:
        v2_m2s2 = np.maximum(GM * (2.0 / r_m - 1.0 / a_m), 0.0)
        z_td = v2_m2s2 / (2.0 * C_SI**2)
        v_td = c_kms * z_td
    else:
        v_td = 0.0

    v_rad = v_rad + v_grav + v_td

    if return_r3d:
        r_rs = np.maximum(r_m / R_s_m, 1.0)
        return x_sky, y_sky, v_rad, r_rs
    return x_sky, y_sky, v_rad


def gr_residuals(theta, astrometry, spectroscopy, include_transverse_doppler=True):
    """Compute standardized residuals for the 14-parameter GR baseline.

    theta: [M_BH, R0, a, e, i, omega, Omega, T, t_peri, x0, y0, vx0, vy0, v_rad0]
    """
    params = {
        "M_BH_Msun": theta[0],
        "R0_pc": theta[1],
        "a_arcsec": theta[2],
        "eccentricity": theta[3],
        "inclination_deg": theta[4],
        "omega_deg": theta[5],
        "Omega_deg": theta[6],
        "T_orb_yr": theta[7],
        "t_peri_yr": theta[8],
    }
    x0, y0 = theta[9], theta[10]
    vx0 = theta[11] if len(theta) > 11 else 0.0
    vy0 = theta[12] if len(theta) > 12 else 0.0
    v_rad0 = theta[13] if len(theta) > 13 else 0.0

    if len(astrometry) > 0:
        t_ast = np.array([d["t_yr"] for d in astrometry], dtype=float)
        x_obs = np.array([d["x_arcsec"] for d in astrometry], dtype=float)
        y_obs = np.array([d["y_arcsec"] for d in astrometry], dtype=float)
        sx = np.array([d["sigma_x_arcsec"] for d in astrometry], dtype=float)
        sy = np.array([d["sigma_y_arcsec"] for d in astrometry], dtype=float)

        x_model, y_model, _ = gr_orbit_with_precession(
            params, t_ast, include_transverse_doppler=include_transverse_doppler
        )
        dt = t_ast - T_REF_YR
        res_ast = np.concatenate([
            (x_obs - (x_model + x0 + vx0 * dt)) / sx,
            (y_obs - (y_model + y0 + vy0 * dt)) / sy,
        ])
    else:
        res_ast = np.array([])

    if len(spectroscopy) > 0:
        t_spec = np.array([d["t_yr"] for d in spectroscopy], dtype=float)
        v_obs = np.array([d["v_rad_kms"] for d in spectroscopy], dtype=float)
        sv = np.array([d["sigma_v_kms"] for d in spectroscopy], dtype=float)

        _, _, v_model = gr_orbit_with_precession(
            params, t_spec, include_transverse_doppler=include_transverse_doppler
        )
        res_spec = (v_obs - (v_model + v_rad0)) / sv
    else:
        res_spec = np.array([])

    return np.concatenate([res_ast, res_spec])


def fit_gr_orbit(astrometry, spectroscopy, initial_params, include_transverse_doppler=True):
    """Fit the 14-parameter GR orbit model using scaled TRF least squares."""
    theta0 = np.array([
        initial_params["M_BH_Msun"],
        initial_params["R0_pc"],
        initial_params["a_arcsec"],
        initial_params["eccentricity"],
        initial_params["inclination_deg"],
        initial_params["omega_deg"],
        initial_params["Omega_deg"],
        initial_params["T_orb_yr"],
        initial_params["t_peri_yr"],
        0.0,   # x0 (arcsec at t_ref = 2009.0)
        0.0,   # y0 (arcsec at t_ref = 2009.0)
        0.0,   # vx0 (arcsec/yr)
        0.0,   # vy0 (arcsec/yr)
        0.0,   # v_rad0 (km/s)
    ], dtype=float)

    lower = np.array([1e5, 7000.0, 0.05, 0.0, 0.0, 0.0, 0.0, 5.0, 1990.0,
                      -0.5, -0.5, -0.05, -0.05, -200.0])
    upper = np.array([1e7, 10000.0, 0.5, 0.99, 180.0, 360.0, 360.0, 30.0, 2030.0,
                      0.5, 0.5, 0.05, 0.05, 200.0])
    scales = np.array([1.0e6, 1.0e3, 0.1, 0.1, 100.0, 100.0, 100.0, 10.0, 100.0,
                       1e-3, 1e-3, 1e-4, 1e-4, 10.0])

    R0_prior = initial_params.get("R0_pc", 8320.0)
    sigma_R0 = initial_params.get("R0_err", 60.0)

    def gr_residuals_scaled(theta_s):
        theta = theta_s * scales
        res = gr_residuals(theta, astrometry, spectroscopy,
                           include_transverse_doppler=include_transverse_doppler)
        return np.concatenate([res, [(theta[1] - R0_prior) / sigma_R0]])

    result = least_squares(
        gr_residuals_scaled,
        theta0 / scales,
        bounds=(lower / scales, upper / scales),
        method="trf",
        max_nfev=15000,
    )

    theta_fit = result.x * scales
    try:
        J_s = result.jac
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dof_eff = max(1, len(result.fun) - len(theta0))
            cov_s = pinv(J_s.T @ J_s) * (result.cost * 2.0 / dof_eff)
        cov_phys = cov_s * np.outer(scales, scales)
        perr = np.sqrt(np.maximum(np.diag(cov_phys), 0.0))
    except Exception:
        perr = np.zeros(len(theta0))

    return theta_fit, perr, result


def pericentre_redshift_diagnostics(theta):
    """Compute pericentre gravitational and transverse-Doppler redshift scales."""
    M_BH, R0, a, e = theta[0], theta[1], theta[2], theta[3]
    GM = G_SI * M_BH * M_SUN_KG
    a_m = a * R0 * AU_M
    r_peri_m = a_m * (1.0 - e)
    R_s_m = 2.0 * GM / C_SI**2
    c_kms = C_SI / 1000.0
    v_grav = c_kms * (1.0 / np.sqrt(1.0 - R_s_m / r_peri_m) - 1.0)
    v2_peri = GM * (2.0 / r_peri_m - 1.0 / a_m)
    v_td = c_kms * (v2_peri / (2.0 * C_SI**2))
    return {
        "r_peri_Rs": float(r_peri_m / R_s_m),
        "v_peri_kms": float(np.sqrt(v2_peri) / 1000.0),
        "v_grav_peri_kms": float(v_grav),
        "v_transverse_doppler_peri_kms": float(v_td),
        "v_total_ordinary_rel_peri_kms": float(v_grav + v_td),
    }


def main():
    ensure_dirs()
    logger = make_step_logger(STEP_ID)
    print_status("=" * 70, "TITLE")
    print_status("STEP 01 (INFERENCE): CONVENTIONAL 14-PARAMETER GR FIT", "TITLE")
    print_status("=" * 70, "TITLE")

    astrometry_path = PROCESSED_DIR / "sstar_astrometry.json"
    spectroscopy_path = PROCESSED_DIR / "sstar_spectroscopy.json"
    params_path = PROCESSED_DIR / "sstar_orbital_params.json"
    if not all(p.exists() for p in [astrometry_path, spectroscopy_path, params_path]):
        print_status("ERROR: Data not found. Run step_43_sstar_data.py first.", "ERROR")
        return

    astrometry_data = json.loads(astrometry_path.read_text())
    spectroscopy_data = json.loads(spectroscopy_path.read_text())
    orbital_params = json.loads(params_path.read_text())

    astrometry = astrometry_data["data"]
    spectroscopy = spectroscopy_data["data"]
    s2_params = orbital_params["S2"]
    is_synthetic = astrometry_data.get("is_synthetic", False)

    print_status(f"  Astrometry: {len(astrometry)} points; Spectroscopy: {len(spectroscopy)} points", "INFO")
    print_status(f"  Reference epoch for (x0, y0, vx0, vy0): t_ref = {T_REF_YR:.1f}", "INFO")
    print_status("  Relativistic redshift: gravitational + special-relativistic transverse Doppler v^2/(2c)", "INFO")

    best_fit, perr, result = fit_gr_orbit(astrometry, spectroscopy, s2_params, include_transverse_doppler=True)

    print_status("--- 14-Parameter GR Fit Results ---", "TITLE")
    for name, val, err in zip(PARAM_NAMES_GR, best_fit, perr):
        print_status(f"  {name:20s} = {val:14.6f} ± {err:10.6f}", "INFO")

    residuals = gr_residuals(best_fit, astrometry, spectroscopy, include_transverse_doppler=True)
    chi2 = float(np.sum(residuals**2))
    dof = int(len(residuals) - len(best_fit))
    chi2_red = chi2 / dof if dof > 0 else float("inf")
    rel_diag = pericentre_redshift_diagnostics(best_fit)

    print_status(f"  chi^2 = {chi2:.4f}, dof = {dof}, chi^2/dof = {chi2_red:.4f}", "INFO")
    print_status(
        f"  Pericentre ordinary relativistic redshift: grav = {rel_diag['v_grav_peri_kms']:.2f} km/s, "
        f"TD = {rel_diag['v_transverse_doppler_peri_kms']:.2f} km/s, "
        f"total = {rel_diag['v_total_ordinary_rel_peri_kms']:.2f} km/s",
        "INFO",
    )

    fit_result = {
        "star": "S2",
        "model": "14-parameter GR point mass + Schwarzschild precession + gravitational & transverse-Doppler redshift + reference-frame drift (x0, y0, vx0, vy0, v_rad0)",
        "reference_epoch_yr": T_REF_YR,
        "include_transverse_doppler": True,
        "n_params": len(PARAM_NAMES_GR),
        "is_synthetic_data": is_synthetic,
        "best_fit": {
            name: {"value": float(val), "error": float(err)}
            for name, val, err in zip(PARAM_NAMES_GR, best_fit, perr)
        },
        "pericentre_relativistic_redshift": rel_diag,
        "chi2": chi2,
        "dof": dof,
        "chi2_reduced": float(chi2_red),
        "n_astrometry": len(astrometry),
        "n_spectroscopy": len(spectroscopy),
        "M_BH_GR_Msun": float(best_fit[0]),
        "M_BH_GR_err": float(perr[0]),
        "R0_pc": float(best_fit[1]),
        "R0_err": float(perr[1]),
        "timestamp": datetime.now().isoformat(),
        "status": "success",
    }

    fit_path = PROCESSED_DIR / "sstar_gr_fit.json"
    write_json(fit_path, fit_result)
    result_path = RESULTS_DIR / f"{STEP_ID}.json"
    write_json(result_path, fit_result)
    finalize_result(
        STEP_ID, fit_result,
        "Conventional 14-parameter GR fit to S2 data",
        "14-parameter GR baseline with reference-frame drift and full gravitational + transverse-Doppler redshift",
    )


if __name__ == "__main__":
    main()

"""Tests for ISD bilayer permeability, proteolytic shielding, and 7-compartment oral PK ODE."""

from __future__ import annotations

import numpy as np

from cyclomera.chemistry import build_preset_macrocycle
from cyclomera.conformer_md import (
    MEMBRANE_DIELECTRIC,
    WATER_DIELECTRIC,
    run_chameleonic_replica_exchange,
)
from cyclomera.permeability import (
    BilayerProfileConfig,
    bilayer_diffusivity,
    compute_isd_permeability,
    compute_proteolytic_stability,
    lipid_bilayer_dielectric,
    simulate_oral_pk,
)


def test_bilayer_dielectric_and_diffusivity_symmetry() -> None:
    cfg = BilayerProfileConfig()
    z = np.linspace(-cfg.half_thickness_a, cfg.half_thickness_a, cfg.n_grid)
    eps = lipid_bilayer_dielectric(z, cfg)
    diff = bilayer_diffusivity(z, 950.0, cfg)

    assert np.allclose(eps, eps[::-1], atol=1e-12)
    assert np.allclose(diff, diff[::-1], atol=1e-15)
    assert eps[0] > 70.0 and eps[len(z) // 2] < 3.5
    assert eps[len(z) // 2] >= MEMBRANE_DIELECTRIC - 1e-6
    assert eps[0] <= WATER_DIELECTRIC + 1e-6
    assert np.all(diff > 0.0)


def test_chameleonic_macrocycle_outperforms_linear_control_in_permeability_and_pk() -> None:
    cyc = build_preset_macrocycle("cyclosporine_like")
    lin = build_preset_macrocycle("linear_control")

    ens_c = run_chameleonic_replica_exchange(cyc, n_replicas=3, n_steps=10, sasa_dots=24, seed=7)
    ens_l = run_chameleonic_replica_exchange(lin, n_replicas=3, n_steps=10, sasa_dots=24, seed=7)

    perm_c = compute_isd_permeability(cyc, ens_c)
    perm_l = compute_isd_permeability(lin, ens_l)
    prot_c = compute_proteolytic_stability(cyc)
    prot_l = compute_proteolytic_stability(lin)

    pk_c = simulate_oral_pk(cyc, perm_c, prot_c, dose_mg=50.0)
    pk_l = simulate_oral_pk(lin, perm_l, prot_l, dose_mg=50.0)

    assert perm_c.log10_p_eff > perm_l.log10_p_eff
    assert prot_c.t_half_intestinal_hr > 5.0 * prot_l.t_half_intestinal_hr
    assert pk_c.f_oral_percent > pk_l.f_oral_percent
    assert perm_c.p_app_pampa_cm_s <= perm_c.p_eff_intrinsic_cm_s + 1e-15
    assert perm_c.efflux_ratio >= 1.0


def test_oral_pk_ode_conserves_exact_total_dose_mass() -> None:
    mol = build_preset_macrocycle("kras_stapled")
    ens = run_chameleonic_replica_exchange(mol, n_replicas=2, n_steps=6, sasa_dots=24, seed=19)
    perm = compute_isd_permeability(mol, ens)
    prot = compute_proteolytic_stability(mol)
    pk = simulate_oral_pk(mol, perm, prot, dose_mg=100.0, horizon_hr=24.0)

    assert pk.mass_balance_error_rel < 1e-4
    assert 0.0 <= pk.fa_absorbed <= 1.0
    assert 0.0 <= pk.f_oral_percent <= 100.0
    assert pk.c_max_ng_ml >= 0.0
    assert pk.auc_ng_hr_ml >= 0.0
    assert abs(pk.f_oral_percent - 100.0 * pk.fa_absorbed * pk.fg_gut_escape * pk.fh_hepatic_escape) < 1e-9

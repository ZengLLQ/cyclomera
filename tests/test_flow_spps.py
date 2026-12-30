"""Tests for Flow-SPPS advection-dispersion PDE, macrocyclization loop, RP-HPLC & ESI-MS."""

from __future__ import annotations

import numpy as np

from cyclomera.chemistry import build_preset_macrocycle, compute_stoichiometry_audit
from cyclomera.flow_spps import (
    FlowSppsConfig,
    ergun_pressure_drop_bar,
    simulate_flow_spps_campaign,
    simulate_macrocyclization_dilution_loop,
    simulate_prep_rphplc_purification,
    solve_deprotection_uv301_pde,
    thiele_effectiveness_factor,
)
from cyclomera.ms_analytics import (
    compute_isotopic_envelope,
    deconvolve_crude_lcms_spectrum,
    enumerate_spps_impurity_formulas,
)


def test_thiele_effectiveness_asymptotic_limits() -> None:
    assert abs(thiele_effectiveness_factor(1e-5) - 1.0) < 1e-8
    assert thiele_effectiveness_factor(0.1) > thiele_effectiveness_factor(3.0) > thiele_effectiveness_factor(20.0)
    assert abs(thiele_effectiveness_factor(100.0) - 0.03) < 1e-4


def test_ergun_pressure_drop_scales_with_flow_and_swelling() -> None:
    dp_low = ergun_pressure_drop_bar(3.0, 8.0, 1.0, 75.0, 0.42, 4.5e-4, swelling_factor=1.0)
    dp_high = ergun_pressure_drop_bar(9.0, 8.0, 1.0, 75.0, 0.42, 4.5e-4, swelling_factor=1.0)
    dp_swollen = ergun_pressure_drop_bar(3.0, 8.0, 1.0, 75.0, 0.42, 4.5e-4, swelling_factor=1.8)
    assert dp_high > 2.5 * dp_low
    assert dp_swollen > dp_low


def test_deprotection_pde_conserves_dbf_moles_and_broadens_under_aggregation() -> None:
    cfg = FlowSppsConfig(n_axial_nodes=20)
    _, _, area_clean, fwhm_clean, err_clean = solve_deprotection_uv301_pde(cfg, aggregation_index=0.05, temp_c=75.0)
    _, _, area_agg, fwhm_agg, err_agg = solve_deprotection_uv301_pde(cfg, aggregation_index=1.6, temp_c=75.0)

    assert err_clean < 0.02
    assert err_agg < 0.02
    assert area_clean > 0.0 and area_agg > 0.0
    assert fwhm_agg > fwhm_clean


def test_high_dilution_suppresses_dimerization_and_conserves_monomer() -> None:
    mol = build_preset_macrocycle("cyclosporine_like")
    res_conc = simulate_macrocyclization_dilution_loop(mol, feed_mmol=0.5, loop_volume_l=0.04, feed_duration_min=5.0)
    res_dil = simulate_macrocyclization_dilution_loop(mol, feed_mmol=0.5, loop_volume_l=0.80, feed_duration_min=60.0)

    assert res_conc.mass_balance_rel_err < 1e-3
    assert res_dil.mass_balance_rel_err < 1e-3
    assert res_dil.selectivity_ratio > res_conc.selectivity_ratio
    assert res_dil.dimer_impurity_frac < res_conc.dimer_impurity_frac


def test_prep_rphplc_meets_purity_spec_and_conserves_mass() -> None:
    hp = simulate_prep_rphplc_purification(
        target_load_mg=150.0,
        deletion_load_mg=22.0,
        epimer_load_mg=10.0,
        hydrophobicity_index=3.2,
        purity_spec=0.98,
    )
    assert hp.chromatography_mass_balance_rel_err < 1e-3
    assert hp.purified_purity_frac >= 0.98
    assert 0.35 < hp.purified_recovery_frac <= 1.0
    assert hp.cut_start_min < hp.cut_end_min


def test_full_flow_spps_campaign_invariants_and_nbp_solvent() -> None:
    mol = build_preset_macrocycle("kras_stapled")
    camp_dmf = simulate_flow_spps_campaign(mol, cfg=FlowSppsConfig(reactor_temp_c=75.0, solvent="DMF"))
    camp_nbp = simulate_flow_spps_campaign(mol, cfg=FlowSppsConfig(reactor_temp_c=75.0, solvent="NBP"))

    assert len(camp_dmf.cycle_telemetry) == mol.length
    crude_sum = (
        camp_dmf.crude_target_purity
        + camp_dmf.crude_deletion_frac
        + camp_dmf.crude_epimer_frac
        + camp_dmf.crude_aspartimide_frac
    )
    assert abs(crude_sum - 1.0) < 1e-9
    # NBP has higher viscosity than DMF -> higher reactor pressure drop
    assert camp_nbp.max_pressure_bar > camp_dmf.max_pressure_bar
    assert camp_dmf.isolated_pure_api_mg > 0.0
    assert camp_dmf.prep_hplc.purified_purity_frac >= 0.975


def test_esi_ms_isotopic_envelope_and_nnls_impurity_deconvolution() -> None:
    mol = build_preset_macrocycle("cyclosporine_like")
    audit = compute_stoichiometry_audit(mol)
    env1 = compute_isotopic_envelope(audit.product_formula, charge=1, max_peaks=8)
    env2 = compute_isotopic_envelope(audit.product_formula, charge=2, max_peaks=8)

    assert abs(float(np.sum(env1.intensities)) - 1.0) < 1e-9
    assert abs(env2.mz_peaks[1] - env2.mz_peaks[0] - 0.501677) < 1e-3
    assert len(enumerate_spps_impurity_formulas(mol)) >= 4

    deconv = deconvolve_crude_lcms_spectrum(
        mol,
        {"Target_Cyclic": 0.78, "Uncyclized_Linear": 0.10, "Cyclic_Dimer": 0.08, "Oxidation_+O": 0.04},
        noise_sigma=0.001,
        seed=5,
    )
    assert deconv.cos_similarity > 0.995
    assert deconv.l1_fraction_error < 0.06

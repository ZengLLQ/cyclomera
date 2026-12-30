"""Tests for PAT multivariate PCA SPC, 21 CFR Part 11 Merkle EBR, DSCSA & Arrhenius stability."""

from __future__ import annotations

import numpy as np
import pytest

from cyclomera.chemistry import build_preset_macrocycle
from cyclomera.flow_spps import simulate_flow_spps_campaign
from cyclomera.pat_gmp import (
    ElectronicBatchRecord,
    compute_mean_kinetic_temperature_c,
    evaluate_arrhenius_stability,
    evaluate_pat_spc,
    execute_gmp_batch_release,
    fit_pat_pca_model,
    generate_dscsa_sgtin,
    verify_gtin14,
)
from cyclomera.plc_control import verify_plc_safety_interlocks


def test_pat_pca_model_flags_extreme_excursion_and_accepts_nominal() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, size=(50, 5))
    model = fit_pat_pca_model(ref, ("f1", "f2", "f3", "f4", "f5"), n_components=3, alpha=0.01)
    assert model.t2_ucl_99 > 0.0
    assert model.q_ucl_99 > 0.0

    # Nominal point near mean should lie cleanly inside UCL
    z_ok = (np.zeros(5) - model.mean_vec) / model.std_vec
    s_ok = z_ok @ model.loadings
    t2_ok = float(np.sum((s_ok ** 2) / model.eigenvalues))
    assert t2_ok < model.t2_ucl_99

    # Severe 8-sigma anomaly must trigger T^2 alarm
    z_bad = (np.full(5, 8.0) - model.mean_vec) / model.std_vec
    s_bad = z_bad @ model.loadings
    t2_bad = float(np.sum((s_bad ** 2) / model.eigenvalues))
    assert t2_bad > model.t2_ucl_99


def test_21cfr11_ebr_detects_single_character_payload_tampering() -> None:
    ebr = ElectronicBatchRecord(batch_id="LOT-TEST-01", product_name="CyclosporineLike-11")
    ebr.append_event("2026-12-30T08:00:00Z", "DISPENSE", "OP1", "Weighed resin", {"mass_g": 0.50})
    ebr.append_event("2026-12-30T09:00:00Z", "PURIFY", "OP2", "HPLC heart-cut", {"purity": 0.991})
    root = ebr.merkle_root()
    ok, _ = ebr.verify_integrity(expected_merkle_root=root)
    assert ok

    # Mutate payload silently in-place without updating hashes -> tamper must be caught!
    ebr._entries[1].payload["purity"] = 0.999  # type: ignore[index]
    ok_after, msg_after = ebr.verify_integrity(expected_merkle_root=root)
    assert not ok_after
    assert "tamper" in msg_after.lower()


def test_dscsa_gs1_gtin14_check_digit_validation() -> None:
    gtin, sgtin = generate_dscsa_sgtin("0369812", "10452", "SN0001")
    assert len(gtin) == 14
    assert verify_gtin14(gtin)
    assert sgtin.startswith("urn:epc:id:sgtin:")
    # Corrupt last check digit -> must fail validation
    bad_last = str((int(gtin[-1]) + 1) % 10)
    assert not verify_gtin14(gtin[:-1] + bad_last)


def test_haynes_mkt_jensen_inequality_and_arrhenius_shelf_life() -> None:
    # By convexity of exp(-Ea/(R*T)), MKT of variable temperatures strictly exceeds arithmetic mean
    temps = [5.0, 5.0, 5.0, 30.0, 5.0, 5.0]
    mkt = compute_mean_kinetic_temperature_c(temps)
    assert mkt > float(np.mean(temps))
    assert abs(compute_mean_kinetic_temperature_c([25.0, 25.0, 25.0]) - 25.0) < 1e-6

    # Unstable Asn/Met/Cys-rich sequence vs N-methylated cyclosporine-like macrocycle
    cyc = build_preset_macrocycle("cyclosporine_like")
    mdm2 = build_preset_macrocycle("mdm2_disulfide")
    st_cyc = evaluate_arrhenius_stability(cyc)
    st_mdm = evaluate_arrhenius_stability(mdm2)
    assert st_cyc.shelf_life_t90_months > st_mdm.shelf_life_t90_months
    assert st_cyc.potency_12m_pct > st_cyc.potency_24m_pct > 0.0


def test_integrated_gmp_release_package_approval() -> None:
    mol = build_preset_macrocycle("cyclosporine_like")
    camp = simulate_flow_spps_campaign(mol)
    pat = evaluate_pat_spc(camp)
    assert len(pat.diagnostics) == mol.length
    plc_audit = verify_plc_safety_interlocks()
    pkg = execute_gmp_batch_release(mol, camp, plc_audit, batch_id="CYC-QA-99")
    assert pkg.ebr_verified
    assert pkg.gtin_valid
    assert pkg.lot_release_approved
    with pytest.raises(ValueError):
        compute_mean_kinetic_temperature_c([])

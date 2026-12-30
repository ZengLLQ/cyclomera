"""Tests for soft-core LJ analytical gradients, Shrake-Rupley SASA, and PT-REMC chameleonicity."""

from __future__ import annotations

import numpy as np

from cyclomera.chemistry import build_preset_macrocycle
from cyclomera.conformer_md import (
    MEMBRANE_DIELECTRIC,
    WATER_DIELECTRIC,
    compute_shrake_rupley_sasa,
    evaluate_conformer_energy,
    evaluate_solvation_free_energy,
    fibonacci_sphere_points,
    run_chameleonic_replica_exchange,
    softcore_lj_energy_and_gradient,
)
from cyclomera.kinematics import generate_closed_conformer


def test_softcore_lj_analytical_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(99)
    pos = rng.uniform(-2.8, 2.8, size=(8, 3))
    rad = rng.uniform(1.3, 2.0, size=8)
    e0, grad_ana = softcore_lj_energy_and_gradient(pos, rad, eps_kcal=0.18, soft_alpha=0.45)
    assert np.isfinite(e0)

    eps = 1e-6
    grad_num = np.zeros_like(grad_ana)
    for i in range(pos.shape[0]):
        for d in range(3):
            p_plus = pos.copy()
            p_minus = pos.copy()
            p_plus[i, d] += eps
            p_minus[i, d] -= eps
            ep, _ = softcore_lj_energy_and_gradient(p_plus, rad, eps_kcal=0.18, soft_alpha=0.45)
            em, _ = softcore_lj_energy_and_gradient(p_minus, rad, eps_kcal=0.18, soft_alpha=0.45)
            grad_num[i, d] = (ep - em) / (2.0 * eps)

    max_err = float(np.max(np.abs(grad_ana - grad_num)))
    assert max_err < 1e-6


def test_fibonacci_sphere_unit_norm_and_sasa_positivity() -> None:
    pts = fibonacci_sphere_points(64)
    norms = np.linalg.norm(pts, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-12)

    mol = build_preset_macrocycle("cyclosporine_like")
    conf = generate_closed_conformer(mol, np.random.default_rng(5), max_restarts=6)
    sasa = compute_shrake_rupley_sasa(mol, conf.coords, n_dots=48)
    assert sasa.total_sasa_a2 > 300.0
    assert abs((sasa.polar_sasa_a2 + sasa.apolar_sasa_a2) - sasa.total_sasa_a2) < 1e-9
    assert sasa.polar_sasa_a2 > 0.0 and sasa.apolar_sasa_a2 > 0.0


def test_dielectric_solvation_penalizes_polar_exposure_in_membrane() -> None:
    mol = build_preset_macrocycle("linear_control")
    conf = generate_closed_conformer(mol, np.random.default_rng(12), max_restarts=4)
    sasa = compute_shrake_rupley_sasa(mol, conf.coords, n_dots=32)
    g_w = evaluate_solvation_free_energy(sasa, WATER_DIELECTRIC)
    g_m = evaluate_solvation_free_energy(sasa, MEMBRANE_DIELECTRIC)
    # Polar linear peptide prefers water solvation over apolar membrane core
    assert g_w < g_m

    e_w = evaluate_conformer_energy(mol, conf, dielectric=WATER_DIELECTRIC, cached_sasa=sasa)
    e_m = evaluate_conformer_energy(mol, conf, dielectric=MEMBRANE_DIELECTRIC, cached_sasa=sasa)
    assert np.isfinite(e_w.total_kcal) and np.isfinite(e_m.total_kcal)


def test_replica_exchange_chameleonic_ensemble_statistics() -> None:
    mol = build_preset_macrocycle("cyclosporine_like")
    ens = run_chameleonic_replica_exchange(mol, n_replicas=3, n_steps=12, sasa_dots=28, seed=42)
    assert len(ens.water_ensemble) >= 12
    assert len(ens.membrane_ensemble) >= 12
    assert ens.mean_psa_water_a2 > 0.0
    assert ens.mean_psa_membrane_a2 > 0.0
    # Membrane Boltzmann weighting must favor lower or equal exposed polar surface area
    assert ens.mean_psa_membrane_a2 <= ens.mean_psa_water_a2 + 1e-6
    assert ens.water_conformational_entropy_kcal_k >= 0.0
    assert 0.0 <= ens.pt_swap_acceptance_rate <= 1.0

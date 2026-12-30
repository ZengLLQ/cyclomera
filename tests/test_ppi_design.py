"""Tests for PPI hot-spot docking, pre-organization entropy, and 4-objective NSGA-II design."""

from __future__ import annotations

import numpy as np
import pytest

from cyclomera.chemistry import build_preset_macrocycle
from cyclomera.kinematics import generate_closed_conformer
from cyclomera.ppi_design import (
    _fast_non_dominated_sort,
    build_ppi_target,
    compute_preorganization_entropy_penalty,
    dock_macrocycle_to_ppi,
    run_nsga2_macrocycle_design,
)


@pytest.mark.parametrize("target_id", ["kras_sos1", "mdm2_p53", "pcsk9_ldlr"])
def test_ppi_docking_returns_valid_thermodynamics(target_id: str) -> None:
    target = build_ppi_target(target_id)
    mol = build_preset_macrocycle("kras_stapled")
    conf = generate_closed_conformer(mol, np.random.default_rng(14), max_restarts=6)
    pose = dock_macrocycle_to_ppi(mol, conf, target, n_orientations=12)

    assert pose.delta_g_bind_kcal < 0.0
    assert pose.kd_nm > 0.0
    assert pose.buried_surface_area_a2 > 0.0
    assert pose.preorganization_entropy_kcal < pose.linear_reference_entropy_kcal
    # Rotation matrix must be proper orthogonal SO(3)
    assert np.allclose(pose.rotation_matrix.T @ pose.rotation_matrix, np.eye(3), atol=1e-6)
    assert abs(float(np.linalg.det(pose.rotation_matrix)) - 1.0) < 1e-6


def test_stapled_macrocycle_has_lower_entropy_penalty_than_linear() -> None:
    stapled = build_preset_macrocycle("kras_stapled")
    linear = build_preset_macrocycle("linear_control")
    ent_st, ref_st = compute_preorganization_entropy_penalty(stapled)
    ent_lin, ref_lin = compute_preorganization_entropy_penalty(linear)
    assert ent_st < ref_st
    assert abs(ent_lin - ref_lin) < 1e-12
    assert ent_st < ent_lin


def test_fast_non_dominated_sort_exactness() -> None:
    pts = np.array([
        [1.0, 4.0],
        [2.0, 2.0],
        [4.0, 1.0],
        [3.0, 3.0],  # Dominated by [2.0, 2.0]
        [5.0, 5.0],  # Dominated by all
    ])
    fronts = _fast_non_dominated_sort(pts)
    assert sorted(fronts[0]) == [0, 1, 2]
    assert fronts[1] == [3]
    assert fronts[2] == [4]


def test_nsga2_design_produces_non_dominated_pareto_front() -> None:
    res = run_nsga2_macrocycle_design(
        target_id="mdm2_p53",
        ring_length=8,
        population_size=10,
        generations=4,
        seed=29,
    )
    assert len(res.pareto_front) >= 1
    assert len(res.all_final_population) == 10
    assert len(res.hypervolume_proxy_history) == 4
    assert res.best_balanced in res.pareto_front

    # Verify strict non-dominance among all reported Pareto front members
    front_objs = np.array([c.objectives for c in res.pareto_front], dtype=float)
    for i in range(len(res.pareto_front)):
        for j in range(len(res.pareto_front)):
            if i == j:
                continue
            assert not (np.all(front_objs[j] <= front_objs[i]) and np.any(front_objs[j] < front_objs[i]))

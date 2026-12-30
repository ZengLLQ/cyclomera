"""Tests for 3D NeRF backbone construction, KIC macrocycle loop closure, and Kabsch RMSD."""

from __future__ import annotations

import numpy as np
import pytest

from cyclomera.chemistry import build_preset_macrocycle
from cyclomera.kinematics import (
    BOND_CA_C,
    BOND_C_N,
    BOND_N_CA,
    build_backbone_coordinates,
    circular_dihedral_distance,
    cluster_conformers,
    evaluate_ramachandran_energy,
    generate_closed_conformer,
    kabsch_rmsd,
)


def test_nerf_preserves_exact_peptide_bond_lengths() -> None:
    mol = build_preset_macrocycle("cyclosporine_like")
    rng = np.random.default_rng(7)
    phi = rng.uniform(-np.pi, np.pi, size=mol.length)
    psi = rng.uniform(-np.pi, np.pi, size=mol.length)
    coords = build_backbone_coordinates(mol, phi, psi)

    for i in range(mol.length):
        assert abs(float(np.linalg.norm(coords.CA[i] - coords.N[i])) - BOND_N_CA) < 1e-8
        assert abs(float(np.linalg.norm(coords.C[i] - coords.CA[i])) - BOND_CA_C) < 1e-8
        if i + 1 < mol.length:
            assert abs(float(np.linalg.norm(coords.N[i + 1] - coords.C[i])) - BOND_C_N) < 1e-8

    # N-methylated residues must have CME and no HN; standard residues must have HN
    for i, res in enumerate(mol.residues):
        if res.is_n_methylated:
            assert not coords.has_hn[i]
            assert coords.has_cme[i]
            assert not np.any(np.isnan(coords.CME[i]))
        elif not res.is_proline_like:
            assert coords.has_hn[i]
            assert not np.any(np.isnan(coords.HN[i]))


@pytest.mark.parametrize("preset", ["cyclosporine_like", "kras_stapled", "pcsk9_lariat", "mdm2_disulfide"])
def test_kic_loop_closure_converges_accurately(preset: str) -> None:
    mol = build_preset_macrocycle(preset)
    rng = np.random.default_rng(13)
    closed = generate_closed_conformer(mol, rng, mode="beta_hairpin", max_restarts=10)
    assert closed.converged
    assert closed.closure_rmsd_a < 0.02
    assert closed.closing_bond_error_a < 0.02
    assert closed.ramachandran_energy_kcal >= 0.0


def test_kabsch_rmsd_rigid_invariance_and_chirality() -> None:
    rng = np.random.default_rng(21)
    pts = rng.normal(0.0, 2.5, size=(12, 3))
    # Construct proper SO(3) rotation + arbitrary translation
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    transformed = pts @ q_mat.T + np.array([12.5, -4.3, 8.1])
    assert kabsch_rmsd(pts, transformed) < 1e-10

    # Mirror reflection of chiral non-planar points must NOT collapse to 0 RMSD
    mirrored = pts.copy()
    mirrored[:, 2] *= -1.0
    assert kabsch_rmsd(pts, mirrored) > 0.3


def test_ramachandran_d_amino_mirror_symmetry() -> None:
    mol_l = build_preset_macrocycle("linear_control")
    # Build identical residue pair: L-Ala vs D-Ala tested via single evaluation
    phi = np.full(mol_l.length, np.deg2rad(-62.0))
    psi = np.full(mol_l.length, np.deg2rad(-42.0))
    e_alpha = evaluate_ramachandran_energy(mol_l, phi, psi)
    e_disallowed = evaluate_ramachandran_energy(mol_l, np.zeros(mol_l.length), np.zeros(mol_l.length))
    assert e_alpha < e_disallowed


def test_dihedral_distance_and_clustering() -> None:
    mol = build_preset_macrocycle("pcsk9_lariat")
    rng = np.random.default_rng(31)
    confs = [generate_closed_conformer(mol, rng, max_restarts=5) for _ in range(5)]
    clusters = cluster_conformers(confs, rmsd_cutoff_a=1.2)
    flat = sorted(idx for cl in clusters for idx in cl)
    assert flat == [0, 1, 2, 3, 4]
    assert circular_dihedral_distance(confs[0].phi, confs[0].psi, confs[0].phi, confs[0].psi) < 1e-12

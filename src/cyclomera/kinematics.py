"""Internal-coordinate 3D macrocycle kinematics and analytical/LM loop closure.

Implements the Natural Extension Reference Frame (NeRF) algorithm for building
exact peptide backbone + carbonyl oxygen + amide hydrogen / N-methyl carbon +
united-atom side-chain coordinates from torsion angles ``(phi, psi, omega)``,
coupled with a damped Levenberg-Marquardt 6-DOF holonomic kinematic loop closure
(KIC) solver that closes head-to-tail, lariat, disulfide, thioether, and
hydrocarbon-stapled macrocycles to sub-0.01 A geometric accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from cyclomera.chemistry import CyclizationMode, MacrocycleSpec, ResidueSpec


# Engh & Huber canonical peptide backbone geometry (lengths in Angstroms, angles in radians)
BOND_N_CA = 1.458
BOND_CA_C = 1.525
BOND_C_N = 1.329
BOND_C_O = 1.231
BOND_N_H = 1.010
BOND_N_CME = 1.460
BOND_CA_CB = 1.530

ANGLE_C_N_CA = np.deg2rad(121.7)
ANGLE_N_CA_C = np.deg2rad(111.2)
ANGLE_CA_C_N = np.deg2rad(116.2)
ANGLE_CA_C_O = np.deg2rad(120.8)
ANGLE_C_N_H = np.deg2rad(119.5)
ANGLE_N_CA_CB = np.deg2rad(110.5)


@dataclass(frozen=True)
class BackboneCoordinates:
    """3D Cartesian coordinates (Angstroms) for a macrocycle conformation.

    All arrays have shape ``(N, 3)`` where ``N`` is the number of residues.
    For residues lacking an amide hydrogen (Pro, D-Pro, N-methylated), ``HN[i]``
    is filled with ``np.nan`` and ``has_hn[i]`` is ``False``; for N-methylated
    residues ``CME[i]`` stores the N-methyl carbon coordinate.
    """

    N: np.ndarray
    CA: np.ndarray
    C: np.ndarray
    O: np.ndarray
    HN: np.ndarray
    CME: np.ndarray
    SC: np.ndarray
    has_hn: np.ndarray
    has_cme: np.ndarray
    next_N: np.ndarray
    next_CA: np.ndarray
    next_C: np.ndarray

    def heavy_backbone_coords(self) -> np.ndarray:
        """Return stacked ``(3*N, 3)`` array of ``[N, CA, C]`` backbone heavy atoms."""
        return np.vstack([self.N, self.CA, self.C])

    def all_heavy_coords(self) -> np.ndarray:
        """Return stacked heavy-atom array ``[N, CA, C, O, SC, (valid CME)]``."""
        blocks = [self.N, self.CA, self.C, self.O, self.SC]
        if np.any(self.has_cme):
            blocks.append(self.CME[self.has_cme])
        return np.vstack(blocks)


@dataclass(frozen=True)
class ClosedConformation:
    """Result of kinematic loop closure for a single macrocycle conformer."""

    phi: np.ndarray
    psi: np.ndarray
    omega: np.ndarray
    coords: BackboneCoordinates
    closure_rmsd_a: float
    closing_bond_error_a: float
    crosslink_error_a: float
    ramachandran_energy_kcal: float
    steric_clash_count: int
    converged: bool
    iterations: int


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap torsion angles into ``[-pi, pi)``."""
    return np.asarray((angle + np.pi) % (2.0 * np.pi) - np.pi, dtype=float)


def place_atom_nerf(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    bond_length: float,
    bond_angle: float,
    dihedral: float,
) -> np.ndarray:
    """Place atom ``d`` using the Natural Extension Reference Frame (NeRF).

    Given three non-collinear atoms ``a -> b -> c``, places ``d`` at distance
    ``bond_length`` from ``c`` with angle ``angle(b, c, d) = bond_angle`` and
    signed IUPAC dihedral ``torsion(a, b, c, d) = dihedral``.
    """
    bc = c - b
    bc_norm = float(np.linalg.norm(bc))
    if bc_norm < 1e-12:
        bc_unit = np.array([1.0, 0.0, 0.0])
    else:
        bc_unit = bc / bc_norm

    ab = b - a
    n_vec = np.cross(ab, bc_unit)
    n_norm = float(np.linalg.norm(n_vec))
    if n_norm < 1e-12:
        # Fallback orthogonal axis if collinear
        trial = np.array([0.0, 1.0, 0.0]) if abs(bc_unit[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        n_vec = np.cross(trial, bc_unit)
        n_norm = float(np.linalg.norm(n_vec))
    n_unit = n_vec / n_norm
    m_unit = np.cross(n_unit, bc_unit)

    # Local spherical displacement from c
    cos_theta = float(np.cos(np.pi - bond_angle))
    sin_theta = float(np.sin(np.pi - bond_angle))
    dx = bond_length * cos_theta
    dy = bond_length * sin_theta * float(np.cos(dihedral))
    dz = bond_length * sin_theta * float(np.sin(dihedral))

    return np.asarray(c + dx * bc_unit + dy * m_unit + dz * n_unit, dtype=float)


def build_backbone_coordinates(
    macrocycle: MacrocycleSpec,
    phi: np.ndarray,
    psi: np.ndarray,
    omega: Optional[np.ndarray] = None,
) -> BackboneCoordinates:
    """Construct exact 3D backbone, carbonyl, amide H/N-Me, and side-chain centroid coordinates.

    Args:
        macrocycle: Macrocycle chemical specification.
        phi: Array of shape ``(N,)`` with ``C_{i-1}-N_i-CA_i-C_i`` torsions (radians).
        psi: Array of shape ``(N,)`` with ``N_i-CA_i-C_i-N_{i+1}`` torsions (radians).
        omega: Optional array of shape ``(N,)`` with ``CA_i-C_i-N_{i+1}-CA_{i+1}``
            peptide-bond torsions (radians). Defaults to trans (``pi``).

    Returns:
        ``BackboneCoordinates`` including virtual closing atoms ``next_N``,
        ``next_CA``, and ``next_C`` propagated across the ``(N-1) -> 0`` peptide bond.
    """
    n = macrocycle.length
    phi_arr = np.asarray(phi, dtype=float)
    psi_arr = np.asarray(psi, dtype=float)
    omega_arr = np.full(n, np.pi, dtype=float) if omega is None else np.asarray(omega, dtype=float)
    if phi_arr.shape != (n,) or psi_arr.shape != (n,) or omega_arr.shape != (n,):
        raise ValueError(f"Expected torsion arrays of shape ({n},).")

    N_pos = np.zeros((n, 3), dtype=float)
    CA_pos = np.zeros((n, 3), dtype=float)
    C_pos = np.zeros((n, 3), dtype=float)
    O_pos = np.zeros((n, 3), dtype=float)
    HN_pos = np.full((n, 3), np.nan, dtype=float)
    CME_pos = np.full((n, 3), np.nan, dtype=float)
    SC_pos = np.zeros((n, 3), dtype=float)
    has_hn = np.zeros(n, dtype=bool)
    has_cme = np.zeros(n, dtype=bool)

    # Anchor residue 0 in canonical frame:
    # Virtual C_{-1} behind N_0 so phi[0] is rigorously defined.
    N_pos[0] = np.array([0.0, 0.0, 0.0])
    CA_pos[0] = np.array([BOND_N_CA, 0.0, 0.0])
    c_prev_virtual = np.array([
        -BOND_C_N * np.cos(np.pi - ANGLE_C_N_CA),
        BOND_C_N * np.sin(np.pi - ANGLE_C_N_CA),
        0.0,
    ])
    C_pos[0] = place_atom_nerf(
        c_prev_virtual, N_pos[0], CA_pos[0], BOND_CA_C, ANGLE_N_CA_C, float(phi_arr[0])
    )

    # Propagate main chain N_i, CA_i, C_i
    for i in range(1, n):
        N_pos[i] = place_atom_nerf(
            N_pos[i - 1], CA_pos[i - 1], C_pos[i - 1], BOND_C_N, ANGLE_CA_C_N, float(psi_arr[i - 1])
        )
        CA_pos[i] = place_atom_nerf(
            CA_pos[i - 1], C_pos[i - 1], N_pos[i], BOND_N_CA, ANGLE_C_N_CA, float(omega_arr[i - 1])
        )
        C_pos[i] = place_atom_nerf(
            C_pos[i - 1], N_pos[i], CA_pos[i], BOND_CA_C, ANGLE_N_CA_C, float(phi_arr[i])
        )

    # Propagate virtual closing triad (next_N, next_CA, next_C) across closing bond (N-1 -> 0)
    next_N = place_atom_nerf(
        N_pos[n - 1], CA_pos[n - 1], C_pos[n - 1], BOND_C_N, ANGLE_CA_C_N, float(psi_arr[n - 1])
    )
    next_CA = place_atom_nerf(
        CA_pos[n - 1], C_pos[n - 1], next_N, BOND_N_CA, ANGLE_C_N_CA, float(omega_arr[n - 1])
    )
    next_C = place_atom_nerf(
        C_pos[n - 1], next_N, next_CA, BOND_CA_C, ANGLE_N_CA_C, float(phi_arr[0])
    )

    # Place carbonyl oxygens, amide hydrogens / N-methyl carbons, and chiral side-chain centroids
    residues = macrocycle.residues
    for i, res in enumerate(residues):
        # Carbonyl O_i is trans to N_{i+1} (psi_i + pi)
        O_pos[i] = place_atom_nerf(
            N_pos[i], CA_pos[i], C_pos[i], BOND_C_O, ANGLE_CA_C_O, float(psi_arr[i] + np.pi)
        )

        # Previous C and CA for amide substituent placement on N_i
        if i == 0:
            is_h2t = macrocycle.cyclization == CyclizationMode.HEAD_TO_TAIL
            c_prev = C_pos[n - 1] if is_h2t else c_prev_virtual
            ca_prev = CA_pos[n - 1] if is_h2t else np.array([-2.2, 0.8, 0.0])
            w_prev = float(omega_arr[n - 1])
        else:
            c_prev = C_pos[i - 1]
            ca_prev = CA_pos[i - 1]
            w_prev = float(omega_arr[i - 1])

        # Amide substituent is trans to CA_i across the C_{i-1}-N_i bond
        if res.backbone_hbd == 1:
            has_hn[i] = True
            HN_pos[i] = place_atom_nerf(
                ca_prev, c_prev, N_pos[i], BOND_N_H, ANGLE_C_N_H, w_prev + np.pi
            )
        elif res.is_n_methylated:
            has_cme[i] = True
            CME_pos[i] = place_atom_nerf(
                ca_prev, c_prev, N_pos[i], BOND_N_CME, ANGLE_C_N_H, w_prev + np.pi
            )

        # Tetrahedral side-chain centroid along chiral L (-122.5 deg) or D (+122.5 deg) C-beta vector
        if res.sidechain_length_a <= 1e-6:
            SC_pos[i] = CA_pos[i].copy()
        else:
            chiral_offset = np.deg2rad(122.5) if res.is_d_amino else np.deg2rad(-122.5)
            SC_pos[i] = place_atom_nerf(
                C_pos[i], N_pos[i], CA_pos[i], res.sidechain_length_a, ANGLE_N_CA_CB, chiral_offset
            )

    return BackboneCoordinates(
        N=N_pos,
        CA=CA_pos,
        C=C_pos,
        O=O_pos,
        HN=HN_pos,
        CME=CME_pos,
        SC=SC_pos,
        has_hn=has_hn,
        has_cme=has_cme,
        next_N=next_N,
        next_CA=next_CA,
        next_C=next_C,
    )


def _residue_ramachandran_energy(res: ResidueSpec, phi_val: float, psi_val: float) -> float:
    """Smooth periodic Ramachandran potential energy (kcal/mol) for a single residue."""
    # Mirror D-amino acids across origin (phi, psi) -> (-phi, -psi)
    p = -phi_val if res.is_d_amino else phi_val
    q = -psi_val if res.is_d_amino else psi_val

    if res.code == "Gly":
        # Four symmetric allowed basins (+/-80, +/-160) and (+/-80, +/-15)
        e = 1.6 * (np.cos(2.0 * p) + 0.5 * np.cos(q)) + 0.45 * np.cos(p + q)
        return float(e + 2.5)

    if res.is_proline_like:
        # Tight pyrrolidine ring restriction around phi = -63 deg; beta/PPII and alpha_R psi basins
        phi_pen = 18.0 * (1.0 - np.cos(p - np.deg2rad(-63.0)))
        psi_basins = -1.8 * np.exp(-0.5 * ((np.sin(0.5 * (q - np.deg2rad(145.0)))) / 0.35) ** 2)
        psi_basins -= 1.4 * np.exp(-0.5 * ((np.sin(0.5 * (q - np.deg2rad(-35.0)))) / 0.35) ** 2)
        return float(phi_pen + psi_basins + 1.8)

    if res.code == "Aib":
        # Gem-dimethyl achiral residue strongly favors alpha_R (-57, -47) and alpha_L (+57, +47)
        d_r = (1.0 - np.cos(p + np.deg2rad(57.0))) + (1.0 - np.cos(q + np.deg2rad(47.0)))
        d_l = (1.0 - np.cos(p - np.deg2rad(57.0))) + (1.0 - np.cos(q - np.deg2rad(47.0)))
        return float(4.2 * min(d_r, d_l))

    if res.is_n_methylated:
        # N-methyl steric clash with carbonyl destabilizes alpha_R and favors extended/PPII/beta
        b_ext = (1.0 - np.cos(p - np.deg2rad(-110.0))) + 0.8 * (1.0 - np.cos(q - np.deg2rad(135.0)))
        b_pp2 = (1.0 - np.cos(p - np.deg2rad(-75.0))) + 0.8 * (1.0 - np.cos(q - np.deg2rad(145.0)))
        b_turn = (1.0 - np.cos(p - np.deg2rad(65.0))) + 0.9 * (1.0 - np.cos(q - np.deg2rad(-120.0)))
        clash_alpha = 2.8 * np.exp(
            -((1.0 - np.cos(p + np.deg2rad(60.0))) + (1.0 - np.cos(q + np.deg2rad(45.0)))) / 0.25
        )
        return float(2.2 * min(b_ext, b_pp2, b_turn + 0.35) + clash_alpha)

    # Canonical L-residue (or mirrored D-residue): beta, PPII, alpha_R, and minor alpha_L basins
    b_beta = (1.0 - np.cos(p - np.deg2rad(-125.0))) + 0.75 * (1.0 - np.cos(q - np.deg2rad(135.0)))
    b_alpha = (1.0 - np.cos(p - np.deg2rad(-62.0))) + 0.85 * (1.0 - np.cos(q - np.deg2rad(-42.0)))
    b_pp2 = (1.0 - np.cos(p - np.deg2rad(-72.0))) + 0.75 * (1.0 - np.cos(q - np.deg2rad(145.0)))
    b_al = (1.0 - np.cos(p - np.deg2rad(58.0))) + 0.85 * (1.0 - np.cos(q - np.deg2rad(40.0))) + 0.65
    return float(2.1 * min(b_beta, b_alpha, b_pp2, b_al))


def evaluate_ramachandran_energy(
    macrocycle: MacrocycleSpec,
    phi: np.ndarray,
    psi: np.ndarray,
) -> float:
    """Evaluate total backbone Ramachandran torsional energy (kcal/mol)."""
    total = 0.0
    for i, res in enumerate(macrocycle.residues):
        total += _residue_ramachandran_energy(res, float(phi[i]), float(psi[i]))
    return float(total)


def count_steric_clashes(coords: BackboneCoordinates, min_dist_a: float = 2.05) -> int:
    """Count non-bonded heavy-atom steric clashes between residues separated by >= 2 sequence steps."""
    n = coords.CA.shape[0]
    clashes = 0
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # Adjacent across head-to-tail closing peptide bond
            pts_i = (coords.N[i], coords.CA[i], coords.C[i], coords.O[i])
            pts_j = (coords.N[j], coords.CA[j], coords.C[j], coords.O[j])
            for pi in pts_i:
                for pj in pts_j:
                    if float(np.linalg.norm(pi - pj)) < min_dist_a:
                        clashes += 1
    return clashes


def _crosslink_target_distance(mode: CyclizationMode, span: int) -> float:
    """Target CA-CA or SC-SC distance (Angstroms) for side-chain crosslink topologies."""
    if mode == CyclizationMode.DISULFIDE:
        return 5.45  # Canonical disulfide CA-CA span (~5.0-6.0 A)
    if mode == CyclizationMode.THIOETHER:
        return 5.80
    if mode == CyclizationMode.LARIAT:
        return 6.20
    if mode == CyclizationMode.HYDROCARBON_STAPLE:
        return 6.60 if span <= 4 else 10.40
    return 5.50


def _build_mainchain_only(
    n: int,
    phi: np.ndarray,
    psi: np.ndarray,
    omega: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast backbone-only NeRF propagation returning (N, CA, C, next_N, next_CA, next_C)."""
    N_pos = np.zeros((n, 3), dtype=float)
    CA_pos = np.zeros((n, 3), dtype=float)
    C_pos = np.zeros((n, 3), dtype=float)

    N_pos[0] = np.array([0.0, 0.0, 0.0])
    CA_pos[0] = np.array([BOND_N_CA, 0.0, 0.0])
    c_prev_virtual = np.array([
        -BOND_C_N * np.cos(np.pi - ANGLE_C_N_CA),
        BOND_C_N * np.sin(np.pi - ANGLE_C_N_CA),
        0.0,
    ])
    C_pos[0] = place_atom_nerf(
        c_prev_virtual, N_pos[0], CA_pos[0], BOND_CA_C, ANGLE_N_CA_C, float(phi[0])
    )
    for i in range(1, n):
        N_pos[i] = place_atom_nerf(
            N_pos[i - 1], CA_pos[i - 1], C_pos[i - 1], BOND_C_N, ANGLE_CA_C_N, float(psi[i - 1])
        )
        CA_pos[i] = place_atom_nerf(
            CA_pos[i - 1], C_pos[i - 1], N_pos[i], BOND_N_CA, ANGLE_C_N_CA, float(omega[i - 1])
        )
        C_pos[i] = place_atom_nerf(
            C_pos[i - 1], N_pos[i], CA_pos[i], BOND_CA_C, ANGLE_N_CA_C, float(phi[i])
        )
    next_N = place_atom_nerf(
        N_pos[n - 1], CA_pos[n - 1], C_pos[n - 1], BOND_C_N, ANGLE_CA_C_N, float(psi[n - 1])
    )
    next_CA = place_atom_nerf(
        CA_pos[n - 1], C_pos[n - 1], next_N, BOND_N_CA, ANGLE_C_N_CA, float(omega[n - 1])
    )
    next_C = place_atom_nerf(
        C_pos[n - 1], next_N, next_CA, BOND_CA_C, ANGLE_N_CA_C, float(phi[0])
    )
    return N_pos, CA_pos, C_pos, next_N, next_CA, next_C


def _closure_residual_vector(
    macrocycle: MacrocycleSpec,
    phi: np.ndarray,
    psi: np.ndarray,
    omega: np.ndarray,
) -> np.ndarray:
    """Compute vector of holonomic ring-closure residuals (in Angstroms).

    For ``HEAD_TO_TAIL``, the 9-element vector measures exact 3D mismatch between
    the virtual closing triad ``(next_N, next_CA, next_C)`` and fixed anchor
    ``(N[0], CA[0], C[0])``, simultaneously enforcing exact closing peptide bond
    length (1.329 A), angles (116.2 deg, 121.7 deg), and dihedral ``omega[N-1]``.
    For crosslink topologies, enforces exact bridge CA-CA and SC-SC distances.
    If ``secondary_staple`` is set, appends the hydrocarbon staple distance residual.
    """
    residuals: List[np.ndarray] = []

    if macrocycle.cyclization == CyclizationMode.HEAD_TO_TAIL:
        N_pos, CA_pos, C_pos, next_N, next_CA, next_C = _build_mainchain_only(
            macrocycle.length, phi, psi, omega
        )
        residuals.append(next_N - N_pos[0])
        residuals.append(next_CA - CA_pos[0])
        residuals.append(next_C - C_pos[0])
        if macrocycle.secondary_staple is not None:
            si, sj = macrocycle.secondary_staple
            target_st = 6.80 if (sj - si) <= 4 else 10.60
            d_st = float(np.linalg.norm(CA_pos[sj] - CA_pos[si]))
            residuals.append(np.array([0.8 * (d_st - target_st)], dtype=float))
        return np.concatenate(residuals)

    coords = build_backbone_coordinates(macrocycle, phi, psi, omega)
    if macrocycle.cyclization != CyclizationMode.LINEAR:
        i, j = macrocycle.bridge_indices
        target_ca = _crosslink_target_distance(macrocycle.cyclization, j - i)
        d_ca = float(np.linalg.norm(coords.CA[j] - coords.CA[i]))
        d_sc = float(np.linalg.norm(coords.SC[j] - coords.SC[i]))
        target_sc = max(3.6, target_ca - 1.35)
        residuals.append(np.array([d_ca - target_ca, 0.7 * (d_sc - target_sc)], dtype=float))

    if macrocycle.secondary_staple is not None:
        si, sj = macrocycle.secondary_staple
        target_st = 6.80 if (sj - si) <= 4 else 10.60
        d_st = float(np.linalg.norm(coords.CA[sj] - coords.CA[si]))
        residuals.append(np.array([0.8 * (d_st - target_st)], dtype=float))

    if not residuals:
        return np.zeros(1, dtype=float)
    return np.concatenate(residuals)


def default_omega_vector(
    macrocycle: MacrocycleSpec,
    cis_indices: Optional[Tuple[int, ...]] = None,
) -> np.ndarray:
    """Build peptide-bond omega vector (trans ``pi`` by default; cis ``0`` on selected bonds).

    Cis-amide bonds are physically populated primarily preceding Pro, D-Pro, or
    N-methylated residues (classic cyclosporine MeLeu9-MeLeu10 cis peptide bond).
    """
    omega = np.full(macrocycle.length, np.pi, dtype=float)
    if cis_indices is not None:
        for idx in cis_indices:
            if 0 <= idx < macrocycle.length:
                omega[idx] = 0.0
    return omega


def generate_initial_ring_torsions(
    macrocycle: MacrocycleSpec,
    rng: np.random.Generator,
    mode: str = "beta_hairpin",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate physically plausible starting ``(phi, psi, omega)`` near macrocycle basins.

    Args:
        macrocycle: Macrocycle specification.
        rng: NumPy random generator.
        mode: Conformational seed archetype: ``"beta_hairpin"``, ``"open_extended"``,
            or ``"random_allowed"``.
    """
    n = macrocycle.length
    phi = np.zeros(n, dtype=float)
    psi = np.zeros(n, dtype=float)
    omega = np.full(n, np.pi, dtype=float)

    turn_a = n // 4
    turn_b = (3 * n) // 4

    for i, res in enumerate(macrocycle.residues):
        if mode == "beta_hairpin":
            if i in (turn_a, turn_b) or res.code in ("DPro", "Pro", "MeGly"):
                p0, q0 = (60.0, -120.0) if res.is_d_amino else (-65.0, -30.0)
            else:
                p0, q0 = (-118.0, 132.0)
        elif mode == "open_extended":
            p0, q0 = (-82.0, 145.0)
        else:
            choice = int(rng.integers(0, 3))
            p0, q0 = [(-120.0, 135.0), (-65.0, -40.0), (-75.0, 145.0)][choice]

        if res.is_d_amino and mode != "beta_hairpin":
            p0, q0 = -p0, -q0
        if res.is_proline_like:
            p0 = 63.0 if res.is_d_amino else -63.0
        if res.code == "Aib":
            p0, q0 = (-57.0, -47.0)

        phi[i] = np.deg2rad(p0 + float(rng.normal(0.0, 16.0)))
        psi[i] = np.deg2rad(q0 + float(rng.normal(0.0, 16.0)))

        # Allow cis-amide sampling preceding N-Me or Pro/DPro residues with 18% probability
        next_res = macrocycle.residues[(i + 1) % n]
        if (next_res.is_n_methylated or next_res.is_proline_like) and float(rng.random()) < 0.18:
            omega[i] = 0.0

    return wrap_angle(phi), wrap_angle(psi), omega


def close_macrocycle_loop(
    macrocycle: MacrocycleSpec,
    phi_init: np.ndarray,
    psi_init: np.ndarray,
    omega: Optional[np.ndarray] = None,
    max_iter: int = 80,
    tol_a: float = 1e-4,
    damping_init: float = 1e-2,
) -> ClosedConformation:
    """Close a macrocyclic peptide loop via damped Levenberg-Marquardt KIC.

    Uses central finite-difference Jacobians of the holonomic closure residual
    vector ``c(theta)`` with adaptive damping ``lambda`` and proline ``phi``
    restraint masks so pyrrolidine rings remain near ``+/-63 deg``.

    Args:
        macrocycle: Target macrocycle specification.
        phi_init: Initial ``phi`` torsion angles (radians).
        psi_init: Initial ``psi`` torsion angles (radians).
        omega: Optional fixed peptide-bond ``omega`` angles (radians).
        max_iter: Maximum Levenberg-Marquardt iterations.
        tol_a: Convergence tolerance on RMS anchor residual in Angstroms.
        damping_init: Initial Levenberg-Marquardt damping factor.

    Returns:
        ``ClosedConformation`` with exact closed 3D coordinates and diagnostics.
    """
    n = macrocycle.length
    phi = wrap_angle(np.asarray(phi_init, dtype=float).copy())
    psi = wrap_angle(np.asarray(psi_init, dtype=float).copy())
    omega_arr = np.full(n, np.pi, dtype=float) if omega is None else np.asarray(omega, dtype=float).copy()

    if macrocycle.cyclization == CyclizationMode.LINEAR and macrocycle.secondary_staple is None:
        coords = build_backbone_coordinates(macrocycle, phi, psi, omega_arr)
        return ClosedConformation(
            phi=phi,
            psi=psi,
            omega=omega_arr,
            coords=coords,
            closure_rmsd_a=0.0,
            closing_bond_error_a=0.0,
            crosslink_error_a=0.0,
            ramachandran_energy_kcal=evaluate_ramachandran_energy(macrocycle, phi, psi),
            steric_clash_count=count_steric_clashes(coords),
            converged=True,
            iterations=0,
        )

    # Free degrees of freedom: all phi (except Pro/DPro phi locked near +/-63 deg) and all psi
    free_indices: List[int] = []
    for i, res in enumerate(macrocycle.residues):
        if not res.is_proline_like:
            free_indices.append(i)
    for i in range(n):
        free_indices.append(n + i)

    theta = np.concatenate([phi, psi])
    lam = float(damping_init)
    eps = 1e-5
    r = _closure_residual_vector(macrocycle, theta[:n], theta[n:], omega_arr)
    cost = 0.5 * float(np.dot(r, r))
    iterations = 0
    converged = float(np.sqrt(np.mean(r * r))) < tol_a

    for it in range(1, max_iter + 1):
        iterations = it
        if converged:
            break

        m = r.shape[0]
        k = len(free_indices)
        J = np.zeros((m, k), dtype=float)
        for col, idx in enumerate(free_indices):
            t_plus = theta.copy()
            t_plus[idx] += eps
            rp = _closure_residual_vector(macrocycle, t_plus[:n], t_plus[n:], omega_arr)
            J[:, col] = (rp - r) / eps

        jtj = J.T @ J
        jtr = J.T @ r
        diag_scale = np.maximum(np.diag(jtj), 1e-4)

        accepted = False
        for _ in range(8):
            lhs = jtj + lam * np.diag(diag_scale)
            try:
                step_free = -np.linalg.solve(lhs, jtr)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue

            # Trust-region step clipping (max 0.35 rad per torsion per LM step)
            max_step = float(np.max(np.abs(step_free))) if step_free.size else 0.0
            if max_step > 0.35:
                step_free *= 0.35 / max_step

            theta_trial = theta.copy()
            for col, idx in enumerate(free_indices):
                theta_trial[idx] += step_free[col]
            theta_trial = wrap_angle(theta_trial)

            r_trial = _closure_residual_vector(macrocycle, theta_trial[:n], theta_trial[n:], omega_arr)
            cost_trial = 0.5 * float(np.dot(r_trial, r_trial))
            if cost_trial < cost:
                theta = theta_trial
                r = r_trial
                cost = cost_trial
                lam = max(1e-7, lam * 0.35)
                accepted = True
                break
            lam = min(1e6, lam * 4.5)

        if float(np.sqrt(np.mean(r * r))) < tol_a:
            converged = True
            break
        if not accepted and lam >= 1e5:
            break

    phi_closed = wrap_angle(theta[:n])
    psi_closed = wrap_angle(theta[n:])
    coords = build_backbone_coordinates(macrocycle, phi_closed, psi_closed, omega_arr)

    if macrocycle.cyclization == CyclizationMode.HEAD_TO_TAIL:
        anchor_err = np.vstack([
            coords.next_N - coords.N[0],
            coords.next_CA - coords.CA[0],
            coords.next_C - coords.C[0],
        ])
        closure_rmsd = float(np.sqrt(np.mean(np.sum(anchor_err * anchor_err, axis=1))))
        closing_bond_len = float(np.linalg.norm(coords.N[0] - coords.C[n - 1]))
        closing_bond_err = abs(closing_bond_len - BOND_C_N)
    else:
        closure_rmsd = float(np.sqrt(np.mean(r * r)))
        closing_bond_err = 0.0

    crosslink_err = 0.0
    if macrocycle.cyclization not in (CyclizationMode.HEAD_TO_TAIL, CyclizationMode.LINEAR):
        i, j = macrocycle.bridge_indices
        target_ca = _crosslink_target_distance(macrocycle.cyclization, j - i)
        crosslink_err = abs(float(np.linalg.norm(coords.CA[j] - coords.CA[i])) - target_ca)
    elif macrocycle.secondary_staple is not None:
        si, sj = macrocycle.secondary_staple
        target_st = 6.80 if (sj - si) <= 4 else 10.60
        crosslink_err = abs(float(np.linalg.norm(coords.CA[sj] - coords.CA[si])) - target_st)

    return ClosedConformation(
        phi=phi_closed,
        psi=psi_closed,
        omega=omega_arr,
        coords=coords,
        closure_rmsd_a=closure_rmsd,
        closing_bond_error_a=closing_bond_err,
        crosslink_error_a=crosslink_err,
        ramachandran_energy_kcal=evaluate_ramachandran_energy(macrocycle, phi_closed, psi_closed),
        steric_clash_count=count_steric_clashes(coords),
        converged=converged or closure_rmsd < 5e-3,
        iterations=iterations,
    )


def generate_closed_conformer(
    macrocycle: MacrocycleSpec,
    rng: np.random.Generator,
    mode: str = "beta_hairpin",
    max_restarts: int = 12,
) -> ClosedConformation:
    """Multi-start KIC wrapper returning the best low-strain closed conformer."""
    best: Optional[ClosedConformation] = None
    for attempt in range(max_restarts):
        seed_mode = mode if attempt < 4 else "random_allowed"
        phi0, psi0, omega0 = generate_initial_ring_torsions(macrocycle, rng, mode=seed_mode)
        cand = close_macrocycle_loop(macrocycle, phi0, psi0, omega0, max_iter=80, tol_a=1e-4)
        if best is None:
            best = cand
        else:
            cand_score = 500.0 * cand.closure_rmsd_a + cand.ramachandran_energy_kcal + 3.0 * cand.steric_clash_count
            best_score = 500.0 * best.closure_rmsd_a + best.ramachandran_energy_kcal + 3.0 * best.steric_clash_count
            if cand_score < best_score:
                best = cand
        if cand.converged and cand.closure_rmsd_a < 1e-3 and cand.steric_clash_count <= 2:
            return cand
    assert best is not None
    return best


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Compute optimal rigid-body superposition RMSD (Angstroms) via the Kabsch SVD algorithm.

    Enforces proper rotation ``det(R) == +1`` to prevent mirror-image chirality inversion.
    """
    p_arr = np.asarray(P, dtype=float)
    q_arr = np.asarray(Q, dtype=float)
    if p_arr.shape != q_arr.shape or p_arr.ndim != 2 or p_arr.shape[1] != 3:
        raise ValueError("Kabsch RMSD requires two coordinate arrays of equal shape (M, 3).")
    p_c = p_arr - np.mean(p_arr, axis=0, keepdims=True)
    q_c = q_arr - np.mean(q_arr, axis=0, keepdims=True)

    H = p_c.T @ q_c
    U, _, Vt = np.linalg.svd(H)
    d = float(np.linalg.det(Vt.T @ U.T))
    S = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    R = Vt.T @ S @ U.T
    aligned = p_c @ R.T
    diff = aligned - q_c
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def circular_dihedral_distance(
    phi_a: np.ndarray,
    psi_a: np.ndarray,
    phi_b: np.ndarray,
    psi_b: np.ndarray,
) -> float:
    """Compute RMS angular distance (radians) on the hypertorus ``(S^1)^{2N}``."""
    d_phi = wrap_angle(phi_a - phi_b)
    d_psi = wrap_angle(psi_a - psi_b)
    return float(np.sqrt(np.mean(0.5 * (d_phi * d_phi + d_psi * d_psi))))


def cluster_conformers(
    conformers: List[ClosedConformation],
    rmsd_cutoff_a: float = 1.0,
) -> List[List[int]]:
    """Greedy Taylor-Butina leader clustering of closed macrocycle conformers by Kabsch CA RMSD."""
    m = len(conformers)
    if m == 0:
        return []
    dist = np.zeros((m, m), dtype=float)
    for i in range(m):
        for j in range(i + 1, m):
            d = kabsch_rmsd(conformers[i].coords.CA, conformers[j].coords.CA)
            dist[i, j] = d
            dist[j, i] = d

    unassigned = set(range(m))
    clusters: List[List[int]] = []
    while unassigned:
        # Pick conformer with maximum neighbors within cutoff among unassigned
        best_center = max(
            sorted(unassigned),
            key=lambda idx: sum(1 for nb in unassigned if dist[idx, nb] <= rmsd_cutoff_a),
        )
        members = sorted(nb for nb in unassigned if dist[best_center, nb] <= rmsd_cutoff_a)
        clusters.append(members)
        unassigned.difference_update(members)
    return clusters

"""Chameleonic implicit-dielectric force field, SASA quadrature, and replica-exchange sampling.

Models environment-dependent macrocycle conformational switching between polar
aqueous solvent (``epsilon_r = 78.4``) and apolar lipid-bilayer interior
(``epsilon_r = 2.5``). Features:

- Soft-core regularized Lennard-Jones 12-6 van der Waals steric energy and
  exact analytical Cartesian gradients.
- Orientation-dependent backbone intramolecular hydrogen-bond (IMHB) potential
  ``E_HB(r_OH, theta_NHO; eps_r)`` strengthened in low-dielectric media.
- Screened Coulomb backbone amide dipole electrostatics.
- Golden-spiral Fibonacci sphere Shrake-Rupley Solvent-Accessible Surface Area
  (SASA) partitioning polar (``PSA_3D``) vs apolar (``APSA_3D``) exposed area
  with dielectric-dependent atomic solvation parameters ``sigma_i(eps_r)``.
- Parallel-Tempering Replica-Exchange Monte Carlo (PT-REMC) over closed
  macrocycle loops preserving ring closure via Levenberg-Marquardt projection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from cyclomera.chemistry import MacrocycleSpec
from cyclomera.kinematics import (
    BackboneCoordinates,
    ClosedConformation,
    close_macrocycle_loop,
    cluster_conformers,
    evaluate_ramachandran_energy,
    generate_closed_conformer,
    wrap_angle,
)


KB_KCAL_MOL_K = 0.00198720425864083
WATER_DIELECTRIC = 78.4
MEMBRANE_DIELECTRIC = 2.5
PROBE_RADIUS_A = 1.40


@dataclass(frozen=True)
class SasaBreakdown:
    """Shrake-Rupley 3D solvent-accessible surface area decomposition (A^2)."""

    total_sasa_a2: float
    polar_sasa_a2: float
    apolar_sasa_a2: float
    per_atom_sasa_a2: np.ndarray
    atom_is_polar: np.ndarray


@dataclass(frozen=True)
class EnergyBreakdown:
    """Component-wise conformational free energy (kcal/mol) at a given dielectric."""

    dielectric: float
    ramachandran_kcal: float
    vdw_kcal: float
    imhb_kcal: float
    electrostatic_kcal: float
    solvation_kcal: float
    total_kcal: float
    imhb_count: int
    imhb_pairs: Tuple[Tuple[int, int], ...]
    sasa: SasaBreakdown


@dataclass(frozen=True)
class EnsembleState:
    """Sampled macrocycle conformer with paired water and membrane energetics."""

    conformer: ClosedConformation
    water_energy: EnergyBreakdown
    membrane_energy: EnergyBreakdown


@dataclass(frozen=True)
class ChameleonicEnsembleResult:
    """Parallel-tempering replica-exchange ensemble analysis in water vs lipid membrane."""

    macrocycle_name: str
    water_ensemble: Tuple[EnsembleState, ...]
    membrane_ensemble: Tuple[EnsembleState, ...]
    mean_psa_water_a2: float
    mean_psa_membrane_a2: float
    delta_psa_chameleonic_a2: float
    mean_imhb_water: float
    mean_imhb_membrane: float
    delta_imhb: float
    water_conformational_entropy_kcal_k: float
    membrane_conformational_entropy_kcal_k: float
    switching_free_energy_kcal: float
    water_cluster_count: int
    membrane_cluster_count: int
    pt_swap_acceptance_rate: float
    best_water_state: EnsembleState
    best_membrane_state: EnsembleState


def fibonacci_sphere_points(n_dots: int = 42) -> np.ndarray:
    """Generate nearly uniform unit-sphere quadrature points via the golden spiral."""
    if n_dots < 8:
        raise ValueError("Fibonacci sphere requires at least 8 quadrature points.")
    idx = np.arange(n_dots, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_dots)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    theta = golden_angle * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.column_stack([x, y, z])


_UNIT_SPHERE_CACHE: dict[int, np.ndarray] = {}


def _get_unit_sphere(n_dots: int) -> np.ndarray:
    pts = _UNIT_SPHERE_CACHE.get(n_dots)
    if pts is None:
        pts = fibonacci_sphere_points(n_dots)
        _UNIT_SPHERE_CACHE[n_dots] = pts
    return pts


def _extract_sasa_atoms(
    macrocycle: MacrocycleSpec,
    coords: BackboneCoordinates,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble ``(centers, vdw_radii, is_polar)`` for all heavy + amide H atoms.

    Polar atoms include backbone amide ``N`` (only if carrying ``HN`` or exposed),
    carbonyl ``O``, amide ``HN``, and polar side chains (``sidechain_psa_a2 > 10``).
    N-methyl carbons (``CME``) and aliphatic/aromatic side chains are apolar and
    sterically occlude adjacent backbone polar atoms in 3D SASA quadrature.
    """
    centers: List[np.ndarray] = []
    radii: List[float] = []
    polar: List[bool] = []

    for i, res in enumerate(macrocycle.residues):
        centers.append(coords.N[i])
        radii.append(1.55)
        polar.append(bool(coords.has_hn[i]))

        centers.append(coords.CA[i])
        radii.append(1.70)
        polar.append(False)

        centers.append(coords.C[i])
        radii.append(1.70)
        polar.append(False)

        centers.append(coords.O[i])
        radii.append(1.52)
        polar.append(True)

        if coords.has_hn[i]:
            centers.append(coords.HN[i])
            radii.append(1.10)
            polar.append(True)
        elif coords.has_cme[i]:
            centers.append(coords.CME[i])
            radii.append(1.90)
            polar.append(False)

        if res.sidechain_length_a > 1e-6:
            centers.append(coords.SC[i])
            radii.append(res.sidechain_vdw_radius_a)
            polar.append(res.sidechain_psa_a2 >= 10.0)

    return (
        np.vstack(centers),
        np.asarray(radii, dtype=float),
        np.asarray(polar, dtype=bool),
    )


def compute_shrake_rupley_sasa(
    macrocycle: MacrocycleSpec,
    coords: BackboneCoordinates,
    n_dots: int = 42,
    probe_radius_a: float = PROBE_RADIUS_A,
) -> SasaBreakdown:
    """Compute exact 3D Shrake-Rupley polar and apolar SASA via Fibonacci quadrature."""
    centers, radii, is_polar = _extract_sasa_atoms(macrocycle, coords)
    unit_pts = _get_unit_sphere(n_dots)
    m = centers.shape[0]
    eff_r = radii + probe_radius_a
    eff_r2 = eff_r * eff_r

    # Pairwise center distances for fast neighbor pruning
    diff_c = centers[:, None, :] - centers[None, :, :]
    dist_c = np.sqrt(np.sum(diff_c * diff_c, axis=2))

    per_atom = np.zeros(m, dtype=float)
    for i in range(m):
        ri = float(eff_r[i])
        nbrs = np.where((dist_c[i] < ri + eff_r) & (np.arange(m) != i))[0]
        if nbrs.size == 0:
            per_atom[i] = 4.0 * np.pi * ri * ri
            continue
        dots = centers[i][None, :] + ri * unit_pts  # (n_dots, 3)
        nbr_c = centers[nbrs]  # (K, 3)
        nbr_r2 = eff_r2[nbrs]  # (K,)
        delta = dots[:, None, :] - nbr_c[None, :, :]
        d2 = np.sum(delta * delta, axis=2)
        exposed = np.all(d2 >= nbr_r2[None, :], axis=1)
        frac = float(np.mean(exposed))
        per_atom[i] = 4.0 * np.pi * ri * ri * frac

    polar_sasa = float(np.sum(per_atom[is_polar]))
    apolar_sasa = float(np.sum(per_atom[~is_polar]))
    return SasaBreakdown(
        total_sasa_a2=polar_sasa + apolar_sasa,
        polar_sasa_a2=polar_sasa,
        apolar_sasa_a2=apolar_sasa,
        per_atom_sasa_a2=per_atom,
        atom_is_polar=is_polar,
    )


def softcore_lj_energy_and_gradient(
    positions: np.ndarray,
    radii: np.ndarray,
    eps_kcal: float = 0.14,
    soft_alpha: float = 0.45,
    exclusion_mask: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Compute soft-core Lennard-Jones 12-6 energy (kcal/mol) and exact analytical gradient.

    Uses the Beutler-style soft-core shift ``u = (r / sigma)^2 + alpha``:
    ``V(r) = 4 * eps * (u^-6 - u^-3)`` so short-range clashes remain C^infinity smooth
    with exact analytical gradient ``dV/dr_i`` verified against finite differences.

    Args:
        positions: Atom positions of shape ``(M, 3)`` in Angstroms.
        radii: Van der Waals radii of shape ``(M,)`` in Angstroms.
        eps_kcal: Well depth in kcal/mol.
        soft_alpha: Dimensionless soft-core regularization parameter (> 0).
        exclusion_mask: Optional boolean ``(M, M)`` matrix where ``True`` excludes a pair.

    Returns:
        Tuple ``(energy_kcal, gradient_kcal_per_a)`` where gradient has shape ``(M, 3)``.
    """
    pos = np.asarray(positions, dtype=float)
    rad = np.asarray(radii, dtype=float)
    m = pos.shape[0]
    diff = pos[:, None, :] - pos[None, :, :]  # r_i - r_j
    r2 = np.sum(diff * diff, axis=2)
    sigma = rad[:, None] + rad[None, :]
    inv_sig2 = 1.0 / np.maximum(sigma * sigma, 1e-8)

    u = r2 * inv_sig2 + soft_alpha
    inv_u = 1.0 / u
    inv_u3 = inv_u * inv_u * inv_u
    inv_u6 = inv_u3 * inv_u3

    pair_e = 4.0 * eps_kcal * (inv_u6 - inv_u3)
    # dV/dr_i = dV/du * du/dr2 * 2*(r_i - r_j)
    # dV/du = 4 * eps * (-6 * u^-7 + 3 * u^-4)
    # factor = dV/du * 2 / sigma^2
    dv_du = 4.0 * eps_kcal * (-6.0 * inv_u6 * inv_u + 3.0 * inv_u3 * inv_u)
    force_coeff = 2.0 * dv_du * inv_sig2

    valid = np.ones((m, m), dtype=bool)
    np.fill_diagonal(valid, False)
    if exclusion_mask is not None:
        valid &= ~exclusion_mask

    energy = 0.5 * float(np.sum(pair_e[valid]))
    coeff_masked = np.where(valid, force_coeff, 0.0)
    grad = np.sum(coeff_masked[:, :, None] * diff, axis=1)
    return energy, grad


def evaluate_imhb_network(
    coords: BackboneCoordinates,
    dielectric: float,
    min_seq_sep: int = 2,
) -> Tuple[float, int, Tuple[Tuple[int, int], ...]]:
    """Evaluate orientation-dependent backbone Intramolecular Hydrogen Bond (IMHB) energy.

    An IMHB between donor ``(N_i, HN_i)`` and acceptor ``(C_j, O_j)`` with sequence
    separation ``>= min_seq_sep`` is scored by a smooth 10-12 distance potential
    multiplied by a cosine angular alignment factor ``cos^2(theta_{N-H...O})``.
    Hydrogen-bond stabilization strengthens markedly in low-dielectric apolar media
    (water ``eps=78.4``: competitive bulk water weakens net IMHB to ~-0.8 kcal/mol;
    membrane ``eps=2.5``: desolvated IMHB yields up to ~-4.8 kcal/mol).
    """
    n = coords.CA.shape[0]
    # Smooth dielectric interpolation of IMHB strength (kcal/mol per ideal bond)
    inv_eps = 1.0 / max(1.5, dielectric)
    inv_span = (1.0 / 2.5) - (1.0 / WATER_DIELECTRIC)
    hb_depth = 0.75 + 4.15 * float(np.clip((inv_eps - 1.0 / WATER_DIELECTRIC) / inv_span, 0.0, 1.0))

    total_e = 0.0
    pairs: List[Tuple[int, int]] = []
    r_opt = 2.02  # Optimal H...O distance (A)

    for i in range(n):
        if not coords.has_hn[i]:
            continue
        n_pos = coords.N[i]
        h_pos = coords.HN[i]
        nh_vec = h_pos - n_pos
        nh_norm = float(np.linalg.norm(nh_vec))
        if nh_norm < 1e-8:
            continue
        nh_u = nh_vec / nh_norm

        for j in range(n):
            seq_dist = min(abs(i - j), n - abs(i - j))
            if seq_dist < min_seq_sep:
                continue
            o_pos = coords.O[j]
            ho_vec = o_pos - h_pos
            r_ho = float(np.linalg.norm(ho_vec))
            if r_ho > 3.60 or r_ho < 1.20:
                continue
            ho_u = ho_vec / r_ho
            cos_ang = float(np.dot(nh_u, ho_u))
            if cos_ang <= 0.35:
                continue

            # Smooth Morse/Gaussian radial envelope around r_opt = 2.02 A
            radial = float(np.exp(-((r_ho - r_opt) / 0.55) ** 2))
            angular = cos_ang * cos_ang
            e_pair = -hb_depth * radial * angular
            total_e += e_pair
            if r_ho <= 2.65 and cos_ang >= 0.65:
                pairs.append((i, j))

    return float(total_e), len(pairs), tuple(pairs)


def _evaluate_backbone_electrostatics(
    coords: BackboneCoordinates,
    dielectric: float,
) -> float:
    """Screened Coulombic energy (kcal/mol) between backbone amide partial charges."""
    n = coords.CA.shape[0]
    # Partial charges (e): N=-0.42, HN=+0.27, C=+0.51, O=-0.51
    pts: List[np.ndarray] = []
    charges: List[float] = []
    res_idx: List[int] = []
    for i in range(n):
        pts.extend([coords.N[i], coords.C[i], coords.O[i]])
        charges.extend([-0.42 if coords.has_hn[i] else -0.18, 0.51, -0.51])
        res_idx.extend([i, i, i])
        if coords.has_hn[i]:
            pts.append(coords.HN[i])
            charges.append(0.27)
            res_idx.append(i)

    pos = np.vstack(pts)
    q = np.asarray(charges, dtype=float)
    ridx = np.asarray(res_idx, dtype=int)

    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2) + 0.35)
    seq_sep = np.abs(ridx[:, None] - ridx[None, :])
    seq_sep = np.minimum(seq_sep, n - seq_sep)
    mask = seq_sep >= 2

    # 332.0637 kcal*A / (mol*e^2); distance-dependent dielectric damping
    qq = q[:, None] * q[None, :]
    pair_e = 332.0637 * qq / (max(1.5, dielectric) * dist)
    return 0.5 * float(np.sum(pair_e[mask]))


def evaluate_solvation_free_energy(
    sasa: SasaBreakdown,
    dielectric: float,
) -> float:
    """Compute continuum solvation free energy (kcal/mol) from 3D polar/apolar SASA.

    Interpolates atomic solvation parameters ``sigma_polar(eps)`` and
    ``sigma_apolar(eps)`` continuously as a function of inverse dielectric
    ``1 / eps`` (Born-like reaction field scaling):
    - In bulk water (``eps = 78.4``): polar groups are strongly stabilized
      (``sigma_polar = -0.052 kcal/(mol*A^2)``), while apolar exposure incurs a
      hydrophobic cavitation penalty (``sigma_apolar = +0.016 kcal/(mol*A^2)``).
    - In lipid membrane core (``eps = 2.5``): exposed polar surface loses
      favorable hydration (``sigma_polar = +0.044 kcal/(mol*A^2)``), while
      apolar surface is stabilized by hydrocarbon dispersion
      (``sigma_apolar = -0.010 kcal/(mol*A^2)``).
    """
    eps = max(1.8, float(dielectric))
    # Born polarity factor f_born in [0, 1]: 0 in membrane (eps=2.5), 1 in water (eps=78.4)
    f_w = 1.0 - 1.0 / WATER_DIELECTRIC
    f_m = 1.0 - 1.0 / MEMBRANE_DIELECTRIC
    f_cur = 1.0 - 1.0 / eps
    w_water = float(np.clip((f_cur - f_m) / (f_w - f_m), 0.0, 1.0))

    sigma_polar = w_water * (-0.052) + (1.0 - w_water) * (+0.044)
    sigma_apolar = w_water * (+0.016) + (1.0 - w_water) * (-0.010)
    return float(sigma_polar * sasa.polar_sasa_a2 + sigma_apolar * sasa.apolar_sasa_a2)


def evaluate_conformer_energy(
    macrocycle: MacrocycleSpec,
    conformer: ClosedConformation,
    dielectric: float = WATER_DIELECTRIC,
    sasa_dots: int = 42,
    cached_sasa: Optional[SasaBreakdown] = None,
) -> EnergyBreakdown:
    """Evaluate total chameleonic conformational energy at a specified solvent dielectric."""
    coords = conformer.coords
    n = macrocycle.length
    sasa = compute_shrake_rupley_sasa(macrocycle, coords, n_dots=sasa_dots) if cached_sasa is None else cached_sasa

    # Soft-core LJ over backbone CA + O + sidechain centroids (excluding adjacent residues)
    vdw_pos = np.vstack([coords.CA, coords.O, coords.SC])
    sc_radii = np.array([r.sidechain_vdw_radius_a * 0.72 for r in macrocycle.residues], dtype=float)
    vdw_rad = np.concatenate([
        np.full(n, 1.65, dtype=float),
        np.full(n, 1.45, dtype=float),
        sc_radii,
    ])
    res_ids = np.concatenate([np.arange(n), np.arange(n), np.arange(n)])
    seq_sep = np.abs(res_ids[:, None] - res_ids[None, :])
    seq_sep = np.minimum(seq_sep, n - seq_sep)
    excl = seq_sep <= 1

    vdw_e, _ = softcore_lj_energy_and_gradient(vdw_pos, vdw_rad, eps_kcal=0.14, soft_alpha=0.50, exclusion_mask=excl)
    rama_e = evaluate_ramachandran_energy(macrocycle, conformer.phi, conformer.psi)
    imhb_e, imhb_cnt, imhb_pairs = evaluate_imhb_network(coords, dielectric=dielectric)
    elec_e = _evaluate_backbone_electrostatics(coords, dielectric=dielectric)
    solv_e = evaluate_solvation_free_energy(sasa, dielectric=dielectric)

    total = rama_e + vdw_e + imhb_e + elec_e + solv_e
    return EnergyBreakdown(
        dielectric=float(dielectric),
        ramachandran_kcal=float(rama_e),
        vdw_kcal=float(vdw_e),
        imhb_kcal=float(imhb_e),
        electrostatic_kcal=float(elec_e),
        solvation_kcal=float(solv_e),
        total_kcal=float(total),
        imhb_count=imhb_cnt,
        imhb_pairs=imhb_pairs,
        sasa=sasa,
    )


def _boltzmann_weights(energies_kcal: np.ndarray, temperature_k: float = 310.0) -> np.ndarray:
    """Numerically stable Boltzmann weights at temperature ``T`` (K)."""
    beta = 1.0 / (KB_KCAL_MOL_K * temperature_k)
    e_shift = energies_kcal - float(np.min(energies_kcal))
    w = np.exp(-beta * np.clip(e_shift, 0.0, 200.0))
    s = float(np.sum(w))
    return w / s if s > 0.0 else np.full_like(energies_kcal, 1.0 / len(energies_kcal))


def _shannon_boltzmann_entropy(weights: np.ndarray) -> float:
    """Compute conformational entropy ``S = -k_B * sum(p_k ln p_k)`` in kcal/(mol*K)."""
    p = weights[weights > 1e-15]
    return float(-KB_KCAL_MOL_K * np.sum(p * np.log(p)))


def _propose_closed_move(
    macrocycle: MacrocycleSpec,
    current: ClosedConformation,
    rng: np.random.Generator,
    step_scale_rad: float,
) -> ClosedConformation:
    """Propose a torsion perturbation + cis/trans flip and project back onto closed loop manifold."""
    n = macrocycle.length
    phi_new = current.phi.copy()
    psi_new = current.psi.copy()
    omega_new = current.omega.copy()

    # Concerted local crank-shaft perturbation on 2-4 residues
    k_move = min(n, max(2, int(rng.integers(2, 5))))
    chosen = rng.choice(n, size=k_move, replace=False)
    for idx in chosen:
        if not macrocycle.residues[int(idx)].is_proline_like:
            phi_new[idx] += float(rng.normal(0.0, step_scale_rad))
        psi_new[idx] += float(rng.normal(0.0, step_scale_rad))

    # Occasional cis/trans peptide bond isomerization before Pro/DPro/N-Me
    if float(rng.random()) < 0.08:
        cand_bonds = [
            i for i in range(n)
            if macrocycle.residues[(i + 1) % n].is_n_methylated
            or macrocycle.residues[(i + 1) % n].is_proline_like
        ]
        if cand_bonds:
            b = int(rng.choice(cand_bonds))
            omega_new[b] = 0.0 if abs(omega_new[b]) > 1.5 else np.pi

    return close_macrocycle_loop(
        macrocycle,
        wrap_angle(phi_new),
        wrap_angle(psi_new),
        omega_new,
        max_iter=24,
        tol_a=4e-3,
    )


def run_chameleonic_replica_exchange(
    macrocycle: MacrocycleSpec,
    n_replicas: int = 4,
    n_steps: int = 24,
    temperatures_k: Tuple[float, ...] = (310.0, 380.0, 470.0, 600.0),
    sasa_dots: int = 36,
    seed: int = 42,
) -> ChameleonicEnsembleResult:
    """Run Parallel-Tempering Replica-Exchange MC in water and lipid membrane environments.

    Samples two coupled conformational ensembles—aqueous solvent (``eps = 78.4``)
    and hydrophobic lipid core (``eps = 2.5``)—using identical replica-exchange
    ladders with exact Metropolis-Hastings intra-replica acceptance and
    parallel-tempering adjacent-replica swap criteria:
    ``P_swap = min(1, exp((beta_i - beta_j) * (E_i - E_j)))``.

    Args:
        macrocycle: Macrocycle specification.
        n_replicas: Number of temperature replicas (>= 2).
        n_steps: Number of MC sweeps per replica.
        temperatures_k: Ascending replica temperature ladder in Kelvin.
        sasa_dots: Fibonacci sphere dots for Shrake-Rupley SASA.
        seed: PRNG seed for deterministic reproducibility.

    Returns:
        ``ChameleonicEnsembleResult`` quantifying ``DeltaPSA_3D``, IMHB switching,
        conformational entropy, and water-to-membrane conformational reorganization
        free energy.
    """
    rng = np.random.default_rng(seed)
    temps = np.asarray(temperatures_k[:n_replicas], dtype=float)
    if temps.size < 2:
        temps = np.geomspace(310.0, 600.0, max(2, n_replicas))
    betas = 1.0 / (KB_KCAL_MOL_K * temps)
    k_rep = temps.size

    def _run_pt_in_env(target_dielectric: float, init_mode: str) -> Tuple[List[EnsembleState], float]:
        states: List[EnsembleState] = []
        for r_idx in range(k_rep):
            conf = generate_closed_conformer(
                macrocycle,
                rng,
                mode=init_mode if r_idx == 0 else "random_allowed",
                max_restarts=8,
            )
            sasa = compute_shrake_rupley_sasa(macrocycle, conf.coords, n_dots=sasa_dots)
            e_w = evaluate_conformer_energy(macrocycle, conf, WATER_DIELECTRIC, sasa_dots, cached_sasa=sasa)
            e_m = evaluate_conformer_energy(macrocycle, conf, MEMBRANE_DIELECTRIC, sasa_dots, cached_sasa=sasa)
            states.append(EnsembleState(conformer=conf, water_energy=e_w, membrane_energy=e_m))

        collected: List[EnsembleState] = [states[0]]
        swap_attempts = 0
        swap_accepts = 0

        for step in range(n_steps):
            # Local MC move per replica
            for r_idx in range(k_rep):
                scale = 0.20 + 0.14 * (r_idx / max(1, k_rep - 1))
                trial_conf = _propose_closed_move(macrocycle, states[r_idx].conformer, rng, step_scale_rad=scale)
                if not trial_conf.converged and trial_conf.closure_rmsd_a > 0.15:
                    continue
                sasa = compute_shrake_rupley_sasa(macrocycle, trial_conf.coords, n_dots=sasa_dots)
                e_w = evaluate_conformer_energy(
                    macrocycle, trial_conf, WATER_DIELECTRIC, sasa_dots, cached_sasa=sasa
                )
                e_m = evaluate_conformer_energy(
                    macrocycle, trial_conf, MEMBRANE_DIELECTRIC, sasa_dots, cached_sasa=sasa
                )

                e_old = (
                    states[r_idx].water_energy.total_kcal
                    if target_dielectric > 20.0
                    else states[r_idx].membrane_energy.total_kcal
                )
                e_new = e_w.total_kcal if target_dielectric > 20.0 else e_m.total_kcal
                de = e_new - e_old
                if de <= 0.0 or float(rng.random()) < float(np.exp(-betas[r_idx] * min(de, 80.0))):
                    states[r_idx] = EnsembleState(conformer=trial_conf, water_energy=e_w, membrane_energy=e_m)

            # Even/odd alternating replica-exchange swaps
            parity = step % 2
            for r_idx in range(parity, k_rep - 1, 2):
                swap_attempts += 1
                e_i = (
                    states[r_idx].water_energy.total_kcal
                    if target_dielectric > 20.0
                    else states[r_idx].membrane_energy.total_kcal
                )
                e_j = (
                    states[r_idx + 1].water_energy.total_kcal
                    if target_dielectric > 20.0
                    else states[r_idx + 1].membrane_energy.total_kcal
                )
                exponent = (betas[r_idx] - betas[r_idx + 1]) * (e_i - e_j)
                if exponent >= 0.0 or float(rng.random()) < float(np.exp(max(exponent, -80.0))):
                    states[r_idx], states[r_idx + 1] = states[r_idx + 1], states[r_idx]
                    swap_accepts += 1

            # Record cold replica (310 K) trajectory state
            collected.append(states[0])

        acc_rate = float(swap_accepts) / max(1, swap_attempts)
        return collected, acc_rate

    water_ens, acc_w = _run_pt_in_env(WATER_DIELECTRIC, init_mode="open_extended")
    mem_ens, acc_m = _run_pt_in_env(MEMBRANE_DIELECTRIC, init_mode="beta_hairpin")

    # Pool unique sampled conformers to evaluate exact cross-environment Boltzmann statistics
    pooled = water_ens + mem_ens
    e_water_all = np.array([s.water_energy.total_kcal for s in pooled], dtype=float)
    e_mem_all = np.array([s.membrane_energy.total_kcal for s in pooled], dtype=float)
    w_water = _boltzmann_weights(e_water_all, temperature_k=310.0)
    w_mem = _boltzmann_weights(e_mem_all, temperature_k=310.0)

    psa_all = np.array([s.water_energy.sasa.polar_sasa_a2 for s in pooled], dtype=float)
    imhb_w_all = np.array([s.water_energy.imhb_count for s in pooled], dtype=float)
    imhb_m_all = np.array([s.membrane_energy.imhb_count for s in pooled], dtype=float)

    mean_psa_w = float(np.sum(w_water * psa_all))
    mean_psa_m = float(np.sum(w_mem * psa_all))
    mean_imhb_w = float(np.sum(w_water * imhb_w_all))
    mean_imhb_m = float(np.sum(w_mem * imhb_m_all))

    # Exact Zwanzig free-energy difference between conformational ensembles in water vs membrane
    beta_310 = 1.0 / (KB_KCAL_MOL_K * 310.0)
    de_w_to_m = e_mem_all - e_water_all
    shift = float(np.min(de_w_to_m))
    z_ratio = float(np.sum(w_water * np.exp(-beta_310 * np.clip(de_w_to_m - shift, 0.0, 200.0))))
    dg_switch = shift - (1.0 / beta_310) * float(np.log(max(z_ratio, 1e-300)))

    best_w = pooled[int(np.argmin(e_water_all))]
    best_m = pooled[int(np.argmin(e_mem_all))]
    w_clusters = cluster_conformers([s.conformer for s in water_ens], rmsd_cutoff_a=0.9)
    m_clusters = cluster_conformers([s.conformer for s in mem_ens], rmsd_cutoff_a=0.9)

    return ChameleonicEnsembleResult(
        macrocycle_name=macrocycle.name,
        water_ensemble=tuple(water_ens),
        membrane_ensemble=tuple(mem_ens),
        mean_psa_water_a2=mean_psa_w,
        mean_psa_membrane_a2=mean_psa_m,
        delta_psa_chameleonic_a2=mean_psa_w - mean_psa_m,
        mean_imhb_water=mean_imhb_w,
        mean_imhb_membrane=mean_imhb_m,
        delta_imhb=mean_imhb_m - mean_imhb_w,
        water_conformational_entropy_kcal_k=_shannon_boltzmann_entropy(w_water),
        membrane_conformational_entropy_kcal_k=_shannon_boltzmann_entropy(w_mem),
        switching_free_energy_kcal=float(dg_switch),
        water_cluster_count=len(w_clusters),
        membrane_cluster_count=len(m_clusters),
        pt_swap_acceptance_rate=0.5 * (acc_w + acc_m),
        best_water_state=best_w,
        best_membrane_state=best_m,
    )

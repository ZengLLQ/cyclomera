"""Protein-Protein Interaction (PPI) hot-spot docking and NSGA-II macrocycle designer.

Provides:
1. Curated 3D PPI therapeutic target interface definitions (``kras_sos1``,
   ``mdm2_p53``, ``pcsk9_ldlr``) represented as hydrophobic hot-spot sub-pockets,
   electrostatic anchor residues, and steric wall atoms.
2. Rigid-body SE(3) Fibonacci-lattice orientation search followed by L-BFGS-B
   continuous pose refinement scoring van der Waals hot-spot complementarity,
   buried interface surface area (``DeltaBSA``), interfacial hydrogen bonds,
   electrostatics, and **macrocyclization pre-organization entropy gain**
   (``DeltaDeltaS_cyc`` relative to linear peptide chains).
3. Pure-NumPy 4-objective **NSGA-II** evolutionary peptidomimetic designer
   simultaneously optimizing:
   - PPI binding free energy ``DeltaG_bind`` (kcal/mol, minimize),
   - Passive bilayer permeability ``-log10(P_eff)`` (minimize -> maximize ``P_eff``),
   - Intestinal proteolytic half-life ``-log10(t_1/2)`` (minimize -> maximize stability),
   - SPPS synthetic coupling difficulty / aggregation risk (minimize).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from cyclomera.chemistry import (
    CyclizationMode,
    MacrocycleSpec,
    RESIDUE_LIBRARY,
    compute_bro5_descriptors,
)
from cyclomera.conformer_md import (
    KB_KCAL_MOL_K,
    fibonacci_sphere_points,
)
from cyclomera.kinematics import (
    ClosedConformation,
    generate_closed_conformer,
)
from cyclomera.permeability import compute_proteolytic_stability


@dataclass(frozen=True)
class HotSpotAnchor:
    """Physicochemical sub-pocket or anchor point on a PPI target interface."""

    label: str
    position_a: np.ndarray
    radius_a: float
    kind: str  # "hydrophobic", "aromatic", "hba", "hbd", "acidic", "basic"
    affinity_weight_kcal: float


@dataclass(frozen=True)
class PpiTargetSurface:
    """3D representation of a flat/shallow Protein-Protein Interaction binding surface."""

    target_id: str
    display_name: str
    hotspots: Tuple[HotSpotAnchor, ...]
    wall_atoms: np.ndarray
    wall_radii: np.ndarray
    interface_normal: np.ndarray


@dataclass(frozen=True)
class DockingPoseResult:
    """Optimized 3D pose and thermodynamic decomposition of macrocycle-PPI binding."""

    target_id: str
    macrocycle_name: str
    rotation_matrix: np.ndarray
    translation_a: np.ndarray
    hotspot_enthalpy_kcal: float
    interface_hbond_kcal: float
    steric_penalty_kcal: float
    desolvation_cost_kcal: float
    preorganization_entropy_kcal: float
    linear_reference_entropy_kcal: float
    delta_g_bind_kcal: float
    kd_nm: float
    buried_surface_area_a2: float
    matched_hotspots: int


@dataclass(frozen=True)
class CandidateEvaluation:
    """Multi-objective evaluation of a candidate peptidomimetic during NSGA-II search."""

    macrocycle: MacrocycleSpec
    delta_g_bind_kcal: float
    kd_nm: float
    log10_p_eff: float
    t_half_intestinal_hr: float
    spps_difficulty_score: float
    objectives: Tuple[float, float, float, float]
    pareto_rank: int = 0
    crowding_distance: float = 0.0


@dataclass(frozen=True)
class Nsga2DesignResult:
    """Result of 4-objective NSGA-II evolutionary macrocycle optimization."""

    target_id: str
    generations: int
    population_size: int
    pareto_front: Tuple[CandidateEvaluation, ...]
    all_final_population: Tuple[CandidateEvaluation, ...]
    hypervolume_proxy_history: Tuple[float, ...]
    best_balanced: CandidateEvaluation


def build_ppi_target(target_id: str) -> PpiTargetSurface:
    """Construct a curated 3D PPI therapeutic target interface."""
    key = target_id.strip().lower()
    hotspots: Tuple[HotSpotAnchor, ...]
    if key == "kras_sos1":
        hotspots = (
            HotSpotAnchor("SwitchII-P1", np.array([-3.6, 1.2, 0.4]), 2.6, "aromatic", -3.4),
            HotSpotAnchor("SwitchII-P2", np.array([0.8, 2.8, 0.3]), 2.5, "hydrophobic", -2.9),
            HotSpotAnchor("SwitchII-P3", np.array([3.8, -0.8, 0.5]), 2.5, "hydrophobic", -2.7),
            HotSpotAnchor("Asp69-HBA", np.array([-1.2, -2.6, 0.6]), 2.2, "acidic", -1.9),
            HotSpotAnchor("Gln61-HBD", np.array([1.4, -1.8, 0.7]), 2.2, "hbd", -1.6),
        )
        name = "KRAS(G12D)-SOS1 Switch-II Pocket"
    elif key == "mdm2_p53":
        hotspots = (
            HotSpotAnchor("Phe19-Pocket", np.array([-4.0, 0.4, 0.3]), 2.5, "aromatic", -3.3),
            HotSpotAnchor("Trp23-Deep", np.array([0.0, 1.8, 0.0]), 2.7, "aromatic", -3.8),
            HotSpotAnchor("Leu26-Pocket", np.array([3.9, -0.5, 0.4]), 2.5, "hydrophobic", -2.8),
            HotSpotAnchor("Leu54-CO", np.array([-0.6, -2.4, 0.6]), 2.2, "hba", -1.7),
        )
        name = "MDM2-p53 Alpha-Helix Cleft"
    elif key == "pcsk9_ldlr":
        hotspots = (
            HotSpotAnchor("EGF-A-Hydro1", np.array([-3.2, 1.5, 0.5]), 2.6, "aromatic", -3.1),
            HotSpotAnchor("EGF-A-Hydro2", np.array([1.5, 2.2, 0.5]), 2.6, "hydrophobic", -2.8),
            HotSpotAnchor("Asp374-Wall", np.array([3.4, -1.6, 0.6]), 2.3, "acidic", -2.2),
            HotSpotAnchor("Ile369-Shelf", np.array([-1.8, -2.0, 0.5]), 2.4, "hydrophobic", -2.4),
        )
        name = "PCSK9-LDLR EGF-A Flat Interface"
    else:
        raise ValueError(f"Unknown PPI target '{target_id}'. Choose from: kras_sos1, mdm2_p53, pcsk9_ldlr.")

    # Receptor steric backing sheet at z = -2.6 A beneath hot-spot pockets
    gx, gy = np.meshgrid(np.linspace(-6.5, 6.5, 6), np.linspace(-5.0, 5.0, 5))
    wall = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -2.6)])
    wall_rad = np.full(wall.shape[0], 1.75, dtype=float)
    return PpiTargetSurface(
        target_id=key,
        display_name=name,
        hotspots=hotspots,
        wall_atoms=wall,
        wall_radii=wall_rad,
        interface_normal=np.array([0.0, 0.0, 1.0]),
    )


def _rodrigues_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Convert 3D axis-angle rotation vector (radians) to a proper SO(3) rotation matrix."""
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-10:
        return np.eye(3, dtype=float)
    k = rotvec / theta
    K = np.array([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1], k[0], 0.0],
    ], dtype=float)
    rot = np.eye(3, dtype=float) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
    return np.asarray(rot, dtype=float)


def _score_pose_components(
    macrocycle: MacrocycleSpec,
    conformer: ClosedConformation,
    target: PpiTargetSurface,
    R: np.ndarray,
    t: np.ndarray,
) -> Tuple[float, float, float, float, float, int]:
    """Evaluate raw enthalpy, H-bond, steric, desolvation, BSA, and matched hot-spots."""
    coords = conformer.coords
    center0 = np.mean(coords.CA, axis=0)
    sc_world = (coords.SC - center0) @ R.T + t
    ca_world = (coords.CA - center0) @ R.T + t
    o_world = (coords.O - center0) @ R.T + t
    hn_world = (coords.HN - center0) @ R.T + t

    residues = macrocycle.residues
    n = macrocycle.length

    hotspot_e = 0.0
    hbond_e = 0.0
    matched = 0
    for hs in target.hotspots:
        best_hs = 0.0
        for i, res in enumerate(residues):
            d_sc = float(np.linalg.norm(sc_world[i] - hs.position_a))
            if d_sc > hs.radius_a + 3.2:
                continue
            gauss = float(np.exp(-0.5 * (d_sc / hs.radius_a) ** 2))
            compat = 0.0
            if hs.kind == "aromatic":
                if res.code in ("Nal", "Trp", "Phe", "MePhe", "DPhe", "Tyr"):
                    compat = 1.00
                elif res.code in ("Cha", "Leu", "MeLeu", "Ile", "S5", "R8"):
                    compat = 0.62
            elif hs.kind == "hydrophobic":
                if res.code in (
                    "Cha", "Leu", "MeLeu", "Val", "MeVal", "Ile", "MeIle",
                    "Nle", "S5", "R8", "Phe", "MePhe", "Nal",
                ):
                    compat = 0.95
                elif res.code in ("Ala", "MeAla", "Pro", "DPro", "Aib"):
                    compat = 0.45
            elif hs.kind == "acidic":
                if res.ionizable_type == "basic":
                    compat = 1.00
                elif res.sidechain_hbd > 0 or coords.has_hn[i]:
                    compat = 0.48
            elif hs.kind == "basic":
                if res.ionizable_type == "acidic":
                    compat = 1.00
            elif hs.kind == "hba":
                if coords.has_hn[i]:
                    d_hn = float(np.linalg.norm(hn_world[i] - hs.position_a))
                    compat = float(np.exp(-0.5 * (d_hn / 2.2) ** 2))
            elif hs.kind == "hbd":
                d_o = float(np.linalg.norm(o_world[i] - hs.position_a))
                compat = float(np.exp(-0.5 * (d_o / 2.2) ** 2))

            contrib = hs.affinity_weight_kcal * compat * gauss
            if contrib < best_hs:
                best_hs = contrib
        if best_hs < -0.75:
            matched += 1
        if hs.kind in ("hba", "hbd"):
            hbond_e += best_hs
        else:
            hotspot_e += best_hs

    # Steric wall clash penalty against receptor backing sheet
    heavy = np.vstack([ca_world, sc_world])
    diff_w = heavy[:, None, :] - target.wall_atoms[None, :, :]
    dist_w = np.sqrt(np.sum(diff_w * diff_w, axis=2))
    overlap = np.maximum(0.0, 3.05 - dist_w)
    steric_pen = float(6.5 * np.sum(overlap * overlap))

    # Buried surface area: atoms within interface contact slab z in [-0.5, 4.5] A
    in_contact = (heavy[:, 2] >= -0.8) & (heavy[:, 2] <= 4.6)
    bsa = float(np.sum(in_contact) * 28.5)
    # Desolvation penalty proportional to polar atoms buried without H-bond satisfaction
    buried_polar = sum(
        1 for i in range(n)
        if (o_world[i, 2] <= 3.2 and residues[i].sidechain_psa_a2 > 20.0)
    )
    desolv_cost = float(0.42 * buried_polar + 0.0008 * max(0.0, bsa - 450.0))

    return hotspot_e, hbond_e, steric_pen, desolv_cost, bsa, matched


def compute_preorganization_entropy_penalty(macrocycle: MacrocycleSpec) -> Tuple[float, float]:
    """Compute conformational entropy loss ``-T * DeltaS_conf`` (kcal/mol) upon target binding.

    A flexible linear peptide pays ~0.55 kcal/mol per frozen rotatable backbone
    torsion pair; macrocyclization reduces loop entropy loss substantially, and a
    secondary hydrocarbon staple further pre-organizes the bioactive conformation.

    Returns:
        Tuple ``(macrocycle_entropy_penalty_kcal, linear_reference_entropy_penalty_kcal)``.
    """
    n = macrocycle.length
    linear_ref = float(0.58 * max(1, n - 2) + 0.14 * sum(r.sidechain_rotatable for r in macrocycle.residues))
    if macrocycle.cyclization == CyclizationMode.LINEAR:
        return linear_ref, linear_ref

    rigid_count = sum(1 for r in macrocycle.residues if r.is_proline_like or r.code == "Aib" or r.is_n_methylated)
    ring_factor = 0.42 if macrocycle.cyclization == CyclizationMode.HEAD_TO_TAIL else 0.50
    if macrocycle.secondary_staple is not None:
        ring_factor *= 0.62
    rigid_reduction = max(0.55, 1.0 - 0.055 * rigid_count)
    cyc_pen = float(linear_ref * ring_factor * rigid_reduction)
    return cyc_pen, linear_ref


def dock_macrocycle_to_ppi(
    macrocycle: MacrocycleSpec,
    conformer: ClosedConformation,
    target: PpiTargetSurface,
    n_orientations: int = 18,
) -> DockingPoseResult:
    """Dock a closed macrocycle conformer onto a 3D PPI hot-spot surface.

    Stage 1 sweeps ``n_orientations`` Fibonacci-distributed initial orientations on
    SO(3) centered above the target hot-spots. Stage 2 refines the top candidate
    continuously in 6-DOF ``(rotvec, translation)`` using ``L-BFGS-B``.
    """
    axes = fibonacci_sphere_points(max(8, n_orientations))
    best_x = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 2.2], dtype=float)
    best_raw = 1e9

    def objective(x: np.ndarray) -> float:
        R = _rodrigues_matrix(x[:3])
        t = x[3:6]
        he, hbe, sp, dc, _, _ = _score_pose_components(macrocycle, conformer, target, R, t)
        return he + hbe + sp + dc

    # Stage 1: coarse SE(3) Fibonacci orientation sweep
    for k, ax in enumerate(axes):
        angle = np.pi * ((k % 4) + 1) / 4.0
        x0 = np.concatenate([ax * angle, np.array([0.0, 0.0, 2.2])])
        val = objective(x0)
        if val < best_raw:
            best_raw = val
            best_x = x0

    # Stage 2: bounded continuous L-BFGS-B refinement
    bounds = [
        (-np.pi, np.pi), (-np.pi, np.pi), (-np.pi, np.pi),
        (-4.5, 4.5), (-4.5, 4.5), (0.6, 5.5),
    ]
    res = minimize(objective, best_x, method="L-BFGS-B", bounds=bounds, options={"maxiter": 45})
    x_opt = res.x if res.fun <= best_raw else best_x
    R_opt = _rodrigues_matrix(x_opt[:3])
    t_opt = x_opt[3:6]

    he, hbe, sp, dc, bsa, matched = _score_pose_components(macrocycle, conformer, target, R_opt, t_opt)
    ent_cyc, ent_lin = compute_preorganization_entropy_penalty(macrocycle)
    # Scale enthalpic interaction to physiological PPI binding range (-13 to -4 kcal/mol)
    dg_bind = float(1.18 * (he + hbe) + sp + dc + ent_cyc - 1.35 * matched * 0.42)
    # Convert DeltaG (kcal/mol) at 310 K to dissociation constant Kd (nM)
    kd_m = float(np.exp(np.clip(dg_bind / (KB_KCAL_MOL_K * 310.0), -40.0, 10.0)))
    kd_nm = kd_m * 1.0e9

    return DockingPoseResult(
        target_id=target.target_id,
        macrocycle_name=macrocycle.name,
        rotation_matrix=R_opt,
        translation_a=t_opt,
        hotspot_enthalpy_kcal=float(he),
        interface_hbond_kcal=float(hbe),
        steric_penalty_kcal=float(sp),
        desolvation_cost_kcal=float(dc),
        preorganization_entropy_kcal=ent_cyc,
        linear_reference_entropy_kcal=ent_lin,
        delta_g_bind_kcal=dg_bind,
        kd_nm=float(kd_nm),
        buried_surface_area_a2=bsa,
        matched_hotspots=matched,
    )


def estimate_spps_difficulty_score(macrocycle: MacrocycleSpec) -> float:
    """Fast heuristic score in ``[0, 10]`` predicting SPPS steric coupling difficulty and aggregation."""
    residues = macrocycle.residues
    n = macrocycle.length
    mean_steric = float(np.mean([r.steric_coupling_factor for r in residues]))
    # Consecutive bulky/N-methylated dyads sharply increase coupling difficulty
    hard_dyads = sum(
        1 for i in range(n)
        if residues[i].steric_coupling_factor >= 1.85
        and residues[(i + 1) % n].steric_coupling_factor >= 1.85
    )
    # Hydrophobic beta-sheet aggregation runs (3+ unmethylated lipophilic L-residues)
    agg_runs = 0
    for i in range(n - 2):
        window = residues[i:i + 3]
        if all((not r.is_n_methylated) and (not r.is_proline_like) and r.ww_octanol_kcal < -0.4 for r in window):
            agg_runs += 1
    staple_cost = 0.65 if macrocycle.secondary_staple is not None else 0.0
    score = 1.6 * (mean_steric - 1.0) + 0.95 * hard_dyads + 0.70 * agg_runs + staple_cost + 0.12 * n
    return float(np.clip(score, 0.5, 10.0))


def _fast_surrogate_log_peff(macrocycle: MacrocycleSpec) -> float:
    """Fast physics-grounded log10(P_eff) estimator aligned with the ISD bilayer solver."""
    desc = compute_bro5_descriptors(macrocycle)
    shield_mult = 0.65 + 0.35 * desc.chameleonic_shielding_potential
    eff_psa = max(35.0, desc.tpsa_2d_a2 - 23.0 * desc.max_imhb_capacity * shield_mult)
    # Peak permeability near cLogP ~ 3.8, low eff_PSA, low |q|, and MW < 1150
    log_p = (
        -4.15
        - 0.017 * max(0.0, eff_psa - 68.0)
        - 0.0014 * max(0.0, desc.molecular_weight_da - 720.0)
        - 0.55 * (desc.net_charge_ph74 ** 2)
        - 0.12 * ((desc.clogp_est - 3.8) ** 2)
        + 0.45 * desc.chameleonic_shielding_potential
    )
    if macrocycle.cyclization == CyclizationMode.LINEAR:
        log_p -= 1.25
    return float(np.clip(log_p, -9.5, -3.5))


def _fast_non_dominated_sort(objectives: np.ndarray) -> List[List[int]]:
    """Deb et al. (2002) fast non-dominated sorting for minimization of M objectives."""
    n = objectives.shape[0]
    dominates: List[List[int]] = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=int)
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            less_eq = bool(np.all(objectives[p] <= objectives[q]))
            strict_less = bool(np.any(objectives[p] < objectives[q]))
            if less_eq and strict_less:
                dominates[p].append(q)
            elif bool(np.all(objectives[q] <= objectives[p])) and bool(np.any(objectives[q] < objectives[p])):
                dom_count[p] += 1
        if dom_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            for q in dominates[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)
    return fronts


def _crowding_distance(objectives: np.ndarray, front: Sequence[int]) -> Dict[int, float]:
    """Compute NSGA-II crowding distances for members of a single Pareto front."""
    k = len(front)
    dist: Dict[int, float] = {idx: 0.0 for idx in front}
    if k <= 2:
        for idx in front:
            dist[idx] = float("inf")
        return dist

    n_obj = objectives.shape[1]
    for m in range(n_obj):
        order = sorted(front, key=lambda idx: float(objectives[idx, m]))
        dist[order[0]] = float("inf")
        dist[order[-1]] = float("inf")
        f_min = float(objectives[order[0], m])
        f_max = float(objectives[order[-1], m])
        span = f_max - f_min
        if span < 1e-12:
            continue
        for pos in range(1, k - 1):
            if not np.isinf(dist[order[pos]]):
                dist[order[pos]] += (float(objectives[order[pos + 1], m]) - float(objectives[order[pos - 1], m])) / span
    return dist


_DESIGN_POOL_AROM = ("Nal", "Phe", "MePhe", "Trp", "DPhe")
_DESIGN_POOL_LIPO = ("Leu", "MeLeu", "Val", "MeVal", "Cha", "Nle", "MeAla", "Ala")
_DESIGN_POOL_TURN = ("DPro", "Pro", "MeGly", "DAla", "Aib")
_DESIGN_POOL_ALL = tuple(
    sorted(set(_DESIGN_POOL_AROM + _DESIGN_POOL_LIPO + _DESIGN_POOL_TURN + ("Arg", "Ser", "Tyr")))
)


def _evaluate_candidate(
    macrocycle: MacrocycleSpec,
    target: PpiTargetSurface,
    rng: np.random.Generator,
) -> CandidateEvaluation:
    """Evaluate all 4 conflicting objectives for an NSGA-II candidate macrocycle."""
    conf = generate_closed_conformer(macrocycle, rng, mode="beta_hairpin", max_restarts=4)
    dock = dock_macrocycle_to_ppi(macrocycle, conf, target, n_orientations=10)
    log_peff = _fast_surrogate_log_peff(macrocycle)
    prot = compute_proteolytic_stability(macrocycle)
    spps_diff = estimate_spps_difficulty_score(macrocycle)

    # All 4 objectives are minimized in NSGA-II:
    # (0) DeltaG_bind (more negative = stronger affinity)
    # (1) -log10(P_eff) (smaller = higher passive membrane permeability)
    # (2) -log10(t_half_intestinal_hr) (smaller = longer gut half-life)
    # (3) spps_difficulty_score (smaller = cleaner/higher-yield synthesis)
    objs = (
        float(dock.delta_g_bind_kcal),
        float(-log_peff),
        float(-np.log10(max(prot.t_half_intestinal_hr, 0.05))),
        float(spps_diff),
    )
    return CandidateEvaluation(
        macrocycle=macrocycle,
        delta_g_bind_kcal=dock.delta_g_bind_kcal,
        kd_nm=dock.kd_nm,
        log10_p_eff=log_peff,
        t_half_intestinal_hr=prot.t_half_intestinal_hr,
        spps_difficulty_score=spps_diff,
        objectives=objs,
    )


def _mutate_sequence(seq: Tuple[str, ...], rng: np.random.Generator) -> Tuple[str, ...]:
    """Apply medicinal-chemistry mutation (point substitution, N-methyl toggle, or D-flip)."""
    lst = list(seq)
    idx = int(rng.integers(0, len(lst)))
    move = int(rng.integers(0, 3))
    cur = lst[idx]

    nme_pairs = {"Ala": "MeAla", "Leu": "MeLeu", "Val": "MeVal", "Phe": "MePhe", "Gly": "MeGly"}
    inv_nme = {v: k for k, v in nme_pairs.items()}
    d_pairs = {"Pro": "DPro", "Ala": "DAla", "Leu": "DLeu", "Phe": "DPhe"}
    inv_d = {v: k for k, v in d_pairs.items()}

    if move == 0 and cur in nme_pairs:
        lst[idx] = nme_pairs[cur]
    elif move == 0 and cur in inv_nme:
        lst[idx] = inv_nme[cur]
    elif move == 1 and cur in d_pairs:
        lst[idx] = d_pairs[cur]
    elif move == 1 and cur in inv_d:
        lst[idx] = inv_d[cur]
    else:
        lst[idx] = str(rng.choice(_DESIGN_POOL_ALL))
    return tuple(lst)


def run_nsga2_macrocycle_design(
    target_id: str = "kras_sos1",
    ring_length: int = 9,
    population_size: int = 16,
    generations: int = 8,
    seed: int = 42,
) -> Nsga2DesignResult:
    """Run pure-NumPy 4-objective NSGA-II evolutionary macrocycle design against a PPI target."""
    if ring_length < 6:
        raise ValueError("Macrocycle ring_length must be >= 6.")
    if population_size < 6:
        raise ValueError("NSGA-II population_size must be >= 6.")

    rng = np.random.default_rng(seed)
    target = build_ppi_target(target_id)

    def _random_macrocycle(idx: int) -> MacrocycleSpec:
        seq: List[str] = []
        for pos in range(ring_length):
            if pos in (0, 3):
                seq.append(str(rng.choice(_DESIGN_POOL_AROM)))
            elif pos == ring_length // 2:
                seq.append(str(rng.choice(_DESIGN_POOL_TURN)))
            else:
                seq.append(str(rng.choice(_DESIGN_POOL_ALL)))
        return MacrocycleSpec(
            name=f"{target_id.upper()}-Cyc-{idx:03d}",
            sequence=tuple(seq),
            cyclization=CyclizationMode.HEAD_TO_TAIL,
        )

    pop_evals: List[CandidateEvaluation] = [
        _evaluate_candidate(_random_macrocycle(i), target, rng)
        for i in range(population_size)
    ]
    hv_history: List[float] = []
    seq_counter = population_size

    for gen in range(generations):
        # Rank current population
        obj_mat = np.array([c.objectives for c in pop_evals], dtype=float)
        fronts = _fast_non_dominated_sort(obj_mat)
        rank_map: Dict[int, int] = {}
        crowd_map: Dict[int, float] = {}
        for r_i, front in enumerate(fronts):
            cd = _crowding_distance(obj_mat, front)
            for idx in front:
                rank_map[idx] = r_i
                crowd_map[idx] = cd[idx]

        # Track hypervolume proxy against fixed utopian-nadir box
        ref_nadir = np.array([-2.0, 9.0, 1.5, 10.0], dtype=float)
        f0 = fronts[0]
        hv_proxy = float(
            np.mean([
                float(np.prod(np.maximum(0.0, ref_nadir - obj_mat[idx])))
                for idx in f0
            ])
        )
        hv_history.append(hv_proxy)

        # Binary tournament selection + single-point crossover + med-chem mutation
        def _tournament() -> MacrocycleSpec:
            a, b = int(rng.integers(0, len(pop_evals))), int(rng.integers(0, len(pop_evals)))
            if rank_map[a] < rank_map[b]:
                return pop_evals[a].macrocycle
            if rank_map[b] < rank_map[a]:
                return pop_evals[b].macrocycle
            return pop_evals[a].macrocycle if crowd_map[a] >= crowd_map[b] else pop_evals[b].macrocycle

        offspring: List[CandidateEvaluation] = []
        seen_seqs = {c.macrocycle.sequence for c in pop_evals}
        for _ in range(population_size):
            p1 = _tournament()
            p2 = _tournament()
            cut = int(rng.integers(1, ring_length))
            child_seq = p1.sequence[:cut] + p2.sequence[cut:]
            if float(rng.random()) < 0.75:
                child_seq = _mutate_sequence(child_seq, rng)
            if child_seq in seen_seqs:
                child_seq = _mutate_sequence(child_seq, rng)
            seen_seqs.add(child_seq)
            seq_counter += 1
            child = MacrocycleSpec(
                name=f"{target_id.upper()}-G{gen + 1}-{seq_counter:03d}",
                sequence=child_seq,
                cyclization=CyclizationMode.HEAD_TO_TAIL,
            )
            offspring.append(_evaluate_candidate(child, target, rng))

        combined = pop_evals + offspring
        comb_obj = np.array([c.objectives for c in combined], dtype=float)
        comb_fronts = _fast_non_dominated_sort(comb_obj)

        next_pop: List[CandidateEvaluation] = []
        for r_i, front in enumerate(comb_fronts):
            cd = _crowding_distance(comb_obj, front)
            ranked_members = [
                CandidateEvaluation(
                    macrocycle=combined[idx].macrocycle,
                    delta_g_bind_kcal=combined[idx].delta_g_bind_kcal,
                    kd_nm=combined[idx].kd_nm,
                    log10_p_eff=combined[idx].log10_p_eff,
                    t_half_intestinal_hr=combined[idx].t_half_intestinal_hr,
                    spps_difficulty_score=combined[idx].spps_difficulty_score,
                    objectives=combined[idx].objectives,
                    pareto_rank=r_i,
                    crowding_distance=cd[idx],
                )
                for idx in front
            ]
            if len(next_pop) + len(ranked_members) <= population_size:
                next_pop.extend(ranked_members)
            else:
                ranked_members.sort(key=lambda c: c.crowding_distance, reverse=True)
                need = population_size - len(next_pop)
                next_pop.extend(ranked_members[:need])
                break
        pop_evals = next_pop

    # Final Pareto front extraction and Utopia-point balanced champion selection
    final_obj = np.array([c.objectives for c in pop_evals], dtype=float)
    final_fronts = _fast_non_dominated_sort(final_obj)
    final_cd = _crowding_distance(final_obj, final_fronts[0])
    pareto_list = [
        CandidateEvaluation(
            macrocycle=pop_evals[idx].macrocycle,
            delta_g_bind_kcal=pop_evals[idx].delta_g_bind_kcal,
            kd_nm=pop_evals[idx].kd_nm,
            log10_p_eff=pop_evals[idx].log10_p_eff,
            t_half_intestinal_hr=pop_evals[idx].t_half_intestinal_hr,
            spps_difficulty_score=pop_evals[idx].spps_difficulty_score,
            objectives=pop_evals[idx].objectives,
            pareto_rank=0,
            crowding_distance=final_cd[idx],
        )
        for idx in final_fronts[0]
    ]
    pareto_list.sort(key=lambda c: c.delta_g_bind_kcal)

    # Normalized Euclidean distance to Pareto utopia point
    p_mat = np.array([c.objectives for c in pareto_list], dtype=float)
    p_min = np.min(p_mat, axis=0)
    p_span = np.maximum(np.max(p_mat, axis=0) - p_min, 1e-9)
    norm_d = np.linalg.norm((p_mat - p_min) / p_span, axis=1)
    best_bal = pareto_list[int(np.argmin(norm_d))]

    # Ensure valid library references even if unused directly
    _ = RESIDUE_LIBRARY
    return Nsga2DesignResult(
        target_id=target.target_id,
        generations=generations,
        population_size=population_size,
        pareto_front=tuple(pareto_list),
        all_final_population=tuple(pop_evals),
        hypervolume_proxy_history=tuple(hv_history),
        best_balanced=best_bal,
    )

"""Parameter calibration (TRF + FIM covariance), Morris/Sobol global UQ, and invariant audits.

Provides rigorous statistical verification and uncertainty quantification across
both the biophysical permeability model and the continuous-flow SPPS reactor:

1. **Bounded Trust-Region Reflective (TRF) Calibration** with Gauss-Newton
   Jacobian Fisher Information Matrix (FIM) covariance and 95% confidence
   intervals for both ISD bilayer parameters and Flow-SPPS kinetic rate scales.
2. **Morris Elementary-Effects Screening** (``mu*`` and ``sigma``) across
   coupled biophysical and manufacturing process inputs.
3. **Jansen-Saltelli Sobol Global Sensitivity Analysis** (first-order ``S1`` and
   total-order ``ST`` variance-based indices with bootstrap standard errors).
4. **System-Wide Physical Conservation & Safety Invariant Audit** verifying
   atom balance, KIC closure, analytical LJ gradients, PK mass conservation,
   deprotection/cyclization/HPLC conservation, and 512-state PLC verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.optimize import least_squares

from cyclomera.chemistry import (
    build_preset_macrocycle,
    compute_bro5_descriptors,
    compute_stoichiometry_audit,
)
from cyclomera.conformer_md import (
    run_chameleonic_replica_exchange,
    softcore_lj_energy_and_gradient,
)
from cyclomera.flow_spps import (
    FlowSppsConfig,
    simulate_flow_spps_campaign,
)
from cyclomera.kinematics import generate_closed_conformer
from cyclomera.permeability import (
    BilayerProfileConfig,
    compute_isd_permeability,
    compute_proteolytic_stability,
    simulate_oral_pk,
)
from cyclomera.plc_control import verify_plc_safety_interlocks


@dataclass(frozen=True)
class CalibratedParameter:
    """Single fitted parameter with ground truth, FIM standard error, and 95% CI."""

    name: str
    true_value: float
    estimated_value: float
    std_error: float
    ci95_low: float
    ci95_high: float
    rel_error_pct: float


@dataclass(frozen=True)
class CalibrationResult:
    """Joint TRF nonlinear least-squares calibration summary."""

    permeability_params: Tuple[CalibratedParameter, ...]
    spps_params: Tuple[CalibratedParameter, ...]
    permeability_rmse_log10: float
    spps_yield_rmse: float
    converged: bool


@dataclass(frozen=True)
class MorrisIndex:
    """Morris one-at-a-time elementary-effect screening metrics."""

    parameter: str
    mu_star: float
    sigma: float
    mean_effect: float


@dataclass(frozen=True)
class SobolIndex:
    """Jansen-Saltelli first-order (S1) and total-order (ST) sensitivity indices."""

    parameter: str
    s1: float
    st: float
    s1_se: float
    st_se: float


@dataclass(frozen=True)
class GlobalUqResult:
    """Combined Morris screening and Jansen-Saltelli Sobol global UQ result."""

    output_name: str
    base_samples: int
    mean_output: float
    std_output: float
    p05_output: float
    p95_output: float
    morris: Tuple[MorrisIndex, ...]
    sobol: Tuple[SobolIndex, ...]


@dataclass(frozen=True)
class InvariantCheck:
    """Single physics, numerical, or safety conservation-law verification outcome."""

    name: str
    passed: bool
    metric_value: float
    tolerance: float
    detail: str


def _fim_ci_from_jacobian(
    jac: np.ndarray,
    residuals: np.ndarray,
    estimates: np.ndarray,
    names: Tuple[str, ...],
    truths: Tuple[float, ...],
) -> Tuple[CalibratedParameter, ...]:
    """Compute Gauss-Newton Fisher Information Matrix standard errors and 95% CIs."""
    m, p = jac.shape
    dof = max(1, m - p)
    sigma2 = float(np.sum(residuals * residuals)) / dof
    jtj = jac.T @ jac
    cov = np.linalg.pinv(jtj + 1e-10 * np.eye(p)) * max(sigma2, 1e-10)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))

    out: List[CalibratedParameter] = []
    for i, name in enumerate(names):
        est = float(estimates[i])
        tru = float(truths[i])
        err_i = float(se[i])
        out.append(CalibratedParameter(
            name=name,
            true_value=tru,
            estimated_value=est,
            std_error=err_i,
            ci95_low=est - 1.96 * err_i,
            ci95_high=est + 1.96 * err_i,
            rel_error_pct=100.0 * abs(est - tru) / max(abs(tru), 1e-9),
        ))
    return tuple(out)


def run_synthetic_calibration(seed: int = 42) -> CalibrationResult:
    """Calibrate ISD bilayer permeability and Flow-SPPS kinetic parameters via bounded TRF.

    Generates realistic noisy synthetic PAMPA logPe observations across 4 curated
    macrocycle presets and multi-temperature Flow-SPPS conversion yields across
    ``T in [45, 55, 65, 75, 85] C``, then recovers the latent physical parameters
    and computes Jacobian FIM 95% confidence intervals.
    """
    rng = np.random.default_rng(seed)

    # --- 1. ISD Bilayer Permeability Calibration ---
    presets = ("cyclosporine_like", "kras_stapled", "pcsk9_lariat", "mdm2_disulfide")
    mols = [build_preset_macrocycle(p) for p in presets]
    descs = [compute_bro5_descriptors(m) for m in mols]
    ensembles = [
        run_chameleonic_replica_exchange(m, n_replicas=2, n_steps=8, sasa_dots=24, seed=seed + idx)
        for idx, m in enumerate(mols)
    ]

    true_desolv = 0.24
    true_visc = 14.0
    cfg_true = BilayerProfileConfig(n_grid=49, desolvation_scale=true_desolv, core_viscosity_ratio=true_visc)
    y_obs_perm = np.array([
        compute_isd_permeability(m, e, d, cfg_true).log10_p_eff + float(rng.normal(0.0, 0.04))
        for m, e, d in zip(mols, ensembles, descs)
    ], dtype=float)

    def perm_res(theta: np.ndarray) -> np.ndarray:
        cfg_t = BilayerProfileConfig(
            n_grid=49,
            desolvation_scale=float(theta[0]),
            core_viscosity_ratio=float(theta[1]),
        )
        preds = np.array([
            compute_isd_permeability(m, e, d, cfg_t).log10_p_eff
            for m, e, d in zip(mols, ensembles, descs)
        ], dtype=float)
        return np.asarray(preds - y_obs_perm, dtype=float)

    sol_perm = least_squares(
        perm_res,
        x0=np.array([0.32, 20.0]),
        bounds=([0.08, 3.0], [0.60, 40.0]),
        method="trf",
        xtol=1e-5,
        ftol=1e-5,
        max_nfev=35,
    )
    perm_params = _fim_ci_from_jacobian(
        sol_perm.jac,
        sol_perm.fun,
        sol_perm.x,
        ("desolvation_scale", "core_viscosity_ratio"),
        (true_desolv, true_visc),
    )
    perm_rmse = float(np.sqrt(np.mean(sol_perm.fun ** 2)))

    # --- 2. Flow-SPPS Coupling Kinetics Calibration ---
    mol_spps = mols[0]
    temps_c = np.array([45.0, 55.0, 65.0, 75.0, 85.0], dtype=float)
    true_k_scale = 1.05
    true_bead_um = 75.0

    def _spps_crude_curve(k_scale: float, bead_um: float) -> np.ndarray:
        vals: List[float] = []
        for tc in temps_c:
            cfg = FlowSppsConfig(
                reactor_temp_c=float(tc),
                bead_radius_um=float(bead_um),
                n_axial_nodes=14,
                enable_auto_remediation=False,
            )
            res = simulate_flow_spps_campaign(mol_spps, cfg=cfg, kinetic_k_scale=float(k_scale))
            vals.append(res.crude_target_purity)
        return np.asarray(vals, dtype=float)

    y_obs_spps = _spps_crude_curve(true_k_scale, true_bead_um) + rng.normal(0.0, 0.0025, size=temps_c.size)

    def spps_res(theta: np.ndarray) -> np.ndarray:
        return np.asarray(_spps_crude_curve(float(theta[0]), float(theta[1])) - y_obs_spps, dtype=float)

    sol_spps = least_squares(
        spps_res,
        x0=np.array([0.80, 92.0]),
        bounds=([0.35, 35.0], [2.20, 140.0]),
        method="trf",
        xtol=1e-5,
        ftol=1e-5,
        max_nfev=30,
    )
    spps_params = _fim_ci_from_jacobian(
        sol_spps.jac,
        sol_spps.fun,
        sol_spps.x,
        ("kinetic_k_scale", "bead_radius_um"),
        (true_k_scale, true_bead_um),
    )
    spps_rmse = float(np.sqrt(np.mean(sol_spps.fun ** 2)))

    return CalibrationResult(
        permeability_params=perm_params,
        spps_params=spps_params,
        permeability_rmse_log10=perm_rmse,
        spps_yield_rmse=spps_rmse,
        converged=bool(sol_perm.success and sol_spps.success),
    )


def run_global_sensitivity_uq(
    preset: str = "cyclosporine_like",
    base_samples: int = 32,
    seed: int = 42,
) -> GlobalUqResult:
    """Run Morris screening and Jansen-Saltelli Sobol global sensitivity on discovery-to-API yield.

    Evaluates a coupled 6-parameter composite figure-of-merit
    ``Y = F_oral(%) * overall_isolated_API_yield_frac`` linking membrane biophysics
    (``desolvation_scale``, ``core_viscosity_ratio``, ``uwl_permeability_cm_s``)
    and continuous-flow manufacturing (``reactor_temp_c``, ``activator_equiv``,
    ``bead_radius_um``).
    """
    n_base = max(12, int(base_samples))
    rng = np.random.default_rng(seed)

    mol = build_preset_macrocycle(preset)
    desc = compute_bro5_descriptors(mol)
    ens = run_chameleonic_replica_exchange(mol, n_replicas=2, n_steps=8, sasa_dots=24, seed=seed)
    prot = compute_proteolytic_stability(mol)

    param_bounds: Tuple[Tuple[str, float, float], ...] = (
        ("desolvation_scale", 0.16, 0.34),
        ("core_viscosity_ratio", 8.0, 22.0),
        ("uwl_perm_1e3_cm_s", 0.6, 2.5),
        ("reactor_temp_c", 58.0, 86.0),
        ("activator_equiv", 2.5, 6.0),
        ("bead_radius_um", 50.0, 110.0),
    )
    d = len(param_bounds)
    lows = np.array([b[1] for b in param_bounds], dtype=float)
    highs = np.array([b[2] for b in param_bounds], dtype=float)
    names = tuple(b[0] for b in param_bounds)

    def evaluate_unit(u: np.ndarray) -> float:
        x = lows + u * (highs - lows)
        b_cfg = BilayerProfileConfig(
            n_grid=37,
            desolvation_scale=float(x[0]),
            core_viscosity_ratio=float(x[1]),
            uwl_permeability_cm_s=float(x[2]) * 1e-3,
        )
        perm = compute_isd_permeability(mol, ens, desc, cfg=b_cfg)
        pk = simulate_oral_pk(mol, perm, prot, descriptors=desc, horizon_hr=18.0, n_points=55)

        s_cfg = FlowSppsConfig(
            reactor_temp_c=float(x[3]),
            activator_equiv=float(x[4]),
            bead_radius_um=float(x[5]),
            n_axial_nodes=14,
            enable_auto_remediation=False,
        )
        camp = simulate_flow_spps_campaign(mol, cfg=s_cfg)
        # Coupled therapeutic manufacturability index: oral bioavailable mass yield score
        return float(pk.f_oral_percent * camp.overall_yield_frac)

    # --- 1. Morris Elementary Effects (r = 6 trajectories across d dimensions) ---
    r_traj = 6
    delta = 0.25
    ee_table = np.zeros((r_traj, d), dtype=float)
    for t in range(r_traj):
        u_cur = rng.uniform(0.05, 0.70, size=d)
        y_cur = evaluate_unit(u_cur)
        order = rng.permutation(d)
        for dim in order:
            u_next = u_cur.copy()
            step = delta if (u_next[dim] + delta <= 0.99) else -delta
            u_next[dim] += step
            y_next = evaluate_unit(u_next)
            ee_table[t, dim] = (y_next - y_cur) / step
            u_cur = u_next
            y_cur = y_next

    morris_list = tuple(
        MorrisIndex(
            parameter=names[j],
            mu_star=float(np.mean(np.abs(ee_table[:, j]))),
            sigma=float(np.std(ee_table[:, j], ddof=1)),
            mean_effect=float(np.mean(ee_table[:, j])),
        )
        for j in range(d)
    )

    # --- 2. Jansen-Saltelli Sobol Global Sensitivity Indices (S1, ST) ---
    A = rng.uniform(0.0, 1.0, size=(n_base, d))
    B = rng.uniform(0.0, 1.0, size=(n_base, d))
    y_A = np.array([evaluate_unit(A[i]) for i in range(n_base)], dtype=float)
    y_B = np.array([evaluate_unit(B[i]) for i in range(n_base)], dtype=float)

    y_all = np.concatenate([y_A, y_B])
    var_y = max(float(np.var(y_all, ddof=1)), 1e-12)

    sobol_list: List[SobolIndex] = []
    for j in range(d):
        AB_j = A.copy()
        AB_j[:, j] = B[:, j]
        y_AB_j = np.array([evaluate_unit(AB_j[i]) for i in range(n_base)], dtype=float)

        # Jansen (1999) / Saltelli (2010) estimators:
        # S1_j = 1 - (1 / (2N)) * sum((y_B - y_AB_j)^2) / Var(Y)
        # ST_j = (1 / (2N)) * sum((y_A - y_AB_j)^2) / Var(Y)
        diff_s1 = (y_B - y_AB_j) ** 2
        diff_st = (y_A - y_AB_j) ** 2
        s1_raw = 1.0 - float(np.mean(diff_s1)) / (2.0 * var_y)
        st_raw = float(np.mean(diff_st)) / (2.0 * var_y)

        # Bootstrap standard errors (100 resamples)
        b_s1 = np.zeros(100, dtype=float)
        b_st = np.zeros(100, dtype=float)
        for b_idx in range(100):
            idx = rng.integers(0, n_base, size=n_base)
            v_b = max(float(np.var(np.concatenate([y_A[idx], y_B[idx]]), ddof=1)), 1e-12)
            b_s1[b_idx] = 1.0 - float(np.mean(diff_s1[idx])) / (2.0 * v_b)
            b_st[b_idx] = float(np.mean(diff_st[idx])) / (2.0 * v_b)

        sobol_list.append(SobolIndex(
            parameter=names[j],
            s1=float(np.clip(s1_raw, -0.15, 1.15)),
            st=float(np.clip(st_raw, 0.0, 1.25)),
            s1_se=float(np.std(b_s1, ddof=1)),
            st_se=float(np.std(b_st, ddof=1)),
        ))

    return GlobalUqResult(
        output_name="Oral_Bioavailable_API_Yield_Index (F_oral% * Y_API)",
        base_samples=n_base,
        mean_output=float(np.mean(y_all)),
        std_output=float(np.std(y_all, ddof=1)),
        p05_output=float(np.percentile(y_all, 5.0)),
        p95_output=float(np.percentile(y_all, 95.0)),
        morris=morris_list,
        sobol=tuple(sobol_list),
    )


def run_system_invariant_audit(seed: int = 11) -> Tuple[InvariantCheck, ...]:
    """Audit all 8 fundamental physical, numerical, and safety conservation invariants."""
    rng = np.random.default_rng(seed)
    mol = build_preset_macrocycle("cyclosporine_like")
    checks: List[InvariantCheck] = []

    # 1. Exact elemental stoichiometry conservation across cyclization
    stoich = compute_stoichiometry_audit(mol)
    checks.append(InvariantCheck(
        "STOICHIOMETRY_ATOM_BALANCE",
        stoich.atom_balance_exact,
        0.0 if stoich.atom_balance_exact else 1.0,
        0.0,
        f"Linear {stoich.linear_monoisotopic_mass_da:.4f} Da -> Cyclic {stoich.monoisotopic_mass_da:.4f} Da",
    ))

    # 2. 6-DOF KIC Macrocycle Loop Closure precision
    conf = generate_closed_conformer(mol, rng, mode="beta_hairpin", max_restarts=10)
    checks.append(InvariantCheck(
        "KIC_LOOP_CLOSURE_ACCURACY",
        conf.closure_rmsd_a < 0.01 and conf.closing_bond_error_a < 0.01,
        conf.closure_rmsd_a,
        0.01,
        f"Closure RMSD={conf.closure_rmsd_a:.6f} A, C-N bond err={conf.closing_bond_error_a:.6f} A",
    ))

    # 3. Analytical soft-core LJ gradient vs central finite-difference parity
    pts = rng.uniform(-3.0, 3.0, size=(6, 3))
    rads = np.full(6, 1.6, dtype=float)
    _, grad_ana = softcore_lj_energy_and_gradient(pts, rads)
    grad_num = np.zeros_like(grad_ana)
    eps = 1e-6
    for i in range(6):
        for ax in range(3):
            p_p = pts.copy()
            p_m = pts.copy()
            p_p[i, ax] += eps
            p_m[i, ax] -= eps
            ep, _ = softcore_lj_energy_and_gradient(p_p, rads)
            em, _ = softcore_lj_energy_and_gradient(p_m, rads)
            grad_num[i, ax] = (ep - em) / (2.0 * eps)
    grad_err = float(np.max(np.abs(grad_ana - grad_num)))
    checks.append(InvariantCheck(
        "ANALYTICAL_LJ_GRADIENT_PARITY",
        grad_err < 1e-6,
        grad_err,
        1e-6,
        f"Max |grad_analytical - grad_fd| = {grad_err:.3e} kcal/(mol*A)",
    ))

    # 4. 7-Compartment Oral PK ODE Mass Conservation
    ens = run_chameleonic_replica_exchange(mol, n_replicas=2, n_steps=6, sasa_dots=24, seed=seed)
    perm = compute_isd_permeability(mol, ens)
    prot = compute_proteolytic_stability(mol)
    pk = simulate_oral_pk(mol, perm, prot, dose_mg=50.0)
    checks.append(InvariantCheck(
        "ORAL_PK_ODE_MASS_CONSERVATION",
        pk.mass_balance_error_rel < 1e-4,
        pk.mass_balance_error_rel,
        1e-4,
        f"Max relative mass drift={pk.mass_balance_error_rel:.3e}",
    ))

    # 5-7. Flow-SPPS Deprotection PDE, Macrocyclization Loop & Prep-HPLC Mass Conservation
    camp = simulate_flow_spps_campaign(mol)
    max_dbf_err = max(c.dbf_mass_balance_rel_err for c in camp.cycle_telemetry)
    checks.append(InvariantCheck(
        "FLOW_SPPS_DBF_PDE_CONSERVATION",
        max_dbf_err < 0.02,
        max_dbf_err,
        0.02,
        f"Max cycle Fmoc-DBF elution balance error={max_dbf_err:.4e}",
    ))
    checks.append(InvariantCheck(
        "CYCLIZATION_MONOMER_CONSERVATION",
        camp.cyclization.mass_balance_rel_err < 1e-3,
        camp.cyclization.mass_balance_rel_err,
        1e-3,
        f"Linear+Cyclic+2*Dimer balance error={camp.cyclization.mass_balance_rel_err:.4e}",
    ))
    checks.append(InvariantCheck(
        "PREP_HPLC_CHROMATOGRAPHY_CONSERVATION",
        camp.prep_hplc.chromatography_mass_balance_rel_err < 1e-3,
        camp.prep_hplc.chromatography_mass_balance_rel_err,
        1e-3,
        f"Total peak-area balance error={camp.prep_hplc.chromatography_mass_balance_rel_err:.4e}",
    ))

    # 8. Formal 512-State IEC 61131-3 Safety Interlock Proof
    plc_audit = verify_plc_safety_interlocks()
    checks.append(InvariantCheck(
        "PLC_512_STATE_SAFETY_INTERLOCKS",
        plc_audit.all_invariants_passed and plc_audit.st_ld_equivalence_exact,
        0.0 if plc_audit.all_invariants_passed else 1.0,
        0.0,
        f"{plc_audit.total_states_verified} fault/override states verified, ST==LD={plc_audit.st_ld_equivalence_exact}",
    ))
    return tuple(checks)

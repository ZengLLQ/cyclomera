"""Inhomogeneous Solubility-Diffusion (ISD) membrane permeability and oral PK/ADME engine.

Couples chameleonic conformational ensembles across a continuous lipid-bilayer
dielectric profile ``epsilon(z)`` to solve:

1. **Boltzmann-coupled transfer free-energy profile** ``DeltaG(z)`` across
   ``z in [-24, +24] A`` (bulk water -> polar headgroups -> hydrocarbon tail core).
2. **Inhomogeneous Solubility-Diffusion (ISD) integral**:
   ``1 / P_eff = integral_{-L/2}^{+L/2} exp(beta * DeltaG(z)) / D(z) dz``
   combined in series with the Unstirred Water Layer (UWL) resistance.
3. **Assay translation**: PAMPA passive logPe, MDCK-MDR1 / Caco-2 directional
   ``P_app(A->B)``, ``P_app(B->A)``, and Michaelis-Menten P-gp efflux ratio ``ER``.
4. **Gastrointestinal proteolytic stability**: cleavage-site enzyme kinetics
   (pepsin, trypsin, chymotrypsin, elastase) attenuated by N-methylation,
   D-stereochemistry, and macrocycle ring steric shielding.
5. **7-Compartment ACAT-style Gastrointestinal & Systemic PK ODE** solved with
   adaptive ``scipy.integrate.solve_ivp`` (RK45/BDF) computing fraction absorbed
   ``F_a``, gut availability ``F_g``, hepatic availability ``F_h``, total oral
   bioavailability ``F_oral = F_a * F_g * F_h``, ``C_max``, ``T_max``, and ``AUC``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import solve_ivp, trapezoid

from cyclomera.chemistry import (
    Bro5Descriptors,
    CyclizationMode,
    MacrocycleSpec,
    compute_bro5_descriptors,
)
from cyclomera.conformer_md import (
    ChameleonicEnsembleResult,
    KB_KCAL_MOL_K,
    MEMBRANE_DIELECTRIC,
    WATER_DIELECTRIC,
)


@dataclass(frozen=True)
class BilayerProfileConfig:
    """Biophysical parameters of the POPC/DOPC phospholipid bilayer model."""

    half_thickness_a: float = 24.0
    n_grid: int = 97
    headgroup_center_a: float = 17.0
    transition_width_a: float = 3.2
    bulk_water_diffusivity_cm2_s: float = 4.2e-6
    core_viscosity_ratio: float = 14.0
    uwl_permeability_cm_s: float = 1.5e-3
    temperature_k: float = 310.0
    desolvation_scale: float = 0.24
    charge_born_penalty_kcal: float = 8.5


@dataclass(frozen=True)
class BilayerPermeabilityResult:
    """ISD bilayer profile and cellular assay permeability predictions."""

    z_grid_a: np.ndarray
    dielectric_profile: np.ndarray
    dg_transfer_kcal: np.ndarray
    diffusivity_cm2_s: np.ndarray
    local_resistance_s_cm2: np.ndarray
    dg_barrier_kcal: float
    p_eff_intrinsic_cm_s: float
    p_app_pampa_cm_s: float
    log10_p_eff: float
    p_app_ab_cm_s: float
    p_app_ba_cm_s: float
    efflux_ratio: float
    pgp_substrate_score: float


@dataclass(frozen=True)
class ProteolysisResult:
    """Gastrointestinal and plasma enzymatic cleavage kinetic profile."""

    k_gastric_per_hr: float
    k_intestinal_per_hr: float
    k_plasma_per_hr: float
    t_half_gastric_hr: float
    t_half_intestinal_hr: float
    t_half_plasma_hr: float
    vulnerable_sites: int
    shielding_factor: float


@dataclass(frozen=True)
class OralPkResult:
    """7-compartment gastrointestinal + systemic PK trajectory and oral bioavailability."""

    time_hr: np.ndarray
    stomach_mg: np.ndarray
    duodenum_mg: np.ndarray
    jejunum_mg: np.ndarray
    ileum_mg: np.ndarray
    portal_mg: np.ndarray
    central_conc_ng_ml: np.ndarray
    peripheral_mg: np.ndarray
    dose_mg: float
    fa_absorbed: float
    fg_gut_escape: float
    fh_hepatic_escape: float
    f_oral_percent: float
    c_max_ng_ml: float
    t_max_hr: float
    auc_ng_hr_ml: float
    mass_balance_error_rel: float


def lipid_bilayer_dielectric(z_a: np.ndarray, cfg: BilayerProfileConfig) -> np.ndarray:
    """Compute smooth symmetric phospholipid bilayer dielectric profile ``epsilon(z)``.

    Transitions via a hyperbolic tangent from bulk water (``78.4`` at ``|z| > 22 A``)
    through the ester/headgroup interface (``~28`` near ``|z| = 17 A``) into the
    hydrophobic hydrocarbon core (``2.5`` for ``|z| < 10 A``).
    """
    abs_z = np.abs(z_a)
    sig = 0.5 * (1.0 + np.tanh((abs_z - cfg.headgroup_center_a) / cfg.transition_width_a))
    return np.asarray(MEMBRANE_DIELECTRIC + (WATER_DIELECTRIC - MEMBRANE_DIELECTRIC) * sig, dtype=float)


def bilayer_diffusivity(
    z_a: np.ndarray,
    molecular_weight_da: float,
    cfg: BilayerProfileConfig,
) -> np.ndarray:
    """Compute position-dependent Stokes-Einstein transmembrane diffusivity ``D(z)`` (cm^2/s).

    Accounts for molecular-volume hydrodynamic drag ``(MW / 500)^(-0.45)`` and
    local acyl-chain microviscosity peaking in the dense glycerol-ester region
    (``|z| ~ 13 A``) while slightly relaxing at the bilayer midplane (``z = 0``).
    """
    mw_scale = (max(250.0, molecular_weight_da) / 500.0) ** (-0.45)
    d_bulk = cfg.bulk_water_diffusivity_cm2_s * mw_scale
    abs_z = np.abs(z_a)
    # Viscous barrier peaks in the ordered lipid chain neck (~13 A), slight free-volume dip at z=0
    chain_visc = np.exp(-0.5 * ((abs_z - 12.5) / 4.8) ** 2)
    core_visc = 0.55 * np.exp(-0.5 * (abs_z / 7.5) ** 2)
    rel_visc = 1.0 + (cfg.core_viscosity_ratio - 1.0) * np.clip(chain_visc + core_visc, 0.0, 1.25)
    return np.asarray(d_bulk / rel_visc, dtype=float)


def compute_isd_permeability(
    macrocycle: MacrocycleSpec,
    ensemble: ChameleonicEnsembleResult,
    descriptors: Optional[Bro5Descriptors] = None,
    cfg: Optional[BilayerProfileConfig] = None,
) -> BilayerPermeabilityResult:
    """Solve the Boltzmann-coupled Inhomogeneous Solubility-Diffusion (ISD) bilayer integral.

    At every depth ``z`` in ``[-L/2, +L/2]``, evaluates the conformational ensemble
    at local dielectric ``epsilon(z)`` and computes the exact Boltzmann transfer
    free energy relative to bulk water:

    ``DeltaG(z) = -(1/beta) ln[ sum_k w_k(water) exp(-beta * (E_k(z) - E_k(water))) ]``

    plus a Born desolvation barrier for formal net charge at pH 7.4 and an
    interfacial dip capturing favorable partitioning of amphipathic macrocycles
    into the lipid headgroup-acyl boundary.
    """
    cfg = BilayerProfileConfig() if cfg is None else cfg
    desc = compute_bro5_descriptors(macrocycle) if descriptors is None else descriptors
    beta = 1.0 / (KB_KCAL_MOL_K * cfg.temperature_k)

    z_grid = np.linspace(-cfg.half_thickness_a, cfg.half_thickness_a, cfg.n_grid)
    eps_z = lipid_bilayer_dielectric(z_grid, cfg)
    d_z = bilayer_diffusivity(z_grid, desc.molecular_weight_da, cfg)

    # Deduplicated representative conformers from both water and membrane ensembles
    states = list(ensemble.water_ensemble[:12]) + list(ensemble.membrane_ensemble[:12])
    e_water = np.array([s.water_energy.total_kcal for s in states], dtype=float)
    e_w_min = float(np.min(e_water))
    w_water = np.exp(-beta * np.clip(e_water - e_w_min, 0.0, 120.0))
    w_water /= float(np.sum(w_water))

    # Precompute water reference energy breakdown for exact vectorized z-dependent evaluation
    # (ramachandran and vdw are dielectric-invariant and cancel identically in E(z) - E(water))
    dg_z = np.zeros_like(z_grid)
    charge_sq = desc.net_charge_ph74 * desc.net_charge_ph74
    # Interfacial lipophilic partitioning well depth from Wimley-White interface scale
    iface_well = float(np.clip(0.10 * desc.ww_interface_total_kcal, -2.6, 0.4))

    imhb_w_arr = np.array([s.water_energy.imhb_kcal for s in states], dtype=float)
    elec_w_arr = np.array([s.water_energy.electrostatic_kcal for s in states], dtype=float)
    solv_w_arr = np.array([s.water_energy.solvation_kcal for s in states], dtype=float)
    psa_arr = np.array([s.water_energy.sasa.polar_sasa_a2 for s in states], dtype=float)
    apsa_arr = np.array([s.water_energy.sasa.apolar_sasa_a2 for s in states], dtype=float)

    inv_w = 1.0 / WATER_DIELECTRIC
    inv_m = 1.0 / MEMBRANE_DIELECTRIC
    inv_span = inv_m - inv_w
    f_w = 1.0 - inv_w
    f_m = 1.0 - inv_m

    for iz, eps_val in enumerate(eps_z):
        eps_c = max(1.8, float(eps_val))
        inv_e = 1.0 / eps_c
        # Exact dielectric scaling of IMHB, screened Coulomb, and continuum SASA solvation
        hb_frac = float(np.clip((inv_e - inv_w) / inv_span, 0.0, 1.0))
        hb_ratio = (0.75 + 4.15 * hb_frac) / 0.75
        d_imhb = imhb_w_arr * (hb_ratio - 1.0)
        d_elec = elec_w_arr * (WATER_DIELECTRIC / eps_c - 1.0)

        w_wat = float(np.clip(((1.0 - inv_e) - f_m) / (f_w - f_m), 0.0, 1.0))
        sig_pol = w_wat * (-0.052) + (1.0 - w_wat) * (+0.044)
        sig_apol = w_wat * (+0.016) + (1.0 - w_wat) * (-0.010)
        d_solv = (sig_pol * psa_arr + sig_apol * apsa_arr) - solv_w_arr

        de_k = cfg.desolvation_scale * (d_imhb + d_elec + d_solv)

        # Numerically stable log-sum-exp Boltzmann free energy at depth z
        min_de = float(np.min(de_k))
        z_sum = float(np.sum(w_water * np.exp(-beta * np.clip(de_k - min_de, 0.0, 120.0))))
        dg_conf = min_de - (1.0 / beta) * float(np.log(max(z_sum, 1e-300)))

        # Born penalty for formal net charge in low-dielectric bilayer core
        born_factor = (inv_e - inv_w) / inv_span
        dg_born = cfg.charge_born_penalty_kcal * charge_sq * max(0.0, born_factor)

        # Interfacial amphipathic partitioning well near |z| = 15 A
        iface_gauss = float(np.exp(-0.5 * ((abs(float(z_grid[iz])) - 15.0) / 3.8) ** 2))
        # Penalty for excessive molecular size (cavity formation work in ordered lipid chains)
        size_pen = 0.0028 * max(0.0, desc.molecular_weight_da - 650.0) * max(0.0, born_factor)
        # Non-chameleonic linear flexibility entropic drag penalty
        linear_pen = 1.65 * max(0.0, born_factor) if macrocycle.cyclization == CyclizationMode.LINEAR else 0.0

        dg_z[iz] = dg_conf + dg_born + iface_well * iface_gauss + size_pen + linear_pen

    # Enforce exact zero reference in bulk water boundaries
    dg_z -= 0.5 * (dg_z[0] + dg_z[-1])

    # Local transmembrane resistance R(z) = exp(beta * DeltaG(z)) / D(z) in s/cm^2
    # Convert dz from Angstroms to cm (1 A = 1e-8 cm)
    boltz_barrier = np.exp(np.clip(beta * dg_z, -30.0, 45.0))
    local_res = boltz_barrier / d_z
    z_cm = z_grid * 1e-8
    total_res_s_cm = float(trapezoid(local_res, z_cm))
    p_eff = 1.0 / max(total_res_s_cm, 1e-18)

    # Series Unstirred Water Layer (UWL) resistance for PAMPA apparent permeability
    p_pampa = 1.0 / (1.0 / p_eff + 1.0 / cfg.uwl_permeability_cm_s)

    # P-gp efflux propensity model (increases with high MW, high HBA/TPSA, low cLogP)
    pgp_raw = (
        0.0025 * max(0.0, desc.molecular_weight_da - 750.0)
        + 0.009 * max(0.0, ensemble.mean_psa_membrane_a2 - 95.0)
        + 0.25 * max(0.0, float(desc.hbd_total - int(round(ensemble.mean_imhb_membrane))) - 2.0)
        - 0.22 * max(0.0, desc.clogp_est - 2.5)
    )
    pgp_score = float(1.0 / (1.0 + np.exp(-(pgp_raw - 1.1))))
    # Michaelis-Menten active efflux rate relative to passive diffusion
    j_pgp_cm_s = 1.2e-6 * pgp_score
    p_ab = max(1e-10, p_pampa / (1.0 + j_pgp_cm_s / max(p_pampa, 1e-9)))
    p_ba = p_pampa + j_pgp_cm_s
    efflux_ratio = float(p_ba / max(p_ab, 1e-12))

    return BilayerPermeabilityResult(
        z_grid_a=z_grid,
        dielectric_profile=eps_z,
        dg_transfer_kcal=dg_z,
        diffusivity_cm2_s=d_z,
        local_resistance_s_cm2=local_res,
        dg_barrier_kcal=float(np.max(dg_z)),
        p_eff_intrinsic_cm_s=float(p_eff),
        p_app_pampa_cm_s=float(p_pampa),
        log10_p_eff=float(np.log10(max(p_pampa, 1e-15))),
        p_app_ab_cm_s=float(p_ab),
        p_app_ba_cm_s=float(p_ba),
        efflux_ratio=efflux_ratio,
        pgp_substrate_score=pgp_score,
    )


def compute_proteolytic_stability(macrocycle: MacrocycleSpec) -> ProteolysisResult:
    """Predict gastric, intestinal, and plasma proteolytic clearance kinetics.

    Models cleavage-site catalysis by pepsin (gastric), trypsin + chymotrypsin +
    elastase (intestinal), and plasma aminopeptidases/endopeptidases.
    Cleavage rate at scissile bond ``(i -> i+1)`` is suppressed by:
    - Macrocyclization (eliminates exopeptidase termini and locks extended beta-strand
      substrate binding geometry required by serine proteases: ~18x reduction),
    - N-methylation at P1 or P1' (~25x suppression per site),
    - D-amino acid or Aib/Pro flanking (~30x suppression),
    - Secondary hydrocarbon staple (~3.5x additional conformational shielding).
    """
    n = macrocycle.length
    residues = macrocycle.residues
    is_cyclic = macrocycle.cyclization != CyclizationMode.LINEAR
    cyc_shield = 0.055 if is_cyclic else 1.0
    if macrocycle.secondary_staple is not None:
        cyc_shield *= 0.30

    k_gastric = 0.015 if is_cyclic else 0.45  # Exopeptidase + acid hydrolysis baseline (1/hr)
    k_intest = 0.020 if is_cyclic else 0.85
    k_plasma = 0.008 if is_cyclic else 0.35
    vulnerable = 0

    for i in range(n):
        res_p1 = residues[i]
        res_p1p = residues[(i + 1) % n] if is_cyclic else (residues[i + 1] if i + 1 < n else None)

        local_mult = 1.0
        if res_p1.is_d_amino or res_p1.code in ("Pro", "DPro", "Aib"):
            local_mult *= 0.03
        if res_p1.is_n_methylated:
            local_mult *= 0.04
        if res_p1p is not None:
            if res_p1p.is_n_methylated or res_p1p.is_proline_like or res_p1p.is_d_amino:
                local_mult *= 0.05

        site_rate_g = 0.0
        site_rate_i = 0.0
        if "pepsin" in res_p1.protease_tags:
            site_rate_g += 0.90 * local_mult * cyc_shield
        if "trypsin" in res_p1.protease_tags:
            site_rate_i += 1.85 * local_mult * cyc_shield
        if "chymotrypsin" in res_p1.protease_tags:
            site_rate_i += 1.25 * local_mult * cyc_shield
        if "elastase" in res_p1.protease_tags:
            site_rate_i += 0.42 * local_mult * cyc_shield

        if (site_rate_g + site_rate_i) > 0.04:
            vulnerable += 1
        k_gastric += site_rate_g
        k_intest += site_rate_i
        k_plasma += 0.25 * (site_rate_g + site_rate_i)

    ln2 = float(np.log(2.0))
    # Overall shielding factor relative to an unprotected linear peptide (~3.0 1/hr)
    shielding = float(np.clip(1.0 - k_intest / (k_intest + 1.5), 0.0, 0.999))
    return ProteolysisResult(
        k_gastric_per_hr=float(k_gastric),
        k_intestinal_per_hr=float(k_intest),
        k_plasma_per_hr=float(k_plasma),
        t_half_gastric_hr=float(ln2 / max(k_gastric, 1e-6)),
        t_half_intestinal_hr=float(ln2 / max(k_intest, 1e-6)),
        t_half_plasma_hr=float(ln2 / max(k_plasma, 1e-6)),
        vulnerable_sites=vulnerable,
        shielding_factor=shielding,
    )


def simulate_oral_pk(
    macrocycle: MacrocycleSpec,
    permeability: BilayerPermeabilityResult,
    proteolysis: ProteolysisResult,
    descriptors: Optional[Bro5Descriptors] = None,
    dose_mg: float = 50.0,
    horizon_hr: float = 24.0,
    n_points: int = 121,
) -> OralPkResult:
    """Simulate 7-compartment ACAT-like GI absorption and systemic PK via adaptive RK45 ODE.

    Compartments (all state variables in mg so exact total mass conservation holds
    when cumulative degraded/excreted/eliminated sinks are tracked):
        0: Stomach lumen ``A_st``
        1: Duodenum lumen ``A_du``
        2: Jejunum lumen ``A_je``
        3: Ileum lumen ``A_il``
        4: Portal vein / enterocyte transit ``A_po``
        5: Central systemic plasma ``A_c`` (volume ``V_c = 18,000 mL``)
        6: Peripheral tissue ``A_p``
        7: Cumulative degraded + fecal unabsorbed sink ``A_gi_loss``
        8: Cumulative hepatic + systemic eliminated sink ``A_sys_elim``

    Conservation invariant:
        ``sum(y[0..8]) == dose_mg`` at all times ``t in [0, horizon_hr]``.
    """
    desc = compute_bro5_descriptors(macrocycle) if descriptors is None else descriptors

    # Physiological GI transit rates (1/hr)
    k_st_du = 2.0   # ~30 min gastric emptying
    k_du_je = 3.2
    k_je_il = 0.85
    k_il_col = 0.45

    # Convert cellular A->B permeability (cm/s) into effective first-order intestinal absorption rate (1/hr)
    # Using cylindrical intestinal surface-to-volume ratio 2/R_int with R_int = 1.25 cm and plicae factor 2.8
    sa_vol_cm = 2.0 * 2.8 / 1.25
    # Solubility-limited dissolution modifier for very lipophilic macrocycles (cLogP > 5.5)
    sol_factor = float(np.clip(np.exp(-0.45 * max(0.0, desc.clogp_est - 5.2)), 0.08, 1.0))
    k_abs_base = permeability.p_app_ab_cm_s * 3600.0 * sa_vol_cm * sol_factor
    k_abs_du = 0.85 * k_abs_base
    k_abs_je = 1.15 * k_abs_base
    k_abs_il = 0.70 * k_abs_base

    # Enterocyte CYP3A4 gut-wall extraction (higher for large N-methylated lipophilic macrocycles)
    e_gut = float(
        np.clip(
            0.08 + 0.14 * max(0.0, desc.clogp_est - 2.0) / 4.0 + 0.10 * permeability.pgp_substrate_score,
            0.05,
            0.65,
        )
    )
    # Hepatic first-pass extraction
    e_hep = float(np.clip(0.10 + 0.18 * max(0.0, desc.clogp_est - 1.5) / 5.0, 0.06, 0.68))

    k_portal = 6.0  # Rapid portal transit to liver (1/hr)
    k_12 = 0.28     # Central -> peripheral distribution (1/hr)
    k_21 = 0.14     # Peripheral -> central return (1/hr)
    # Systemic elimination (hepatic + renal + plasma proteolysis)
    k_el = float(np.clip(0.055 + 0.22 * e_hep + 0.45 * proteolysis.k_plasma_per_hr, 0.04, 1.5))

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        a_st, a_du, a_je, a_il, a_po, a_c, a_p, _a_gi_loss, _a_elim = y

        d_st = -(k_st_du + proteolysis.k_gastric_per_hr) * a_st
        d_du = k_st_du * a_st - (k_du_je + k_abs_du + proteolysis.k_intestinal_per_hr) * a_du
        d_je = k_du_je * a_du - (k_je_il + k_abs_je + proteolysis.k_intestinal_per_hr) * a_je
        d_il = k_je_il * a_je - (k_il_col + k_abs_il + proteolysis.k_intestinal_per_hr) * a_il

        absorbed_rate = k_abs_du * a_du + k_abs_je * a_je + k_abs_il * a_il
        d_po = (1.0 - e_gut) * absorbed_rate - k_portal * a_po
        d_c = (1.0 - e_hep) * k_portal * a_po - (k_el + k_12) * a_c + k_21 * a_p
        d_p = k_12 * a_c - k_21 * a_p

        d_gi_loss = (
            proteolysis.k_gastric_per_hr * a_st
            + proteolysis.k_intestinal_per_hr * (a_du + a_je + a_il)
            + k_il_col * a_il
            + e_gut * absorbed_rate
        )
        d_elim = e_hep * k_portal * a_po + k_el * a_c
        return np.array([d_st, d_du, d_je, d_il, d_po, d_c, d_p, d_gi_loss, d_elim], dtype=float)

    y0 = np.zeros(9, dtype=float)
    y0[0] = float(dose_mg)
    t_eval = np.linspace(0.0, horizon_hr, n_points)

    sol = solve_ivp(rhs, (0.0, horizon_hr), y0, method="RK45", t_eval=t_eval, rtol=1e-7, atol=1e-9)
    if not sol.success:
        sol = solve_ivp(rhs, (0.0, horizon_hr), y0, method="BDF", t_eval=t_eval, rtol=1e-6, atol=1e-8)

    Y = np.maximum(sol.y, 0.0)
    # Central volume of distribution V_c = 18 L = 18,000 mL; 1 mg / mL = 1e6 ng / mL
    v_c_ml = 18_000.0
    conc_ng_ml = (Y[5] / v_c_ml) * 1.0e6

    # Compute exact F_a, F_g, F_h, and F_oral
    absorbed_flux = k_abs_du * Y[1] + k_abs_je * Y[2] + k_abs_il * Y[3]
    total_absorbed_mg = float(trapezoid(absorbed_flux, t_eval))
    fa = float(np.clip(total_absorbed_mg / max(dose_mg, 1e-12), 0.0, 1.0))
    fg = float(1.0 - e_gut)
    fh = float(1.0 - e_hep)
    f_oral_pct = 100.0 * fa * fg * fh

    idx_max = int(np.argmax(conc_ng_ml))
    c_max = float(conc_ng_ml[idx_max])
    t_max = float(t_eval[idx_max])
    auc = float(trapezoid(conc_ng_ml, t_eval))

    mass_sums = np.sum(sol.y, axis=0)
    max_rel_err = float(np.max(np.abs(mass_sums - dose_mg)) / max(dose_mg, 1e-12))

    return OralPkResult(
        time_hr=t_eval,
        stomach_mg=Y[0],
        duodenum_mg=Y[1],
        jejunum_mg=Y[2],
        ileum_mg=Y[3],
        portal_mg=Y[4],
        central_conc_ng_ml=conc_ng_ml,
        peripheral_mg=Y[6],
        dose_mg=float(dose_mg),
        fa_absorbed=fa,
        fg_gut_escape=fg,
        fh_hepatic_escape=fh,
        f_oral_percent=f_oral_pct,
        c_max_ng_ml=c_max,
        t_max_hr=t_max,
        auc_ng_hr_ml=auc,
        mass_balance_error_rel=max_rel_err,
    )

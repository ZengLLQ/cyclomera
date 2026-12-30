"""Integrated end-to-end discovery-to-GMP digital twin campaign orchestrator.

Links all 8 computational and control subsystems into one cohesive workflow:
Chemistry & bRo5 -> 3D KIC Loop Closure -> Chameleonic PT-REMC -> ISD Bilayer
Permeability -> Proteolytic & 7-Compartment Oral PK -> PPI Hot-Spot Docking ->
Continuous-Flow SPPS PDE + Cyclization + Prep RP-HPLC -> IEC 61131-3 PLC Twin &
512-State Formal Verification -> PAT SPC & FDA 21 CFR Part 11 GMP Release.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from cyclomera.chemistry import (
    Bro5Descriptors,
    MacrocycleSpec,
    StoichiometryAudit,
    build_preset_macrocycle,
    compute_bro5_descriptors,
    compute_stoichiometry_audit,
)
from cyclomera.conformer_md import (
    ChameleonicEnsembleResult,
    run_chameleonic_replica_exchange,
)
from cyclomera.flow_spps import (
    FlowSppsCampaignResult,
    FlowSppsConfig,
    simulate_flow_spps_campaign,
)
from cyclomera.pat_gmp import (
    GmpBatchReleasePackage,
    execute_gmp_batch_release,
)
from cyclomera.permeability import (
    BilayerPermeabilityResult,
    OralPkResult,
    ProteolysisResult,
    compute_isd_permeability,
    compute_proteolytic_stability,
    simulate_oral_pk,
)
from cyclomera.plc_control import (
    ClosedLoopPlcTwinResult,
    run_closed_loop_plc_twin,
)
from cyclomera.ppi_design import (
    DockingPoseResult,
    build_ppi_target,
    dock_macrocycle_to_ppi,
)


@dataclass(frozen=True)
class IntegratedCampaignResult:
    """Complete discovery, biophysics, synthesis, PLC control, and GMP release report."""

    macrocycle: MacrocycleSpec
    stoichiometry: StoichiometryAudit
    descriptors: Bro5Descriptors
    ensemble: ChameleonicEnsembleResult
    permeability: BilayerPermeabilityResult
    proteolysis: ProteolysisResult
    oral_pk: OralPkResult
    docking: DockingPoseResult
    manufacturing: FlowSppsCampaignResult
    plc_twin: ClosedLoopPlcTwinResult
    gmp_release: GmpBatchReleasePackage


def run_end_to_end_campaign(
    preset: str = "cyclosporine_like",
    target_id: str = "kras_sos1",
    reactor_temp_c: float = 75.0,
    dose_mg: float = 50.0,
    seed: int = 42,
    macrocycle_override: Optional[MacrocycleSpec] = None,
) -> IntegratedCampaignResult:
    """Execute the full end-to-end macrocyclic peptide discovery-to-GMP plant pipeline."""
    mol = build_preset_macrocycle(preset) if macrocycle_override is None else macrocycle_override
    stoich = compute_stoichiometry_audit(mol)
    desc = compute_bro5_descriptors(mol)

    ens = run_chameleonic_replica_exchange(mol, n_replicas=4, n_steps=18, sasa_dots=32, seed=seed)
    perm = compute_isd_permeability(mol, ens, descriptors=desc)
    prot = compute_proteolytic_stability(mol)
    pk = simulate_oral_pk(mol, perm, prot, descriptors=desc, dose_mg=dose_mg)

    target = build_ppi_target(target_id)
    dock = dock_macrocycle_to_ppi(mol, ens.best_water_state.conformer, target, n_orientations=16)

    spps_cfg = FlowSppsConfig(reactor_temp_c=reactor_temp_c)
    mfg = simulate_flow_spps_campaign(mol, cfg=spps_cfg)
    plc_twin = run_closed_loop_plc_twin(n_steps=64, temp_setpoint_c=reactor_temp_c)
    gmp = execute_gmp_batch_release(mol, mfg, plc_twin.safety_audit)

    return IntegratedCampaignResult(
        macrocycle=mol,
        stoichiometry=stoich,
        descriptors=desc,
        ensemble=ens,
        permeability=perm,
        proteolysis=prot,
        oral_pk=pk,
        docking=dock,
        manufacturing=mfg,
        plc_twin=plc_twin,
        gmp_release=gmp,
    )


def campaign_to_dict(result: IntegratedCampaignResult) -> Dict[str, Any]:
    """Serialize an ``IntegratedCampaignResult`` into a clean JSON-compatible dictionary."""
    return {
        "macrocycle": {
            "name": result.macrocycle.name,
            "sequence": list(result.macrocycle.sequence),
            "cyclization": result.macrocycle.cyclization.value,
            "formula": result.descriptors.formula_hill,
            "monoisotopic_mass_da": round(result.stoichiometry.monoisotopic_mass_da, 5),
            "average_mass_da": round(result.stoichiometry.average_mass_da, 4),
            "atom_balance_exact": result.stoichiometry.atom_balance_exact,
        },
        "bro5_and_chameleonicity": {
            "tpsa_2d_a2": round(result.descriptors.tpsa_2d_a2, 2),
            "clogp_est": round(result.descriptors.clogp_est, 3),
            "net_charge_ph74": round(result.descriptors.net_charge_ph74, 4),
            "isoelectric_point": round(result.descriptors.isoelectric_point, 3),
            "bro5_oral_score": round(result.descriptors.bro5_oral_score, 4),
            "mean_psa_water_a2": round(result.ensemble.mean_psa_water_a2, 2),
            "mean_psa_membrane_a2": round(result.ensemble.mean_psa_membrane_a2, 2),
            "delta_psa_chameleonic_a2": round(result.ensemble.delta_psa_chameleonic_a2, 2),
            "mean_imhb_water": round(result.ensemble.mean_imhb_water, 3),
            "mean_imhb_membrane": round(result.ensemble.mean_imhb_membrane, 3),
            "switching_free_energy_kcal": round(result.ensemble.switching_free_energy_kcal, 3),
        },
        "permeability_and_pk": {
            "dg_barrier_kcal": round(result.permeability.dg_barrier_kcal, 3),
            "log10_p_eff": round(result.permeability.log10_p_eff, 4),
            "p_app_ab_cm_s": result.permeability.p_app_ab_cm_s,
            "efflux_ratio": round(result.permeability.efflux_ratio, 3),
            "t_half_intestinal_hr": round(result.proteolysis.t_half_intestinal_hr, 3),
            "f_oral_percent": round(result.oral_pk.f_oral_percent, 2),
            "c_max_ng_ml": round(result.oral_pk.c_max_ng_ml, 2),
            "t_max_hr": round(result.oral_pk.t_max_hr, 2),
            "auc_ng_hr_ml": round(result.oral_pk.auc_ng_hr_ml, 2),
            "mass_balance_error_rel": result.oral_pk.mass_balance_error_rel,
        },
        "ppi_docking": {
            "target_id": result.docking.target_id,
            "delta_g_bind_kcal": round(result.docking.delta_g_bind_kcal, 3),
            "kd_nm": round(result.docking.kd_nm, 3),
            "buried_surface_area_a2": round(result.docking.buried_surface_area_a2, 1),
            "matched_hotspots": result.docking.matched_hotspots,
            "preorganization_gain_kcal": round(
                result.docking.linear_reference_entropy_kcal - result.docking.preorganization_entropy_kcal,
                3,
            ),
        },
        "flow_spps_manufacturing": {
            "crude_target_purity": round(result.manufacturing.crude_target_purity, 4),
            "cyclization_selectivity": round(result.manufacturing.cyclization.selectivity_ratio, 4),
            "prep_hplc_purity": round(result.manufacturing.prep_hplc.purified_purity_frac, 4),
            "isolated_pure_api_mg": round(result.manufacturing.isolated_pure_api_mg, 2),
            "overall_yield_frac": round(result.manufacturing.overall_yield_frac, 4),
            "max_pressure_bar": round(result.manufacturing.max_pressure_bar, 2),
            "process_mass_intensity": round(result.manufacturing.process_mass_intensity, 1),
        },
        "plc_and_gmp": {
            "plc_states_verified": result.plc_twin.safety_audit.total_states_verified,
            "plc_all_invariants_passed": result.plc_twin.safety_audit.all_invariants_passed,
            "isa88_final_state": result.plc_twin.final_state.value,
            "pat_in_control_fraction": round(result.gmp_release.pat_report.in_control_fraction, 3),
            "ebr_merkle_root": result.gmp_release.ebr_merkle_root,
            "ebr_verified": result.gmp_release.ebr_verified,
            "gtin14": result.gmp_release.gtin14,
            "shelf_life_t90_months": round(result.gmp_release.stability.shelf_life_t90_months, 1),
            "lot_release_approved": result.gmp_release.lot_release_approved,
        },
    }

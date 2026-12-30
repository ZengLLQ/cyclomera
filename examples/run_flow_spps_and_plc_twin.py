"""Example 3: Continuous-Flow SPPS PDE, Macrocyclization Loop, Prep RP-HPLC & IEC 61131-3 PLC Twin."""

from __future__ import annotations

from cyclomera.ascii_viz import (
    render_chromatogram_chart,
    render_ladder_logic_diagram,
)
from cyclomera.chemistry import build_preset_macrocycle
from cyclomera.flow_spps import FlowSppsConfig, simulate_flow_spps_campaign
from cyclomera.ms_analytics import deconvolve_crude_lcms_spectrum
from cyclomera.plc_control import (
    build_safety_ladder_rungs,
    run_closed_loop_plc_twin,
)


def main() -> None:
    print("=== EXAMPLE 3: FLOW-SPPS MANUFACTURING, LC-MS DECONVOLUTION & PLC INTERLOCK TWIN ===")
    mol = build_preset_macrocycle("kras_stapled")
    cfg = FlowSppsConfig(reactor_temp_c=75.0, solvent="NBP")
    camp = simulate_flow_spps_campaign(mol, cfg=cfg)

    print(f"Product      : {mol.name} ({mol.length} residues, solvent={cfg.solvent})")
    print(
        f"Crude Purity : {100.0 * camp.crude_target_purity:.2f}%  "
        f"(Del={100.0 * camp.crude_deletion_frac:.2f}%, Epi={100.0 * camp.crude_epimer_frac:.2f}%)"
    )
    print(
        f"Cyclization  : Yield={100.0 * camp.cyclization.target_yield_frac:.2f}%  "
        f"Selectivity={100.0 * camp.cyclization.selectivity_ratio:.2f}%"
    )
    print(
        f"Isolated API : {camp.isolated_pure_api_mg:.2f} mg "
        f"({100.0 * camp.overall_yield_frac:.1f}% overall), PMI={camp.process_mass_intensity:.1f}"
    )
    print("")
    print(render_chromatogram_chart(camp))

    # Synthetic ESI-LC-MS deconvolution of crude cyclized mixture
    true_mix = {
        "Target_Cyclic": camp.crude_target_purity * camp.cyclization.target_yield_frac,
        "Uncyclized_Linear": camp.crude_target_purity * camp.cyclization.unreacted_frac,
        "Cyclic_Dimer": camp.crude_target_purity * camp.cyclization.dimer_impurity_frac,
        "Oxidation_+O": 0.02,
    }
    ms_res = deconvolve_crude_lcms_spectrum(mol, true_mix, seed=17)
    print(
        f"\nESI-LC-MS NNLS Deconvolution: CosineSim={ms_res.cos_similarity:.5f}  "
        f"L1_Err={ms_res.l1_fraction_error:.4f}"
    )
    for name, tf, ef in zip(ms_res.species_names, ms_res.true_fractions, ms_res.estimated_fractions):
        if tf > 0.005 or ef > 0.005:
            print(f"  {name:<24s} True={100.0 * tf:6.2f}%  Est={100.0 * ef:6.2f}%")

    # IEC 61131-3 PLC Formal Verification & Closed-Loop ISA-88 Batch Run
    twin = run_closed_loop_plc_twin(n_steps=70, temp_setpoint_c=75.0, inject_pressure_spike_step=40)
    print(
        f"\nPLC Formal Safety Proof: {twin.safety_audit.total_states_verified} states verified, "
        f"AllPassed={twin.safety_audit.all_invariants_passed}, ST==LD={twin.safety_audit.st_ld_equivalence_exact}"
    )
    print(
        f"ISA-88 Closed-Loop Twin: FinalState={twin.final_state.value}, "
        f"SafetyTrips={twin.safety_trips_count}, TrackRMSE={twin.setpoint_tracking_rmse_c:.2f} C"
    )
    print(render_ladder_logic_diagram(build_safety_ladder_rungs(), twin.ladder_final_tags))


if __name__ == "__main__":
    main()

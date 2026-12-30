"""Example 2: 4-Objective NSGA-II Evolutionary Design of Oral KRAS-SOS1 Macrocyclic Inhibitors."""

from __future__ import annotations

from cyclomera.ascii_viz import render_pareto_front_chart
from cyclomera.chemistry import build_preset_macrocycle
from cyclomera.conformer_md import run_chameleonic_replica_exchange
from cyclomera.ppi_design import (
    build_ppi_target,
    dock_macrocycle_to_ppi,
    run_nsga2_macrocycle_design,
)


def main() -> None:
    print("=== EXAMPLE 2: NSGA-II 4-OBJECTIVE MACROCYCLIC PPI DESIGN ===")
    design = run_nsga2_macrocycle_design(
        target_id="kras_sos1",
        ring_length=9,
        population_size=14,
        generations=6,
        seed=23,
    )
    print(render_pareto_front_chart(design))
    print("")
    print(f"Pareto Front Size: {len(design.pareto_front)} / {design.population_size}")
    print(
        f"Hypervolume Proxy Trajectory: {design.hypervolume_proxy_history[0]:.2f} -> "
        f"{design.hypervolume_proxy_history[-1]:.2f}"
    )

    champ = design.best_balanced
    print(f"\nBalanced Champion: {champ.macrocycle.name}")
    print(f"  Sequence : {'-'.join(champ.macrocycle.sequence)}")
    print(f"  dG_bind  : {champ.delta_g_bind_kcal:.2f} kcal/mol (Kd = {champ.kd_nm:.1f} nM)")
    print(f"  log10 Pe : {champ.log10_p_eff:.2f}")
    print(f"  Gut t1/2 : {champ.t_half_intestinal_hr:.2f} hr")
    print(f"  SPPS Diff: {champ.spps_difficulty_score:.2f} / 10")

    # Compare macrocyclization pre-organization entropy against a linear control
    target = build_ppi_target("kras_sos1")
    lin = build_preset_macrocycle("linear_control")
    ens_lin = run_chameleonic_replica_exchange(lin, n_replicas=2, n_steps=6, sasa_dots=24, seed=7)
    dock_lin = dock_macrocycle_to_ppi(lin, ens_lin.best_water_state.conformer, target)
    print(
        f"\nLinear Control Pre-Organization Penalty: {dock_lin.preorganization_entropy_kcal:.2f} kcal/mol "
        f"(dG_bind={dock_lin.delta_g_bind_kcal:.2f} kcal/mol)"
    )


if __name__ == "__main__":
    main()

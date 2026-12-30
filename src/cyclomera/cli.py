"""Command-line interface for Cyclomera (8 operational subcommands, pure 7-bit ASCII output)."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import List, Optional

from cyclomera.ascii_viz import (
    render_bilayer_profile_chart,
    render_chromatogram_chart,
    render_ladder_logic_diagram,
    render_macrocycle_ring_diagram,
    render_pareto_front_chart,
    render_ramachandran_plot,
    render_sobol_tornado_chart,
)
from cyclomera.calibration_uq import (
    run_global_sensitivity_uq,
    run_synthetic_calibration,
    run_system_invariant_audit,
)
from cyclomera.chemistry import (
    build_preset_macrocycle,
    compute_bro5_descriptors,
    compute_stoichiometry_audit,
    list_presets,
)
from cyclomera.conformer_md import run_chameleonic_replica_exchange
from cyclomera.flow_spps import FlowSppsConfig, simulate_flow_spps_campaign
from cyclomera.pat_gmp import execute_gmp_batch_release
from cyclomera.permeability import (
    compute_isd_permeability,
    compute_proteolytic_stability,
    simulate_oral_pk,
)
from cyclomera.pipeline import campaign_to_dict, run_end_to_end_campaign
from cyclomera.plc_control import (
    build_safety_ladder_rungs,
    run_closed_loop_plc_twin,
    verify_plc_safety_interlocks,
)
from cyclomera.ppi_design import run_nsga2_macrocycle_design


def _cmd_design(args: argparse.Namespace) -> int:
    mol = build_preset_macrocycle(args.preset)
    stoich = compute_stoichiometry_audit(mol)
    desc = compute_bro5_descriptors(mol)
    ens = run_chameleonic_replica_exchange(mol, n_replicas=4, n_steps=args.steps, sasa_dots=32, seed=args.seed)
    perm = compute_isd_permeability(mol, ens, descriptors=desc)
    prot = compute_proteolytic_stability(mol)
    pk = simulate_oral_pk(mol, perm, prot, descriptors=desc, dose_mg=args.dose_mg)

    print(f"=== CYCLOMERA BIOPHYSICAL DESIGN ANALYSIS: {mol.name} ===")
    print(
        f"Formula={desc.formula_hill}  MW={stoich.average_mass_da:.2f} Da  "
        f"Mono={stoich.monoisotopic_mass_da:.4f} Da  AtomBalance={stoich.atom_balance_exact}"
    )
    print(
        f"TPSA_2D={desc.tpsa_2d_a2:.1f} A^2  cLogP={desc.clogp_est:.2f}  "
        f"q(7.4)={desc.net_charge_ph74:+.2f}  pI={desc.isoelectric_point:.2f}  "
        f"bRo5={desc.bro5_oral_score:.3f}"
    )
    print(render_macrocycle_ring_diagram(mol, ens))
    print(render_ramachandran_plot(ens))
    print(render_bilayer_profile_chart(perm))
    print(
        f"Cellular & PK: P_eff(PAMPA)={perm.p_app_pampa_cm_s:.2e} cm/s  P_AB={perm.p_app_ab_cm_s:.2e} cm/s  "
        f"ER={perm.efflux_ratio:.2f}  Gut t1/2={prot.t_half_intestinal_hr:.2f} h"
    )
    print(
        f"Oral PK ({args.dose_mg:.1f} mg): Fa={pk.fa_absorbed:.3f}  Fg={pk.fg_gut_escape:.3f}  "
        f"Fh={pk.fh_hepatic_escape:.3f}  F_oral={pk.f_oral_percent:.2f}%  "
        f"Cmax={pk.c_max_ng_ml:.1f} ng/mL @ {pk.t_max_hr:.1f} h  MassErr={pk.mass_balance_error_rel:.2e}"
    )
    return 0


def _cmd_screen(args: argparse.Namespace) -> int:
    res = run_nsga2_macrocycle_design(
        target_id=args.target,
        ring_length=args.ring_length,
        population_size=args.pop_size,
        generations=args.generations,
        seed=args.seed,
    )
    print(f"=== CYCLOMERA NSGA-II 4-OBJECTIVE PPI DESIGN ({res.target_id}) ===")
    print(render_pareto_front_chart(res))
    print("Top Pareto-Optimal Candidates:")
    for idx, c in enumerate(res.pareto_front[:6], start=1):
        print(
            f"  {idx}. {c.macrocycle.name:<18s} dG={c.delta_g_bind_kcal:6.2f} kcal/mol  "
            f"Kd={c.kd_nm:8.1f} nM  logPe={c.log10_p_eff:5.2f}  "
            f"Gut_t1/2={c.t_half_intestinal_hr:5.1f}h  SPPS_diff={c.spps_difficulty_score:4.2f}  "
            f"Seq={'-'.join(c.macrocycle.sequence)}"
        )
    best = res.best_balanced
    print(f"Balanced Champion: {best.macrocycle.name} ({'-'.join(best.macrocycle.sequence)})")
    return 0


def _cmd_synthesize(args: argparse.Namespace) -> int:
    mol = build_preset_macrocycle(args.preset)
    cfg = FlowSppsConfig(reactor_temp_c=args.temp_c, solvent=args.solvent)
    camp = simulate_flow_spps_campaign(mol, cfg=cfg)
    print(f"=== CYCLOMERA FLOW-SPPS & PREP RP-HPLC CAMPAIGN: {mol.name} ===")
    print(
        f"Reactor: T={cfg.reactor_temp_c:.1f} C  Solvent={cfg.solvent}  "
        f"CrudePurity={100.0 * camp.crude_target_purity:.2f}%  "
        f"MaxDP={camp.max_pressure_bar:.2f} bar  Time={camp.total_synthesis_time_min:.1f} min"
    )
    print(
        f"Cyclization Loop: Yield={100.0 * camp.cyclization.target_yield_frac:.2f}%  "
        f"Dimer={100.0 * camp.cyclization.dimer_impurity_frac:.2f}%  "
        f"Selectivity={100.0 * camp.cyclization.selectivity_ratio:.2f}%  "
        f"BalanceErr={camp.cyclization.mass_balance_rel_err:.2e}"
    )
    print(
        f"Isolated API: {camp.isolated_pure_api_mg:.2f} mg / {camp.theoretical_api_mg:.2f} mg "
        f"(Overall Yield={100.0 * camp.overall_yield_frac:.1f}%, PMI={camp.process_mass_intensity:.1f})"
    )
    print(render_chromatogram_chart(camp))
    return 0


def _cmd_plc_audit(args: argparse.Namespace) -> int:
    twin = run_closed_loop_plc_twin(n_steps=args.steps, temp_setpoint_c=args.temp_c)
    audit = twin.safety_audit
    print("=== CYCLOMERA IEC 61131-3 PLC FORMAL VERIFICATION & ISA-88 TWIN ===")
    print(
        f"Formal Proof: {audit.total_states_verified} fault/override states verified  "
        f"AllInvariantsPassed={audit.all_invariants_passed}  ST_LD_Equiv={audit.st_ld_equivalence_exact}"
    )
    for inv in audit.invariants:
        status = "PASS" if inv.passed else "FAIL"
        print(f"  [{status}] {inv.invariant_id}: {inv.description}")
    print(
        f"Closed-Loop ISA-88 Twin: FinalState={twin.final_state.value}  "
        f"MaxT={twin.max_temp_c:.2f} C  MaxP={twin.max_pressure_bar:.2f} bar  "
        f"TrackRMSE={twin.setpoint_tracking_rmse_c:.2f} C  SafetyTrips={twin.safety_trips_count}"
    )
    print(render_ladder_logic_diagram(build_safety_ladder_rungs(), twin.ladder_final_tags))
    return 0


def _cmd_gmp_release(args: argparse.Namespace) -> int:
    mol = build_preset_macrocycle(args.preset)
    camp = simulate_flow_spps_campaign(mol)
    plc_audit = verify_plc_safety_interlocks()
    pkg = execute_gmp_batch_release(mol, camp, plc_audit, batch_id=args.batch_id)
    print(f"=== CYCLOMERA GMP BATCH RELEASE & 21 CFR PART 11 EBR ({pkg.batch_id}) ===")
    print(
        f"PAT Multivariate SPC: InControl={100.0 * pkg.pat_report.in_control_fraction:.1f}%  "
        f"MaxT2={pkg.pat_report.max_t2:.2f} (UCL={pkg.pat_report.model.t2_ucl_99:.2f})  "
        f"MaxQ={pkg.pat_report.max_q:.2f} (UCL={pkg.pat_report.model.q_ucl_99:.2f})"
    )
    print(
        f"21 CFR Part 11 EBR: Entries={pkg.ebr_entry_count}  "
        f"Verified={pkg.ebr_verified}  Root={pkg.ebr_merkle_root[:24]}..."
    )
    print(
        f"DSCSA Serialization: GTIN-14={pkg.gtin14} (Valid={pkg.gtin_valid})  "
        f"SGTIN={pkg.sgtin_uri}  Vials(10mg)={pkg.vial_count_10mg}"
    )
    print(
        f"ICH Q1A Stability: MKT={pkg.stability.mean_kinetic_temp_c:.2f} C  "
        f"Potency(24m)={pkg.stability.potency_24m_pct:.2f}%  "
        f"ShelfLife(t90)={pkg.stability.shelf_life_t90_months:.1f} mo  "
        f"ExcursionLoss={pkg.stability.cold_chain_excursion_potency_loss_pct:.3f}%"
    )
    print(f"QA LOT RELEASE DISPOSITION: {'APPROVED' if pkg.lot_release_approved else 'HOLD_FOR_INVESTIGATION'}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    cal = run_synthetic_calibration(seed=args.seed)
    print("=== CYCLOMERA TRF PARAMETER CALIBRATION & FIM 95% CIs ===")
    print(
        f"Converged={cal.converged}  PermRMSE(log10)={cal.permeability_rmse_log10:.4f}  "
        f"SppsRMSE={cal.spps_yield_rmse:.4f}"
    )
    groups = (
        ("ISD Bilayer Parameters", cal.permeability_params),
        ("Flow-SPPS Kinetic Parameters", cal.spps_params),
    )
    for grp, params in groups:
        print(f"  [{grp}]")
        for p in params:
            print(
                f"    {p.name:<22s} True={p.true_value:7.3f}  Est={p.estimated_value:7.3f} +/- {p.std_error:6.3f}  "
                f"95%CI=[{p.ci95_low:7.3f}, {p.ci95_high:7.3f}]  RelErr={p.rel_error_pct:5.2f}%"
            )
    return 0


def _cmd_uq(args: argparse.Namespace) -> int:
    uq = run_global_sensitivity_uq(preset=args.preset, base_samples=args.samples, seed=args.seed)
    print("=== CYCLOMERA MORRIS & JANSEN-SALTELLI SOBOL GLOBAL UQ ===")
    print(render_sobol_tornado_chart(uq))
    print("Morris Elementary Effects (mu*, sigma):")
    for m in sorted(uq.morris, key=lambda x: x.mu_star, reverse=True):
        print(f"  {m.parameter:<25s} mu*={m.mu_star:7.3f}  sigma={m.sigma:7.3f}  mean={m.mean_effect:+7.3f}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    res = run_end_to_end_campaign(
        preset=args.preset,
        target_id=args.target,
        reactor_temp_c=args.temp_c,
        seed=args.seed,
    )
    audits = run_system_invariant_audit(seed=args.seed)
    print(f"=== CYCLOMERA END-TO-END DIGITAL TWIN DEMO: {res.macrocycle.name} ===")
    print(render_macrocycle_ring_diagram(res.macrocycle, res.ensemble))
    print(render_bilayer_profile_chart(res.permeability))
    print(render_chromatogram_chart(res.manufacturing))
    print(
        f"PPI Docking ({res.docking.target_id}): dG_bind={res.docking.delta_g_bind_kcal:.2f} kcal/mol  "
        f"Kd={res.docking.kd_nm:.1f} nM  MatchedHotSpots={res.docking.matched_hotspots}  "
        f"BSA={res.docking.buried_surface_area_a2:.0f} A^2"
    )
    print(
        f"Oral Bioavailability: F_oral={res.oral_pk.f_oral_percent:.2f}%  "
        f"Isolated API={res.manufacturing.isolated_pure_api_mg:.2f} mg  "
        f"PLC Audit={res.plc_twin.safety_audit.all_invariants_passed}  "
        f"GMP Release={'APPROVED' if res.gmp_release.lot_release_approved else 'HOLD'}"
    )
    print("System Invariant Audit:")
    for chk in audits:
        print(f"  [{'PASS' if chk.passed else 'FAIL'}] {chk.name:<38s} ({chk.detail})")
    if args.json_out:
        out_path = pathlib.Path(args.json_out)
        out_path.write_text(json.dumps(campaign_to_dict(res), indent=2), encoding="utf-8")
        print(f"Exported JSON report to: {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build top-level 8-subcommand ``cyclomera`` CLI parser."""
    parser = argparse.ArgumentParser(
        prog="cyclomera",
        description="Macrocyclic peptide discovery, chameleonic permeability, flow-SPPS & GMP plant simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_des = sub.add_parser("design", help="Analyze macrocycle chemistry, KIC closure, chameleonicity & oral PK.")
    p_des.add_argument("--preset", default="cyclosporine_like", choices=list_presets())
    p_des.add_argument("--steps", type=int, default=16)
    p_des.add_argument("--dose-mg", type=float, default=50.0)
    p_des.add_argument("--seed", type=int, default=42)
    p_des.set_defaults(func=_cmd_design)

    p_scr = sub.add_parser("screen", help="Run 4-objective NSGA-II macrocycle design against a PPI target.")
    p_scr.add_argument("--target", default="kras_sos1", choices=("kras_sos1", "mdm2_p53", "pcsk9_ldlr"))
    p_scr.add_argument("--ring-length", type=int, default=9)
    p_scr.add_argument("--pop-size", type=int, default=16)
    p_scr.add_argument("--generations", type=int, default=8)
    p_scr.add_argument("--seed", type=int, default=42)
    p_scr.set_defaults(func=_cmd_screen)

    p_syn = sub.add_parser("synthesize", help="Run Flow-SPPS PDE, macrocyclization loop & prep RP-HPLC.")
    p_syn.add_argument("--preset", default="cyclosporine_like", choices=list_presets())
    p_syn.add_argument("--temp-c", type=float, default=75.0)
    p_syn.add_argument("--solvent", default="DMF", choices=("DMF", "NBP"))
    p_syn.set_defaults(func=_cmd_synthesize)

    p_plc = sub.add_parser("plc-audit", help="Compile IEC 61131-3 ST/LD PLC, run 512-state proof & ISA-88 twin.")
    p_plc.add_argument("--steps", type=int, default=80)
    p_plc.add_argument("--temp-c", type=float, default=75.0)
    p_plc.set_defaults(func=_cmd_plc_audit)

    p_gmp = sub.add_parser("gmp-release", help="Execute PAT PCA SPC, 21 CFR Part 11 EBR, DSCSA & stability.")
    p_gmp.add_argument("--preset", default="cyclosporine_like", choices=list_presets())
    p_gmp.add_argument("--batch-id", default="CYC-2026-001")
    p_gmp.set_defaults(func=_cmd_gmp_release)

    p_cal = sub.add_parser(
        "calibrate",
        help="Fit ISD bilayer and Flow-SPPS kinetics via TRF and FIM confidence intervals.",
    )
    p_cal.add_argument("--seed", type=int, default=42)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_uq = sub.add_parser("uq", help="Run Morris screening & Jansen-Saltelli Sobol global UQ.")
    p_uq.add_argument("--preset", default="cyclosporine_like", choices=list_presets())
    p_uq.add_argument("--samples", type=int, default=24)
    p_uq.add_argument("--seed", type=int, default=42)
    p_uq.set_defaults(func=_cmd_uq)

    p_demo = sub.add_parser("demo", help="Run integrated end-to-end discovery-to-GMP digital twin demo.")
    p_demo.add_argument("--preset", default="kras_stapled", choices=list_presets())
    p_demo.add_argument("--target", default="kras_sos1", choices=("kras_sos1", "mdm2_p53", "pcsk9_ldlr"))
    p_demo.add_argument("--temp-c", type=float, default=75.0)
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--json-out", default="")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

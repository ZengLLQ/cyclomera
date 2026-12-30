"""Example 4: PAT Multivariate SPC, 21 CFR Part 11 Merkle EBR, TRF Calibration & Sobol UQ."""

from __future__ import annotations

from cyclomera.ascii_viz import render_sobol_tornado_chart
from cyclomera.calibration_uq import (
    run_global_sensitivity_uq,
    run_synthetic_calibration,
    run_system_invariant_audit,
)
from cyclomera.chemistry import build_preset_macrocycle
from cyclomera.flow_spps import simulate_flow_spps_campaign
from cyclomera.pat_gmp import execute_gmp_batch_release
from cyclomera.plc_control import verify_plc_safety_interlocks


def main() -> None:
    print("=== EXAMPLE 4: PAT SPC, 21 CFR PART 11 GMP RELEASE, CALIBRATION & SOBOL UQ ===")
    mol = build_preset_macrocycle("pcsk9_lariat")
    camp = simulate_flow_spps_campaign(mol)
    plc_audit = verify_plc_safety_interlocks()
    pkg = execute_gmp_batch_release(mol, camp, plc_audit, batch_id="CYC-PCSK9-2026-01")

    print(f"Batch ID     : {pkg.batch_id}  Product={pkg.product_name}")
    print(
        f"PAT SPC      : InControl={100.0 * pkg.pat_report.in_control_fraction:.1f}%  "
        f"MaxT2={pkg.pat_report.max_t2:.2f}"
    )
    print(f"Merkle EBR   : {pkg.ebr_verification_msg}")
    print(
        f"DSCSA GTIN14 : {pkg.gtin14} (Valid={pkg.gtin_valid})  "
        f"Vials(10mg)={pkg.vial_count_10mg}"
    )
    print(
        f"ICH Q1A MKT  : {pkg.stability.mean_kinetic_temp_c:.2f} C  "
        f"ShelfLife(t90)={pkg.stability.shelf_life_t90_months:.1f} mo"
    )
    print(f"QA Release   : {'APPROVED' if pkg.lot_release_approved else 'HOLD'}")

    cal = run_synthetic_calibration(seed=42)
    print(
        f"\nTRF Calibration: Converged={cal.converged}  "
        f"PermRMSE={cal.permeability_rmse_log10:.4f}  SppsRMSE={cal.spps_yield_rmse:.4f}"
    )
    for p in cal.permeability_params + cal.spps_params:
        print(f"  {p.name:<22s} True={p.true_value:7.3f}  Est={p.estimated_value:7.3f} +/- {p.std_error:5.3f}")

    uq = run_global_sensitivity_uq(preset="cyclosporine_like", base_samples=20, seed=42)
    print("")
    print(render_sobol_tornado_chart(uq))

    print("\nSystem Conservation & Safety Invariants:")
    for chk in run_system_invariant_audit(seed=11):
        print(f"  [{'PASS' if chk.passed else 'FAIL'}] {chk.name}: {chk.detail}")


if __name__ == "__main__":
    main()

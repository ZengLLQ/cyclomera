"""Example 1: Chameleonic macrocycle KIC closure, water/membrane PT-REMC, ISD bilayer & oral PK.

Compares a neutral N-methylated chameleonic undecapeptide (``cyclosporine_like``),
a hydrocarbon-stapled KRAS macrocycle (``kras_stapled``), and an unprotected linear
peptide control (``linear_control``) across permeability, proteolysis, and oral bioavailability.
"""

from __future__ import annotations

from cyclomera.ascii_viz import (
    render_bilayer_profile_chart,
    render_macrocycle_ring_diagram,
    render_ramachandran_plot,
)
from cyclomera.chemistry import (
    build_preset_macrocycle,
    compute_bro5_descriptors,
    compute_stoichiometry_audit,
)
from cyclomera.conformer_md import run_chameleonic_replica_exchange
from cyclomera.permeability import (
    compute_isd_permeability,
    compute_proteolytic_stability,
    simulate_oral_pk,
)


def main() -> None:
    print("=== EXAMPLE 1: CHAMELEONIC MACROCYCLE BIOPHYSICS & ORAL BIOAVAILABILITY ===")
    presets = ("cyclosporine_like", "kras_stapled", "linear_control")
    print(f"{'Preset':<20s} {'MW(Da)':>8s} {'PSA_W':>7s} {'PSA_M':>7s} {'logPe':>7s} {'Gut_t1/2':>9s} {'F_oral%':>8s}")
    print("-" * 74)

    last_bundle = None
    for idx, name in enumerate(presets):
        mol = build_preset_macrocycle(name)
        stoich = compute_stoichiometry_audit(mol)
        desc = compute_bro5_descriptors(mol)
        ens = run_chameleonic_replica_exchange(mol, n_replicas=4, n_steps=16, sasa_dots=32, seed=101 + idx)
        perm = compute_isd_permeability(mol, ens, descriptors=desc)
        prot = compute_proteolytic_stability(mol)
        pk = simulate_oral_pk(mol, perm, prot, descriptors=desc, dose_mg=50.0)
        print(
            f"{mol.name:<20s} {stoich.average_mass_da:8.1f} {ens.mean_psa_water_a2:7.1f} "
            f"{ens.mean_psa_membrane_a2:7.1f} {perm.log10_p_eff:7.2f} "
            f"{prot.t_half_intestinal_hr:8.2f}h {pk.f_oral_percent:7.2f}%"
        )
        if name == "cyclosporine_like":
            last_bundle = (mol, ens, perm)

    assert last_bundle is not None
    mol, ens, perm = last_bundle
    print("")
    print(render_macrocycle_ring_diagram(mol, ens))
    print("")
    print(render_ramachandran_plot(ens))
    print("")
    print(render_bilayer_profile_chart(perm))


if __name__ == "__main__":
    main()

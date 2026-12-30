"""Tests for macrocyclic peptide chemistry, stoichiometry conservation, pI, and bRo5 descriptors."""

from __future__ import annotations

import numpy as np
import pytest

from cyclomera.chemistry import (
    ATOMIC_MASS_MONO,
    CyclizationMode,
    MacrocycleSpec,
    RESIDUE_LIBRARY,
    build_preset_macrocycle,
    compute_bro5_descriptors,
    compute_charge_curve,
    compute_isoelectric_point,
    compute_net_charge,
    compute_stoichiometry_audit,
    format_molecular_formula,
    list_presets,
)


def test_residue_library_has_canonical_and_noncanonical() -> None:
    assert len(RESIDUE_LIBRARY) >= 34
    for code in ("Gly", "Ala", "Pro", "Cys", "MeLeu", "MeVal", "DPro", "Aib", "S5", "R8", "Nal", "Cha", "Orn"):
        assert code in RESIDUE_LIBRARY
    assert RESIDUE_LIBRARY["MeLeu"].is_n_methylated
    assert RESIDUE_LIBRARY["MeLeu"].backbone_hbd == 0
    assert RESIDUE_LIBRARY["DPro"].is_d_amino
    assert RESIDUE_LIBRARY["S5"].is_staple_alkene


@pytest.mark.parametrize("preset", list_presets())
def test_exact_atom_balance_across_all_presets(preset: str) -> None:
    mol = build_preset_macrocycle(preset)
    audit = compute_stoichiometry_audit(mol)
    assert audit.atom_balance_exact
    assert audit.monoisotopic_mass_da > 400.0
    assert audit.average_mass_da >= audit.monoisotopic_mass_da


def test_head_to_tail_and_staple_mass_shifts_exact() -> None:
    h2o_mono = 2.0 * ATOMIC_MASS_MONO["H"] + ATOMIC_MASS_MONO["O"]
    c2h4_mono = 2.0 * ATOMIC_MASS_MONO["C"] + 4.0 * ATOMIC_MASS_MONO["H"]

    cyc = build_preset_macrocycle("cyclosporine_like")
    audit_cyc = compute_stoichiometry_audit(cyc)
    assert abs(audit_cyc.mass_shift_da + h2o_mono) < 1e-6

    stapled = build_preset_macrocycle("kras_stapled")
    audit_st = compute_stoichiometry_audit(stapled)
    assert abs(audit_st.mass_shift_da + (h2o_mono + c2h4_mono)) < 1e-6

    disulf = build_preset_macrocycle("mdm2_disulfide")
    audit_ds = compute_stoichiometry_audit(disulf)
    assert abs(audit_ds.mass_shift_da + 2.0 * ATOMIC_MASS_MONO["H"]) < 1e-6


def test_henderson_hasselbalch_charge_and_pi_monotonicity() -> None:
    lin = build_preset_macrocycle("linear_control")
    grid, charges = compute_charge_curve(lin)
    # Net charge must be monotonically non-increasing with pH
    assert np.all(np.diff(charges) <= 1e-9)
    pi = compute_isoelectric_point(lin)
    assert abs(compute_net_charge(lin, pi)) < 1e-5

    # Neutral head-to-tail cyclosporine-like macrocycle carries zero net charge across all pH
    cyc = build_preset_macrocycle("cyclosporine_like")
    assert abs(compute_net_charge(cyc, 2.0)) < 1e-9
    assert abs(compute_net_charge(cyc, 7.4)) < 1e-9
    assert abs(compute_net_charge(cyc, 12.0)) < 1e-9


def test_bro5_descriptors_distinguish_chameleonic_vs_linear() -> None:
    cyc_desc = compute_bro5_descriptors(build_preset_macrocycle("cyclosporine_like"))
    lin_desc = compute_bro5_descriptors(build_preset_macrocycle("linear_control"))
    assert cyc_desc.n_methyl_count >= 5
    assert cyc_desc.chameleonic_shielding_potential > lin_desc.chameleonic_shielding_potential
    assert cyc_desc.bro5_oral_score > lin_desc.bro5_oral_score
    assert format_molecular_formula({"C": 10, "H": 18, "O": 2, "N": 2}) == "C10H18N2O2"


def test_invalid_macrocycle_specs_raise() -> None:
    with pytest.raises(ValueError):
        MacrocycleSpec(name="TooShort", sequence=("Ala", "Gly", "Leu"))
    with pytest.raises(KeyError):
        MacrocycleSpec(name="BadRes", sequence=("Ala", "UnknownRes", "Leu", "Val"))
    with pytest.raises(ValueError):
        MacrocycleSpec(
            name="BadStaple",
            sequence=("Ala", "Val", "Leu", "Phe", "Gly", "Pro"),
            cyclization=CyclizationMode.HEAD_TO_TAIL,
            secondary_staple=(1, 5),
        )

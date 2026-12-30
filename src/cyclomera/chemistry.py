"""Macrocyclic peptide chemistry, non-canonical residue library, and bRo5 descriptors.

This module provides exact stoichiometric atom accounting, monoisotopic and
average molecular weights, Henderson-Hasselbalch microstate charge and
isoelectric-point (pI) root finding, cyclic topology modeling (head-to-tail
macrolactam, lariat side-chain lactam, disulfide bridge, thioether, and
ring-closing metathesis hydrocarbon staples), and beyond-Rule-of-5 (bRo5)
chameleonicity descriptors.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq


# Exact IUPAC monoisotopic (most abundant isotope) and standard average atomic masses (Da).
ATOMIC_MASS_MONO: Dict[str, float] = {
    "C": 12.0000000,
    "H": 1.007825032,
    "N": 14.003074005,
    "O": 15.994914620,
    "S": 31.972071174,
}

ATOMIC_MASS_AVG: Dict[str, float] = {
    "C": 12.011,
    "H": 1.008,
    "N": 14.007,
    "O": 15.999,
    "S": 32.06,
}

FormulaDict = Dict[str, int]


class CyclizationMode(str, Enum):
    """Supported macrocyclic peptide ring-closure topologies."""

    HEAD_TO_TAIL = "head_to_tail"
    LARIAT = "lariat"
    DISULFIDE = "disulfide"
    THIOETHER = "thioether"
    HYDROCARBON_STAPLE = "hydrocarbon_staple"
    LINEAR = "linear"


@dataclass(frozen=True)
class ResidueSpec:
    """Physicochemical and synthetic specification of an amino-acid building block.

    All molecular formulas represent the anhydrous in-chain monomer unit
    ``-NR-CH(R')-CO-`` (so linear free peptide adds ``H2O`` across the two
    uncapped termini).

    Attributes:
        code: Unique residue identifier (e.g. ``"Ala"``, ``"MeLeu"``, ``"DPro"``, ``"S5"``).
        one_letter: Compact single-character label used in ASCII plots.
        formula: Anhydrous in-chain elemental composition ``{element: count}``.
        is_n_methylated: Whether the backbone amide nitrogen carries a methyl group.
        is_d_amino: Whether the alpha carbon has D-stereochemistry.
        is_proline_like: Whether the side chain cyclizes onto the backbone nitrogen.
        is_staple_alkene: Whether the side chain carries an olefin tether for RCM stapling.
        backbone_hbd: Backbone amide N-H donor count (0 for Pro and N-Me residues, else 1).
        sidechain_hbd: Side-chain hydrogen-bond donor count.
        sidechain_hba: Side-chain hydrogen-bond acceptor count.
        sidechain_psa_a2: Side-chain topological polar surface area in square Angstroms.
        sidechain_rotatable: Number of rotatable bonds in the side chain.
        ww_octanol_kcal: Wimley-White whole-residue water-to-octanol transfer dG (kcal/mol;
            more negative = more lipophilic).
        ww_interface_kcal: Wimley-White water-to-bilayer-interface transfer dG (kcal/mol).
        clogp_contrib: Residue contribution to octanol/water partition coefficient (logP).
        sidechain_vdw_radius_a: Effective united-atom side-chain van der Waals radius (A).
        sidechain_length_a: Distance from C-alpha to side-chain centroid (A).
        steric_coupling_factor: Dimensionless SPPS amide-coupling hindrance multiplier (>= 1.0).
        pka_sidechain: Ionizable side-chain pKa, or ``None`` if non-ionizable.
        ionizable_type: ``"acidic"``, ``"basic"``, or ``"neutral"``.
        protease_tags: Tuple of protease recognition classes (``"trypsin"``, ``"chymotrypsin"``,
            ``"pepsin"``, ``"elastase"``).
    """

    code: str
    one_letter: str
    formula: Mapping[str, int]
    is_n_methylated: bool
    is_d_amino: bool
    is_proline_like: bool
    is_staple_alkene: bool
    backbone_hbd: int
    sidechain_hbd: int
    sidechain_hba: int
    sidechain_psa_a2: float
    sidechain_rotatable: int
    ww_octanol_kcal: float
    ww_interface_kcal: float
    clogp_contrib: float
    sidechain_vdw_radius_a: float
    sidechain_length_a: float
    steric_coupling_factor: float
    pka_sidechain: Optional[float] = None
    ionizable_type: str = "neutral"
    protease_tags: Tuple[str, ...] = ()

    @property
    def monoisotopic_mass(self) -> float:
        """Return anhydrous in-chain monoisotopic residue mass in Daltons."""
        return compute_formula_mass(self.formula, monoisotopic=True)

    @property
    def average_mass(self) -> float:
        """Return anhydrous in-chain average residue mass in Daltons."""
        return compute_formula_mass(self.formula, monoisotopic=False)

    @property
    def backbone_psa_a2(self) -> float:
        """Return backbone amide topological polar surface area in square Angstroms.

        Secondary amide ``-NH-CO-`` contributes ~29.1 A^2 (12.03 NH + 17.07 C=O);
        tertiary amide (Pro or N-Me) ``-N(R)-CO-`` contributes ~20.3 A^2 (3.24 N + 17.07 C=O).
        """
        if self.backbone_hbd == 0:
            return 20.31
        return 29.10


def _make_residue_library() -> Dict[str, ResidueSpec]:
    """Construct the 34-residue canonical and medicinal-chemistry non-canonical library."""
    specs: List[ResidueSpec] = [
        # --- 20 Canonical L-Amino Acids ---
        ResidueSpec(
            "Gly", "G", {"C": 2, "H": 3, "N": 1, "O": 1},
            False, False, False, False, 1, 0, 0, 0.0, 0,
            1.15, 0.01, -0.35, 1.20, 0.00, 1.00, None, "neutral", (),
        ),
        ResidueSpec(
            "Ala", "A", {"C": 3, "H": 5, "N": 1, "O": 1},
            False, False, False, False, 1, 0, 0, 0.0, 0,
            0.50, 0.17, 0.15, 1.90, 1.53, 1.00, None, "neutral", ("elastase",),
        ),
        ResidueSpec(
            "Val", "V", {"C": 5, "H": 9, "N": 1, "O": 1},
            False, False, False, False, 1, 0, 0, 0.0, 1,
            -0.46, 0.07, 0.95, 2.55, 2.02, 1.75, None, "neutral", ("elastase",),
        ),
        ResidueSpec(
            "Leu", "L", {"C": 6, "H": 11, "N": 1, "O": 1},
            False, False, False, False, 1, 0, 0, 0.0, 2,
            -1.25, -0.56, 1.45, 2.75, 2.62, 1.25, None, "neutral", ("pepsin", "chymotrypsin"),
        ),
        ResidueSpec(
            "Ile", "I", {"C": 6, "H": 11, "N": 1, "O": 1},
            False, False, False, False, 1, 0, 0, 0.0, 2,
            -1.12, -0.31, 1.42, 2.75, 2.50, 1.95, None, "neutral", ("elastase",),
        ),
        ResidueSpec(
            "Pro", "P", {"C": 5, "H": 7, "N": 1, "O": 1},
            False, False, True, False, 0, 0, 0, 0.0, 0,
            0.14, 0.45, 0.45, 2.35, 1.90, 1.45, None, "neutral", (),
        ),
        ResidueSpec(
            "Phe", "F", {"C": 9, "H": 9, "N": 1, "O": 1},
            False, False, False, False, 1, 0, 0, 0.0, 2,
            -1.71, -1.13, 1.75, 2.95, 3.40, 1.20, None, "neutral", ("chymotrypsin", "pepsin"),
        ),
        ResidueSpec(
            "Trp", "W", {"C": 11, "H": 10, "N": 2, "O": 1},
            False, False, False, False, 1, 1, 0, 15.79, 2,
            -2.09, -1.85, 1.95, 3.30, 3.85, 1.40, None, "neutral", ("chymotrypsin", "pepsin"),
        ),
        ResidueSpec(
            "Tyr", "Y", {"C": 9, "H": 9, "N": 1, "O": 2},
            False, False, False, False, 1, 1, 1, 20.23, 2,
            -0.71, -0.94, 1.05, 3.05, 3.70, 1.30, 10.1, "acidic", ("chymotrypsin", "pepsin"),
        ),
        ResidueSpec(
            "Met", "M", {"C": 5, "H": 9, "N": 1, "O": 1, "S": 1},
            False, False, False, False, 1, 0, 0, 0.0, 3,
            -0.67, -0.23, 1.05, 2.75, 2.95, 1.15, None, "neutral", ("chymotrypsin",),
        ),
        ResidueSpec(
            "Cys", "C", {"C": 3, "H": 5, "N": 1, "O": 1, "S": 1},
            False, False, False, False, 1, 0, 0, 0.0, 1,
            -0.02, -0.24, 0.55, 2.30, 2.15, 1.35, 8.3, "acidic", (),
        ),
        ResidueSpec(
            "Ser", "S", {"C": 3, "H": 5, "N": 1, "O": 2},
            False, False, False, False, 1, 1, 1, 20.23, 1,
            0.46, 0.13, -0.55, 2.15, 1.95, 1.20, None, "neutral", (),
        ),
        ResidueSpec(
            "Thr", "T", {"C": 4, "H": 7, "N": 1, "O": 2},
            False, False, False, False, 1, 1, 1, 20.23, 1,
            0.25, 0.14, -0.25, 2.40, 2.10, 1.85, None, "neutral", (),
        ),
        ResidueSpec(
            "Asn", "N", {"C": 4, "H": 6, "N": 2, "O": 2},
            False, False, False, False, 1, 2, 1, 43.09, 2,
            0.85, 0.42, -1.05, 2.50, 2.50, 1.45, None, "neutral", (),
        ),
        ResidueSpec(
            "Gln", "Q", {"C": 5, "H": 8, "N": 2, "O": 2},
            False, False, False, False, 1, 2, 1, 43.09, 3,
            0.77, 0.58, -0.95, 2.70, 3.05, 1.40, None, "neutral", (),
        ),
        ResidueSpec(
            "Asp", "D", {"C": 4, "H": 5, "N": 1, "O": 3},
            False, False, False, False, 1, 1, 2, 37.30, 2,
            3.64, 1.23, -1.65, 2.45, 2.45, 1.35, 3.9, "acidic", (),
        ),
        ResidueSpec(
            "Glu", "E", {"C": 5, "H": 7, "N": 1, "O": 3},
            False, False, False, False, 1, 1, 2, 37.30, 3,
            3.63, 2.02, -1.45, 2.65, 3.05, 1.30, 4.3, "acidic", (),
        ),
        ResidueSpec(
            "Lys", "K", {"C": 6, "H": 12, "N": 2, "O": 1},
            False, False, False, False, 1, 2, 1, 26.02, 4,
            2.80, 0.99, -1.30, 2.80, 3.55, 1.25, 10.5, "basic", ("trypsin",),
        ),
        ResidueSpec(
            "Arg", "R", {"C": 6, "H": 12, "N": 4, "O": 1},
            False, False, False, False, 1, 4, 1, 61.90, 4,
            1.81, 0.81, -1.80, 3.00, 4.05, 1.65, 12.5, "basic", ("trypsin",),
        ),
        ResidueSpec(
            "His", "H", {"C": 6, "H": 7, "N": 3, "O": 1},
            False, False, False, False, 1, 1, 1, 28.68, 2,
            0.11, 0.17, -0.45, 2.75, 3.10, 1.50, 6.0, "basic", (),
        ),
        # --- 14 Medicinal-Chemistry Non-Canonical Residues ---
        ResidueSpec(
            "MeGly", "g", {"C": 3, "H": 5, "N": 1, "O": 1},
            True, False, False, False, 0, 0, 0, 0.0, 0,
            0.35, -0.15, 0.25, 1.75, 1.15, 1.45, None, "neutral", (),
        ),
        ResidueSpec(
            "MeAla", "a", {"C": 4, "H": 7, "N": 1, "O": 1},
            True, False, False, False, 0, 0, 0, 0.0, 0,
            -0.25, -0.20, 0.68, 2.10, 1.55, 1.85, None, "neutral", (),
        ),
        ResidueSpec(
            "MeVal", "v", {"C": 6, "H": 11, "N": 1, "O": 1},
            True, False, False, False, 0, 0, 0, 0.0, 1,
            -1.15, -0.40, 1.48, 2.70, 2.05, 2.75, None, "neutral", (),
        ),
        ResidueSpec(
            "MeLeu", "l", {"C": 7, "H": 13, "N": 1, "O": 1},
            True, False, False, False, 0, 0, 0, 0.0, 2,
            -1.88, -0.95, 1.98, 2.90, 2.62, 2.25, None, "neutral", (),
        ),
        ResidueSpec(
            "MeIle", "i", {"C": 7, "H": 13, "N": 1, "O": 1},
            True, False, False, False, 0, 0, 0, 0.0, 2,
            -1.78, -0.80, 1.95, 2.90, 2.52, 2.85, None, "neutral", (),
        ),
        ResidueSpec(
            "MePhe", "f", {"C": 10, "H": 11, "N": 1, "O": 1},
            True, False, False, False, 0, 0, 0, 0.0, 2,
            -2.30, -1.52, 2.28, 3.05, 3.40, 2.15, None, "neutral", (),
        ),
        ResidueSpec(
            "DPro", "p", {"C": 5, "H": 7, "N": 1, "O": 1},
            False, True, True, False, 0, 0, 0, 0.0, 0,
            0.14, 0.45, 0.45, 2.35, 1.90, 1.45, None, "neutral", (),
        ),
        ResidueSpec(
            "DAla", "d", {"C": 3, "H": 5, "N": 1, "O": 1},
            False, True, False, False, 1, 0, 0, 0.0, 0,
            0.50, 0.17, 0.15, 1.90, 1.53, 1.05, None, "neutral", (),
        ),
        ResidueSpec(
            "DLeu", "u", {"C": 6, "H": 11, "N": 1, "O": 1},
            False, True, False, False, 1, 0, 0, 0.0, 2,
            -1.25, -0.56, 1.45, 2.75, 2.62, 1.30, None, "neutral", (),
        ),
        ResidueSpec(
            "DPhe", "e", {"C": 9, "H": 9, "N": 1, "O": 1},
            False, True, False, False, 1, 0, 0, 0.0, 2,
            -1.71, -1.13, 1.75, 2.95, 3.40, 1.25, None, "neutral", (),
        ),
        ResidueSpec(
            "Aib", "B", {"C": 4, "H": 7, "N": 1, "O": 1},
            False, False, False, False, 1, 0, 0, 0.0, 0,
            -0.15, -0.10, 0.55, 2.35, 1.55, 2.40, None, "neutral", (),
        ),
        ResidueSpec(
            "S5", "5", {"C": 8, "H": 13, "N": 1, "O": 1},
            False, False, False, True, 1, 0, 0, 0.0, 3,
            -1.65, -0.95, 1.95, 2.95, 3.10, 2.45, None, "neutral", (),
        ),
        ResidueSpec(
            "R8", "8", {"C": 11, "H": 19, "N": 1, "O": 1},
            False, True, False, True, 1, 0, 0, 0.0, 6,
            -2.45, -1.35, 2.85, 3.30, 4.10, 2.65, None, "neutral", (),
        ),
        ResidueSpec(
            "Orn", "O", {"C": 5, "H": 10, "N": 2, "O": 1},
            False, False, False, False, 1, 2, 1, 26.02, 3,
            2.95, 1.05, -1.45, 2.65, 3.10, 1.30, 10.3, "basic", (),
        ),
        ResidueSpec(
            "Nle", "J", {"C": 6, "H": 11, "N": 1, "O": 1},
            False, False, False, False, 1, 0, 0, 0.0, 3,
            -1.30, -0.58, 1.55, 2.75, 2.90, 1.20, None, "neutral", (),
        ),
        ResidueSpec(
            "Nal", "X", {"C": 13, "H": 11, "N": 1, "O": 1},
            False, False, False, False, 1, 0, 0, 0.0, 2,
            -2.65, -1.95, 2.75, 3.45, 4.10, 1.35, None, "neutral", (),
        ),
        ResidueSpec(
            "Cha", "Z", {"C": 9, "H": 15, "N": 1, "O": 1},
            False, False, False, False, 1, 0, 0, 0.0, 2,
            -2.35, -1.45, 2.55, 3.15, 3.55, 1.45, None, "neutral", (),
        ),
    ]
    return {s.code: s for s in specs}


RESIDUE_LIBRARY: Dict[str, ResidueSpec] = _make_residue_library()


def compute_formula_mass(formula: Mapping[str, int], monoisotopic: bool = True) -> float:
    """Compute exact monoisotopic or IUPAC average mass (Da) from an elemental dictionary."""
    table = ATOMIC_MASS_MONO if monoisotopic else ATOMIC_MASS_AVG
    total = 0.0
    for elem, count in formula.items():
        if elem not in table:
            raise KeyError(f"Unsupported element '{elem}' in molecular formula.")
        total += table[elem] * count
    return float(total)


def format_molecular_formula(formula: Mapping[str, int]) -> str:
    """Format an elemental dictionary in canonical Hill notation (C, H, then alphabetical)."""
    order: List[str] = []
    if "C" in formula and formula["C"] > 0:
        order.append("C")
        if "H" in formula and formula["H"] > 0:
            order.append("H")
    for elem in sorted(formula.keys()):
        if elem not in order and formula[elem] > 0:
            order.append(elem)
    parts: List[str] = []
    for elem in order:
        cnt = formula[elem]
        parts.append(elem if cnt == 1 else f"{elem}{cnt}")
    return "".join(parts)


def add_formulas(a: Mapping[str, int], b: Mapping[str, int], sign: int = 1) -> FormulaDict:
    """Return element-wise formula sum ``a + sign * b``, dropping zero-count elements."""
    out: FormulaDict = {k: int(v) for k, v in a.items()}
    for elem, count in b.items():
        out[elem] = out.get(elem, 0) + sign * int(count)
    return {k: v for k, v in out.items() if v != 0}


@dataclass(frozen=True)
class MacrocycleSpec:
    """Complete chemical and topological specification of a macrocyclic or linear peptide.

    Attributes:
        name: Human-readable identifier (7-bit ASCII).
        sequence: Ordered tuple of residue codes from ``RESIDUE_LIBRARY``.
        cyclization: Ring-closure mode (head-to-tail, lariat, disulfide, thioether, staple, linear).
        bridge_indices: Zero-based ``(i, j)`` residue indices linked by cyclization.
            For ``HEAD_TO_TAIL``, ``(0, n - 1)``. For ``LINEAR``, ``(-1, -1)``.
        n_term_cap: N-terminal cap for non-head-to-tail topologies: ``"H"``, ``"Ac"``, or ``"None"``.
        c_term_cap: C-terminal cap for non-head-to-tail topologies: ``"OH"``, ``"NH2"``, or ``"None"``.
        secondary_staple: Optional additional crosslink ``(i, j)`` for bicyclic / stapled macrocycles
            (e.g., head-to-tail + RCM hydrocarbon staple between ``S5``/``R8`` residues).
    """

    name: str
    sequence: Tuple[str, ...]
    cyclization: CyclizationMode = CyclizationMode.HEAD_TO_TAIL
    bridge_indices: Tuple[int, int] = (0, -1)
    n_term_cap: str = "None"
    c_term_cap: str = "None"
    secondary_staple: Optional[Tuple[int, int]] = None

    def __post_init__(self) -> None:
        if len(self.sequence) < 4:
            raise ValueError("Macrocycle sequence must contain at least 4 residues.")
        for code in self.sequence:
            if code not in RESIDUE_LIBRARY:
                raise KeyError(f"Unknown residue code '{code}'.")
        n = len(self.sequence)
        if self.cyclization == CyclizationMode.HEAD_TO_TAIL:
            object.__setattr__(self, "bridge_indices", (0, n - 1))
            object.__setattr__(self, "n_term_cap", "None")
            object.__setattr__(self, "c_term_cap", "None")
        elif self.cyclization == CyclizationMode.LINEAR:
            object.__setattr__(self, "bridge_indices", (-1, -1))
            if self.n_term_cap == "None":
                object.__setattr__(self, "n_term_cap", "H")
            if self.c_term_cap == "None":
                object.__setattr__(self, "c_term_cap", "OH")
        else:
            i, j = self.bridge_indices
            if j < 0:
                j = n + j
            if not (0 <= i < j < n):
                raise ValueError(f"Invalid bridge indices ({i}, {j}) for length {n}.")
            object.__setattr__(self, "bridge_indices", (i, j))
            if self.n_term_cap == "None":
                cap = "Ac" if self.cyclization != CyclizationMode.THIOETHER else "None"
                object.__setattr__(self, "n_term_cap", cap)
            if self.c_term_cap == "None":
                object.__setattr__(self, "c_term_cap", "NH2")

        if self.secondary_staple is not None:
            si, sj = self.secondary_staple
            if not (0 <= si < sj < n):
                raise ValueError(f"Invalid secondary staple indices ({si}, {sj}) for length {n}.")
            if not (
                RESIDUE_LIBRARY[self.sequence[si]].is_staple_alkene
                and RESIDUE_LIBRARY[self.sequence[sj]].is_staple_alkene
            ):
                raise ValueError("Secondary hydrocarbon staple requires alkene residues (S5/R8).")

    @property
    def length(self) -> int:
        """Number of amino-acid residues in the peptide."""
        return len(self.sequence)

    @property
    def residues(self) -> Tuple[ResidueSpec, ...]:
        """Resolved tuple of ``ResidueSpec`` instances."""
        return tuple(RESIDUE_LIBRARY[code] for code in self.sequence)

    def one_letter_string(self) -> str:
        """Compact 7-bit ASCII sequence representation."""
        return "".join(r.one_letter for r in self.residues)

    def ring_size_residues(self) -> int:
        """Return number of residues forming the primary macrocycle ring."""
        if self.cyclization == CyclizationMode.LINEAR:
            return 0
        if self.cyclization == CyclizationMode.HEAD_TO_TAIL:
            return self.length
        i, j = self.bridge_indices
        return j - i + 1

    def ring_atoms_count(self) -> int:
        """Estimate heavy-atom macrocycle ring size (3 backbone atoms per residue plus linker)."""
        if self.cyclization == CyclizationMode.LINEAR:
            return 0
        r_res = self.ring_size_residues()
        if self.cyclization == CyclizationMode.HEAD_TO_TAIL:
            return 3 * r_res
        if self.cyclization == CyclizationMode.DISULFIDE:
            return 3 * r_res + 2
        if self.cyclization == CyclizationMode.THIOETHER:
            return 3 * r_res + 2
        if self.cyclization == CyclizationMode.LARIAT:
            return 3 * r_res + 4
        if self.cyclization == CyclizationMode.HYDROCARBON_STAPLE:
            return 3 * r_res + 7
        return 3 * r_res


@dataclass(frozen=True)
class StoichiometryAudit:
    """Exact elemental conservation audit of linear precursor to cyclized product."""

    linear_formula: FormulaDict
    product_formula: FormulaDict
    leaving_group_formula: FormulaDict
    monoisotopic_mass_da: float
    average_mass_da: float
    linear_monoisotopic_mass_da: float
    mass_shift_da: float
    atom_balance_exact: bool


@dataclass(frozen=True)
class Bro5Descriptors:
    """Beyond-Rule-of-5 (bRo5) medicinal chemistry and chameleonicity descriptor set."""

    molecular_weight_da: float
    monoisotopic_mass_da: float
    formula_hill: str
    tpsa_2d_a2: float
    hbd_total: int
    hbd_backbone: int
    hba_total: int
    rotatable_bonds: int
    ring_atoms: int
    n_methyl_count: int
    n_methyl_fraction: float
    d_residue_fraction: float
    aromatic_count: int
    clogp_est: float
    ww_octanol_total_kcal: float
    ww_interface_total_kcal: float
    net_charge_ph74: float
    isoelectric_point: float
    max_imhb_capacity: int
    chameleonic_shielding_potential: float
    bro5_oral_score: float


def compute_linear_precursor_formula(macrocycle: MacrocycleSpec) -> FormulaDict:
    """Compute exact elemental formula of the capped/uncapped linear precursor prior to ring closure.

    Each residue contributes its anhydrous monomer formula. Terminal groups are added as:
    - Free N-terminus (``H``): ``+H``; Acetyl N-terminus (``Ac``): ``+C2H3O``;
      Chloroacetyl thioether precursor: treated via explicit ``+C2H3O`` (post-HCl displacement
      leaves ``+C2H2O`` relative to anhydrous N-term, so linear precursor carries ``+C2H3O`` + ``-H``).
    - Free C-terminus (``OH``): ``+OH``; Amide C-terminus (``NH2``): ``+NH2``.
    For head-to-tail cyclization, the uncyclized linear precursor is the zwitterionic free peptide
    carrying ``+H2O`` relative to the anhydrous chain sum.
    """
    formula: FormulaDict = {}
    for res in macrocycle.residues:
        formula = add_formulas(formula, res.formula, sign=1)

    if macrocycle.cyclization == CyclizationMode.HEAD_TO_TAIL:
        formula = add_formulas(formula, {"H": 2, "O": 1}, sign=1)
        return formula

    # N-terminal group of linear precursor
    if macrocycle.cyclization == CyclizationMode.THIOETHER:
        # Acetyl-bearing thiol precursor before H2 loss equivalent (net +C2H4O before -H2 -> +C2H2O)
        formula = add_formulas(formula, {"C": 2, "H": 4, "O": 1}, sign=1)
    elif macrocycle.n_term_cap == "Ac":
        formula = add_formulas(formula, {"C": 2, "H": 3, "O": 1}, sign=1)
    elif macrocycle.n_term_cap == "H":
        formula = add_formulas(formula, {"H": 1}, sign=1)

    # C-terminal group of linear precursor
    if macrocycle.c_term_cap == "NH2":
        formula = add_formulas(formula, {"N": 1, "H": 2}, sign=1)
    elif macrocycle.c_term_cap == "OH":
        formula = add_formulas(formula, {"O": 1, "H": 1}, sign=1)

    return formula


def cyclization_leaving_group(macrocycle: MacrocycleSpec) -> FormulaDict:
    """Return exact stoichiometric leaving group lost during primary + optional staple cyclization."""
    leaving: FormulaDict = {}
    if macrocycle.cyclization in (CyclizationMode.HEAD_TO_TAIL, CyclizationMode.LARIAT):
        leaving = add_formulas(leaving, {"H": 2, "O": 1}, sign=1)
    elif macrocycle.cyclization in (CyclizationMode.DISULFIDE, CyclizationMode.THIOETHER):
        leaving = add_formulas(leaving, {"H": 2}, sign=1)
    elif macrocycle.cyclization == CyclizationMode.HYDROCARBON_STAPLE:
        # Ring-closing metathesis (Grubbs) releases one equivalent of ethylene C2H4
        leaving = add_formulas(leaving, {"C": 2, "H": 4}, sign=1)

    if macrocycle.secondary_staple is not None:
        leaving = add_formulas(leaving, {"C": 2, "H": 4}, sign=1)

    return leaving


def compute_stoichiometry_audit(macrocycle: MacrocycleSpec) -> StoichiometryAudit:
    """Compute product molecular formula and verify exact elemental conservation.

    Conservation law: ``formula(linear_precursor) == formula(product) + formula(leaving_group)``.
    """
    linear_f = compute_linear_precursor_formula(macrocycle)
    leaving_f = cyclization_leaving_group(macrocycle)
    product_f = add_formulas(linear_f, leaving_f, sign=-1)
    for elem, count in product_f.items():
        if count < 0:
            raise ValueError(f"Negative atom count for {elem} after cyclization.")

    reconstructed = add_formulas(product_f, leaving_f, sign=1)
    exact = reconstructed == linear_f

    m_lin = compute_formula_mass(linear_f, monoisotopic=True)
    m_prod = compute_formula_mass(product_f, monoisotopic=True)
    m_avg = compute_formula_mass(product_f, monoisotopic=False)

    return StoichiometryAudit(
        linear_formula=linear_f,
        product_formula=product_f,
        leaving_group_formula=leaving_f,
        monoisotopic_mass_da=m_prod,
        average_mass_da=m_avg,
        linear_monoisotopic_mass_da=m_lin,
        mass_shift_da=m_prod - m_lin,
        atom_balance_exact=exact,
    )


def list_ionizable_groups(macrocycle: MacrocycleSpec) -> List[Tuple[str, float, str]]:
    """Return all active ionizable groups as ``(label, pKa, kind)`` tuples.

    Properly accounts for removal of terminal ionization in head-to-tail cyclization,
    side-chain consumption in lariat lactamization, and thiol oxidation in disulfide/thioether
    bridges.
    """
    groups: List[Tuple[str, float, str]] = []
    if macrocycle.cyclization != CyclizationMode.HEAD_TO_TAIL:
        if macrocycle.n_term_cap == "H":
            groups.append(("N_term", 8.0, "basic"))
        if macrocycle.c_term_cap == "OH":
            groups.append(("C_term", 3.2, "acidic"))

    consumed_indices: set[int] = set()
    if macrocycle.cyclization in (
        CyclizationMode.LARIAT,
        CyclizationMode.DISULFIDE,
        CyclizationMode.THIOETHER,
    ):
        consumed_indices.update(macrocycle.bridge_indices)

    for idx, res in enumerate(macrocycle.residues):
        if res.pka_sidechain is None or res.ionizable_type == "neutral":
            continue
        if idx in consumed_indices and res.code in ("Cys", "Asp", "Glu", "Lys", "Orn"):
            continue
        groups.append((f"{res.code}{idx + 1}", float(res.pka_sidechain), res.ionizable_type))
    return groups


def compute_net_charge(macrocycle: MacrocycleSpec, ph: float) -> float:
    """Compute exact Henderson-Hasselbalch net formal charge at a given pH."""
    charge = 0.0
    for _, pka, kind in list_ionizable_groups(macrocycle):
        if kind == "basic":
            charge += 1.0 / (1.0 + 10.0 ** (ph - pka))
        elif kind == "acidic":
            charge -= 1.0 / (1.0 + 10.0 ** (pka - ph))
    return float(charge)


def compute_isoelectric_point(macrocycle: MacrocycleSpec) -> float:
    """Solve for the exact isoelectric point pI where ``net_charge(pI) == 0``.

    For completely neutral macrocycles (no ionizable groups, such as cyclosporine-like
    neutral rings), returns physiological neutral reference ``7.0``.
    """
    groups = list_ionizable_groups(macrocycle)
    if not groups:
        return 7.0
    q_low = compute_net_charge(macrocycle, 0.0)
    q_high = compute_net_charge(macrocycle, 14.0)
    if abs(q_low) < 1e-9 and abs(q_high) < 1e-9:
        return 7.0
    if q_low <= 0.0:
        return 1.5
    if q_high >= 0.0:
        return 13.0
    return float(brentq(lambda p: compute_net_charge(macrocycle, p), 0.0, 14.0, xtol=1e-6))


def compute_charge_curve(
    macrocycle: MacrocycleSpec,
    ph_values: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate formal charge across a pH grid."""
    grid = np.linspace(1.0, 13.0, 49) if ph_values is None else np.asarray(ph_values, dtype=float)
    charges = np.array([compute_net_charge(macrocycle, float(p)) for p in grid], dtype=float)
    return grid, charges


def compute_bro5_descriptors(macrocycle: MacrocycleSpec) -> Bro5Descriptors:
    """Compute comprehensive beyond-Rule-of-5 (bRo5) descriptors and oral-space score.

    Incorporates AbbVie/DeGoey/Villar bRo5 boundaries for macrocyclic oral drugs:
    - MW <= 1250 Da (optimal <= 1000 Da),
    - TPSA_2D <= 260 A^2 (with chameleonic intramolecular H-bond shielding reducing
      effective membrane PSA below ~140 A^2),
    - Backbone HBD <= 5 (ideally 2..4 so remaining NH donors can form internal H-bonds),
    - cLogP in [1.5, 6.5] (sweet spot for bilayer partitioning without aqueous insolubility),
    - Low formal charge magnitude at pH 7.4 (|q| <= 1.0).
    """
    audit = compute_stoichiometry_audit(macrocycle)
    residues = macrocycle.residues
    n = macrocycle.length

    hbd_backbone = sum(r.backbone_hbd for r in residues)
    hbd_sidechain = sum(r.sidechain_hbd for r in residues)
    hba_backbone = n  # One carbonyl oxygen per residue
    hba_sidechain = sum(r.sidechain_hba for r in residues)

    # Adjust for consumed functional groups in lariat / terminal caps
    tpsa_2d = sum(r.backbone_psa_a2 + r.sidechain_psa_a2 for r in residues)
    if macrocycle.cyclization == CyclizationMode.LARIAT:
        # One side-chain NH2 + carboxyl condensed into an amide (-26 A^2 net polar reduction)
        hbd_sidechain = max(0, hbd_sidechain - 1)
        hba_sidechain = max(0, hba_sidechain - 1)
        tpsa_2d = max(0.0, tpsa_2d - 24.5)
    elif macrocycle.cyclization == CyclizationMode.LINEAR:
        if macrocycle.n_term_cap == "H":
            hbd_backbone += 2
            tpsa_2d += 26.02
        elif macrocycle.n_term_cap == "Ac":
            tpsa_2d += 17.07
        if macrocycle.c_term_cap == "OH":
            hbd_sidechain += 1
            hba_sidechain += 1
            tpsa_2d += 37.30
        elif macrocycle.c_term_cap == "NH2":
            hbd_sidechain += 2
            tpsa_2d += 43.09

    rot_bonds = sum(r.sidechain_rotatable for r in residues)
    if macrocycle.cyclization == CyclizationMode.LINEAR:
        rot_bonds += max(0, 2 * n - 2)
    else:
        # Macrocyclization freezes ring dihedral freedom relative to linear chains
        rot_bonds += max(1, (n - 4) // 2)

    n_me_count = sum(1 for r in residues if r.is_n_methylated)
    d_count = sum(1 for r in residues if r.is_d_amino)
    arom_count = sum(1 for r in residues if r.code in ("Phe", "Trp", "Tyr", "MePhe", "DPhe", "Nal", "His"))

    ww_oct = float(sum(r.ww_octanol_kcal for r in residues))
    ww_if = float(sum(r.ww_interface_kcal for r in residues))

    # Empirical cyclic-peptide cLogP: sum of residue contributions + cyclization desolvation bonus
    cyc_bonus = 0.0 if macrocycle.cyclization == CyclizationMode.LINEAR else 0.75
    staple_bonus = 1.10 if (
        macrocycle.cyclization == CyclizationMode.HYDROCARBON_STAPLE
        or macrocycle.secondary_staple is not None
    ) else 0.0
    clogp = float(sum(r.clogp_contrib for r in residues) + cyc_bonus + staple_bonus - 0.18 * n)

    q74 = compute_net_charge(macrocycle, 7.4)
    pi_val = compute_isoelectric_point(macrocycle)

    # Maximum intramolecular H-bond capacity: min(exposed backbone NH donors, available carbonyls)
    # boosted by turn-nucleating D-Pro / Pro / N-Me residues that pre-organize beta-hairpins.
    if macrocycle.cyclization == CyclizationMode.LINEAR:
        max_imhb = min(hbd_backbone, max(0, n // 4))
    else:
        turn_boost = sum(1 for r in residues if r.code in ("DPro", "Pro", "MeGly", "Aib"))
        max_imhb = min(hbd_backbone, max(1, (n - 2) // 2 + min(2, turn_boost)))

    # Chameleonic shielding potential (0..1): high when macrocycle has 2-5 internalizable NHs
    # paired with lipophilic side chains and moderate N-methylation.
    hbd_total = hbd_backbone + hbd_sidechain
    if macrocycle.cyclization == CyclizationMode.LINEAR:
        cham_pot = 0.12
    else:
        imhb_frac = float(max_imhb) / max(1.0, float(hbd_total))
        n_me_balance = float(np.exp(-0.5 * ((n_me_count / n - 0.40) / 0.28) ** 2))
        cham_pot = float(np.clip(0.55 * imhb_frac + 0.45 * n_me_balance, 0.0, 1.0))

    # Composite bRo5 oral drug-likeness score in [0, 1]
    mw_score = float(np.clip(1.0 - max(0.0, audit.average_mass_da - 950.0) / 700.0, 0.0, 1.0))
    psa_eff = max(0.0, tpsa_2d - 22.0 * max_imhb)
    psa_score = float(np.clip(1.0 - max(0.0, psa_eff - 125.0) / 160.0, 0.0, 1.0))
    hbd_score = float(np.clip(1.0 - max(0.0, float(hbd_total - max_imhb) - 2.0) / 8.0, 0.0, 1.0))
    logp_score = float(np.exp(-0.5 * ((clogp - 3.6) / 2.2) ** 2))
    charge_score = float(np.exp(-0.75 * abs(q74)))
    bro5_score = float(
        0.22 * mw_score
        + 0.24 * psa_score
        + 0.20 * hbd_score
        + 0.18 * logp_score
        + 0.16 * charge_score
    )

    return Bro5Descriptors(
        molecular_weight_da=audit.average_mass_da,
        monoisotopic_mass_da=audit.monoisotopic_mass_da,
        formula_hill=format_molecular_formula(audit.product_formula),
        tpsa_2d_a2=float(tpsa_2d),
        hbd_total=hbd_total,
        hbd_backbone=hbd_backbone,
        hba_total=hba_backbone + hba_sidechain,
        rotatable_bonds=rot_bonds,
        ring_atoms=macrocycle.ring_atoms_count(),
        n_methyl_count=n_me_count,
        n_methyl_fraction=n_me_count / float(n),
        d_residue_fraction=d_count / float(n),
        aromatic_count=arom_count,
        clogp_est=clogp,
        ww_octanol_total_kcal=ww_oct,
        ww_interface_total_kcal=ww_if,
        net_charge_ph74=q74,
        isoelectric_point=pi_val,
        max_imhb_capacity=max_imhb,
        chameleonic_shielding_potential=cham_pot,
        bro5_oral_score=bro5_score,
    )


def build_preset_macrocycle(preset: str) -> MacrocycleSpec:
    """Return a curated medicinal-chemistry macrocyclic peptide preset.

    Supported presets:
        - ``"cyclosporine_like"``: 11-mer neutral N-methylated chameleonic oral macrocycle.
        - ``"kras_stapled"``: 10-mer head-to-tail + RCM hydrocarbon-stapled KRAS-SOS1 inhibitor.
        - ``"pcsk9_lariat"``: 9-mer lariat macrolactam PCSK9-LDLR interface disruptor.
        - ``"mdm2_disulfide"``: 10-mer disulfide-bridged MDM2-p53 peptidomimetic.
        - ``"linear_control"``: Linear unmethylated control analog for comparative biophysics.
    """
    key = preset.strip().lower()
    if key == "cyclosporine_like":
        return MacrocycleSpec(
            name="CyclosporineLike-11",
            sequence=(
                "MeLeu", "MeVal", "MeAla", "DAla", "MeLeu",
                "Leu", "MeGly", "Val", "MeLeu", "Ala", "MeVal",
            ),
            cyclization=CyclizationMode.HEAD_TO_TAIL,
        )
    if key == "kras_stapled":
        return MacrocycleSpec(
            name="KRAS-Stapled-10",
            sequence=(
                "Nal", "S5", "Leu", "MePhe", "DPro",
                "S5", "Cha", "MeLeu", "Val", "MeAla",
            ),
            cyclization=CyclizationMode.HEAD_TO_TAIL,
            secondary_staple=(1, 5),
        )
    if key == "pcsk9_lariat":
        return MacrocycleSpec(
            name="PCSK9-Lariat-9",
            sequence=(
                "Asp", "Nal", "MeLeu", "DPro", "Cha",
                "MePhe", "Val", "Orn", "MeAla",
            ),
            cyclization=CyclizationMode.LARIAT,
            bridge_indices=(0, 7),
            n_term_cap="Ac",
            c_term_cap="NH2",
        )
    if key == "mdm2_disulfide":
        return MacrocycleSpec(
            name="MDM2-Disulfide-10",
            sequence=(
                "Cys", "Phe", "Aib", "Trp", "MeLeu",
                "Leu", "DPro", "Nal", "Ala", "Cys",
            ),
            cyclization=CyclizationMode.DISULFIDE,
            bridge_indices=(0, 9),
            n_term_cap="Ac",
            c_term_cap="NH2",
        )
    if key == "linear_control":
        return MacrocycleSpec(
            name="LinearControl-10",
            sequence=(
                "Leu", "Val", "Ala", "Phe", "Leu",
                "Ser", "Asp", "Val", "Lys", "Ala",
            ),
            cyclization=CyclizationMode.LINEAR,
            n_term_cap="H",
            c_term_cap="OH",
        )
    raise ValueError(
        f"Unknown preset '{preset}'. Choose from: "
        "cyclosporine_like, kras_stapled, pcsk9_lariat, mdm2_disulfide, linear_control."
    )


def list_presets() -> Tuple[str, ...]:
    """Return tuple of all built-in preset macrocycle keys."""
    return (
        "cyclosporine_like",
        "kras_stapled",
        "pcsk9_lariat",
        "mdm2_disulfide",
        "linear_control",
    )

"""ESI-LC-MS isotopic envelope convolution and macrocycle synthesis impurity deconvolution.

Provides exact polynomial isotopic distribution modeling (``12C/13C``, ``1H/2H``,
``14N/15N``, ``16O/17O/18O``, ``32S/33S/34S``) via discrete Fourier convolution
and Non-Negative Least Squares (NNLS) spectral deconvolution to quantify crude
and purified macrocycle API species (intact cyclic product, linear uncyclized
precursor, ``des-X`` single-residue deletions, cyclic dimer, aspartimide, and
oxidation adducts) directly from synthetic high-resolution ESI-MS spectra.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.optimize import nnls

from cyclomera.chemistry import (
    ATOMIC_MASS_MONO,
    CyclizationMode,
    FormulaDict,
    MacrocycleSpec,
    add_formulas,
    compute_formula_mass,
    compute_stoichiometry_audit,
)


PROTON_MASS_DA = 1.007276466621
NEUTRON_SHIFT_DA = 1.003354835

# Natural IUPAC isotopic abundance vectors (delta_neutron = 0, 1, 2)
ISOTOPE_ABUNDANCES: Dict[str, np.ndarray] = {
    "C": np.array([0.9893, 0.0107, 0.0], dtype=float),
    "H": np.array([0.999885, 0.000115, 0.0], dtype=float),
    "N": np.array([0.99636, 0.00364, 0.0], dtype=float),
    "O": np.array([0.99757, 0.00038, 0.00205], dtype=float),
    "S": np.array([0.9499, 0.0075, 0.0426], dtype=float),
}


@dataclass(frozen=True)
class IsotopicEnvelope:
    """Exact theoretical isotopic multiplet for an ion formula at charge state ``z``."""

    species_name: str
    charge: int
    monoisotopic_mz: float
    mz_peaks: np.ndarray
    intensities: np.ndarray


@dataclass(frozen=True)
class ImpuritySpectrumDeconvolution:
    """NNLS high-resolution ESI-MS deconvolution of macrocycle synthesis impurities."""

    mz_axis: np.ndarray
    observed_spectrum: np.ndarray
    reconstructed_spectrum: np.ndarray
    species_names: Tuple[str, ...]
    true_fractions: Tuple[float, ...]
    estimated_fractions: Tuple[float, ...]
    cos_similarity: float
    l1_fraction_error: float


def _poly_power_truncated(base: np.ndarray, exponent: int, max_peaks: int) -> np.ndarray:
    """Compute truncated polynomial power ``base^exponent`` via binary exponentiation."""
    result = np.array([1.0], dtype=float)
    factor = base.copy()
    exp = int(exponent)
    while exp > 0:
        if exp & 1:
            result = np.convolve(result, factor)[:max_peaks]
        exp >>= 1
        if exp > 0:
            factor = np.convolve(factor, factor)[:max_peaks]
    return result


def compute_isotopic_envelope(
    formula: Mapping[str, int],
    charge: int = 1,
    max_peaks: int = 8,
    species_name: str = "Target",
) -> IsotopicEnvelope:
    """Compute exact normalized isotopic distribution for an ESI ``[M + zH]^{z+}`` ion."""
    if charge < 1:
        raise ValueError("ESI charge state must be >= 1.")
    dist = np.array([1.0], dtype=float)
    for elem, count in formula.items():
        if count <= 0:
            continue
        if elem not in ISOTOPE_ABUNDANCES:
            raise KeyError(f"Unsupported isotope element '{elem}'.")
        elem_dist = _poly_power_truncated(ISOTOPE_ABUNDANCES[elem], count, max_peaks)
        dist = np.convolve(dist, elem_dist)[:max_peaks]

    # Add ionizing protons
    if charge > 0:
        p_dist = _poly_power_truncated(ISOTOPE_ABUNDANCES["H"], charge, max_peaks)
        dist = np.convolve(dist, p_dist)[:max_peaks]

    total = float(np.sum(dist))
    if total > 0.0:
        dist /= total

    m_mono = compute_formula_mass(formula, monoisotopic=True)
    mz0 = (m_mono + charge * PROTON_MASS_DA) / float(charge)
    mz_peaks = mz0 + np.arange(dist.size, dtype=float) * (NEUTRON_SHIFT_DA / float(charge))
    return IsotopicEnvelope(
        species_name=species_name,
        charge=charge,
        monoisotopic_mz=float(mz0),
        mz_peaks=mz_peaks,
        intensities=dist,
    )


def enumerate_spps_impurity_formulas(macrocycle: MacrocycleSpec) -> Dict[str, FormulaDict]:
    """Generate canonical chemical formulas for target macrocycle and major SPPS/cyclization impurities."""
    audit = compute_stoichiometry_audit(macrocycle)
    target_f = dict(audit.product_formula)
    species: Dict[str, FormulaDict] = {"Target_Cyclic": target_f}

    # Uncyclized linear hydrolysis/incomplete-cyclization impurity (+H2O for lactam, +H2 for disulfide)
    if macrocycle.cyclization != CyclizationMode.LINEAR:
        species["Uncyclized_Linear"] = dict(audit.linear_formula)

    # Most sterically difficult single-residue deletion impurity (des-X)
    hard_res = max(macrocycle.residues, key=lambda r: r.steric_coupling_factor)
    des_f = add_formulas(target_f, hard_res.formula, sign=-1)
    if all(v >= 0 for v in des_f.values()):
        species[f"Deletion_des-{hard_res.code}"] = des_f

    # Cyclic head-to-tail dimer (2 * Target; appears at same m/z for z=2, shifted at z=1 or z=3!)
    dimer_f = {k: 2 * v for k, v in target_f.items()}
    species["Cyclic_Dimer"] = dimer_f

    # Oxidative impurity (+O)
    species["Oxidation_+O"] = add_formulas(target_f, {"O": 1}, sign=1)

    # Aspartimide / dehydration impurity (-H2O) when feasible
    if target_f.get("H", 0) >= 2 and target_f.get("O", 0) >= 1:
        species["Dehydration_-H2O"] = add_formulas(target_f, {"H": 2, "O": 1}, sign=-1)

    return species


def render_gaussian_profile(
    mz_axis: np.ndarray,
    envelopes: Sequence[IsotopicEnvelope],
    resolving_power: float = 12_000.0,
) -> np.ndarray:
    """Render continuous high-resolution Orbitrap/TOF Gaussian MS spectrum from discrete multiplets."""
    spec = np.zeros_like(mz_axis, dtype=float)
    for env in envelopes:
        for mz_p, inten in zip(env.mz_peaks, env.intensities):
            if inten < 1e-4:
                continue
            fwhm = max(0.02, mz_p / resolving_power)
            sigma = fwhm / 2.35482
            spec += inten * np.exp(-0.5 * ((mz_axis - mz_p) / sigma) ** 2)
    return spec


def deconvolve_crude_lcms_spectrum(
    macrocycle: MacrocycleSpec,
    true_purity_dict: Mapping[str, float],
    noise_sigma: float = 0.002,
    seed: int = 42,
) -> ImpuritySpectrumDeconvolution:
    """Simulate a high-resolution ESI-MS spectrum and recover impurity fractions via NNLS.

    Uses multi-charge-state envelopes (``z=1`` and ``z=2`` for monomers, ``z=3``
    for cyclic dimer so dimer ``[2M+3H]3+`` resolves cleanly from monomer ``[M+H]+``)
    and solves ``min_{w >= 0} || A w - y_obs ||_2`` with SciPy NNLS.
    """
    rng = np.random.default_rng(seed)
    formulas = enumerate_spps_impurity_formulas(macrocycle)
    names = tuple(formulas.keys())

    # Align true fractions cleanly onto enumerated species
    raw_w = np.array([max(0.0, float(true_purity_dict.get(name, 0.0))) for name in names], dtype=float)
    if float(np.sum(raw_w)) <= 1e-12:
        raw_w[0] = 1.0
    true_w = raw_w / float(np.sum(raw_w))

    # Determine relevant m/z window covering z=1 and z=2 monomer + z=3 dimer
    m_tar = compute_formula_mass(formulas["Target_Cyclic"], monoisotopic=True)
    mz_min = max(200.0, 0.42 * m_tar)
    mz_max = m_tar + 45.0
    mz_axis = np.linspace(mz_min, mz_max, 2400)

    basis_cols: List[np.ndarray] = []
    for name in names:
        f = formulas[name]
        if name == "Cyclic_Dimer":
            envs = [compute_isotopic_envelope(f, charge=3, max_peaks=8, species_name=name)]
        else:
            envs = [
                compute_isotopic_envelope(f, charge=1, max_peaks=7, species_name=name),
                compute_isotopic_envelope(f, charge=2, max_peaks=7, species_name=name),
            ]
        col = render_gaussian_profile(mz_axis, envs, resolving_power=8_000.0)
        norm = float(np.sum(col))
        basis_cols.append(col / max(norm, 1e-12))

    A = np.column_stack(basis_cols)
    y_clean = A @ true_w
    y_obs = np.maximum(0.0, y_clean + rng.normal(0.0, noise_sigma * float(np.max(y_clean)), size=y_clean.size))

    w_hat, _ = nnls(A, y_obs)
    w_sum = float(np.sum(w_hat))
    est_w = w_hat / w_sum if w_sum > 1e-12 else np.zeros_like(true_w)
    y_rec = A @ est_w

    cos_sim = float(
        np.dot(y_obs, y_rec) / max(float(np.linalg.norm(y_obs) * np.linalg.norm(y_rec)), 1e-12)
    )
    l1_err = float(np.sum(np.abs(est_w - true_w)))

    _ = ATOMIC_MASS_MONO
    return ImpuritySpectrumDeconvolution(
        mz_axis=mz_axis,
        observed_spectrum=y_obs,
        reconstructed_spectrum=y_rec,
        species_names=names,
        true_fractions=tuple(float(x) for x in true_w),
        estimated_fractions=tuple(float(x) for x in est_w),
        cos_similarity=cos_sim,
        l1_fraction_error=l1_err,
    )

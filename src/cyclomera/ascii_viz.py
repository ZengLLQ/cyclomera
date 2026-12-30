"""Pure 7-bit ASCII terminal visualizers for macrocycles, membranes, chromatograms, PLC & UQ.

Strictly emits ASCII characters in the range ``0x20..0x7E`` plus ``\\n`` so every
CLI command and example script renders cleanly across Windows cp1252, macOS,
and headless Linux CI consoles with zero ``UnicodeEncodeError`` risk.
"""

from __future__ import annotations

from typing import List, Mapping, Sequence

import numpy as np

from cyclomera.calibration_uq import GlobalUqResult
from cyclomera.chemistry import MacrocycleSpec
from cyclomera.conformer_md import ChameleonicEnsembleResult
from cyclomera.flow_spps import FlowSppsCampaignResult
from cyclomera.permeability import BilayerPermeabilityResult
from cyclomera.plc_control import LadderRung
from cyclomera.ppi_design import Nsga2DesignResult


def assert_pure_ascii(text: str) -> str:
    """Verify every character is strictly 7-bit ASCII (codepoint < 128)."""
    for ch in text:
        if ord(ch) >= 128:
            raise ValueError(f"Non-ASCII character detected: U+{ord(ch):04X}")
    return text


def render_macrocycle_ring_diagram(
    macrocycle: MacrocycleSpec,
    ensemble: ChameleonicEnsembleResult,
) -> str:
    """Render an ASCII ring topology wheel highlighting N-Me, D-aa, and membrane IMHB links."""
    n = macrocycle.length
    imhb_pairs = ensemble.best_membrane_state.membrane_energy.imhb_pairs
    lines: List[str] = [
        f"+--- MACROCYCLE TOPOLOGY: {macrocycle.name} ({macrocycle.cyclization.value}) ---+",
    ]
    row_tokens: List[str] = []
    for i, res in enumerate(macrocycle.residues):
        tag = "*" if res.is_n_methylated else ("D" if res.is_d_amino else " ")
        row_tokens.append(f"[{i + 1:02d}:{res.code}{tag}]")
    mid = (n + 1) // 2
    top = " -- ".join(row_tokens[:mid])
    bot = " -- ".join(reversed(row_tokens[mid:]))
    lines.append("  /-> " + top + " --\\")
    lines.append("  |   " + " " * max(1, len(top) - 2) + "   |")
    lines.append("  \\-- " + bot.ljust(len(top)) + " <-/")
    lines.append("  Legend: '*' = N-methylated amide, 'D' = D-stereocenter")
    if macrocycle.secondary_staple is not None:
        si, sj = macrocycle.secondary_staple
        r1, r2 = macrocycle.sequence[si], macrocycle.sequence[sj]
        lines.append(f"  Hydrocarbon RCM Staple: Res {si + 1} ({r1}) === Res {sj + 1} ({r2})")
    if imhb_pairs:
        pairs_str = ", ".join(f"NH({i + 1})..O({j + 1})" for i, j in imhb_pairs[:6])
        lines.append(f"  Membrane IMHB Network ({len(imhb_pairs)} bonds): {pairs_str}")
    else:
        lines.append("  Membrane IMHB Network: 0 strong backbone H-bonds detected")
    lines.append(
        f"  Chameleonic PSA_3D: Water={ensemble.mean_psa_water_a2:.1f} A^2 -> "
        f"Membrane={ensemble.mean_psa_membrane_a2:.1f} A^2 (DeltaPSA={ensemble.delta_psa_chameleonic_a2:+.1f} A^2)"
    )
    return assert_pure_ascii("\n".join(lines))


def render_ramachandran_plot(
    ensemble: ChameleonicEnsembleResult,
    width: int = 44,
    height: int = 16,
) -> str:
    """Render a 7-bit ASCII Ramachandran (phi vs psi) plot for water ('w') and membrane ('M') states."""
    grid = [["." for _ in range(width)] for _ in range(height)]
    mid_x = width // 2
    mid_y = height // 2
    for r in range(height):
        grid[r][mid_x] = "|"
    for c in range(width):
        grid[mid_y][c] = "-"
    grid[mid_y][mid_x] = "+"

    def _plot_angles(phi_rad: np.ndarray, psi_rad: np.ndarray, ch: str) -> None:
        for p, q in zip(phi_rad, psi_rad):
            px = float(np.rad2deg(p))
            py = float(np.rad2deg(q))
            col = int(np.clip((px + 180.0) / 360.0 * (width - 1), 0, width - 1))
            row = int(np.clip((180.0 - py) / 360.0 * (height - 1), 0, height - 1))
            grid[row][col] = ch

    for st in ensemble.water_ensemble[:6]:
        _plot_angles(st.conformer.phi, st.conformer.psi, "w")
    for st in ensemble.membrane_ensemble[:6]:
        _plot_angles(st.conformer.phi, st.conformer.psi, "M")

    lines = ["RAMACHANDRAN MAP (w=Water eps=78.4, M=Membrane eps=2.5; phi/psi in [-180,+180] deg)"]
    lines.append("  +180 +" + "-" * width + "+")
    for r in range(height):
        lbl = "   0 " if r == mid_y else "     "
        lines.append(f"{lbl}|" + "".join(grid[r]) + "|")
    lines.append("  -180 +" + "-" * width + "+")
    lines.append("       -180" + " " * (mid_x - 5) + "0" + " " * (width - mid_x - 5) + "+180 (phi)")
    return assert_pure_ascii("\n".join(lines))


def render_bilayer_profile_chart(
    perm: BilayerPermeabilityResult,
    width: int = 56,
    height: int = 12,
) -> str:
    """Render coupled lipid bilayer transfer free-energy DeltaG(z) profile in pure ASCII."""
    z = perm.z_grid_a
    dg = perm.dg_transfer_kcal
    y_min = float(min(-1.0, np.min(dg)))
    y_max = float(max(2.0, np.max(dg)))
    span = max(y_max - y_min, 1e-6)

    grid = [[" " for _ in range(width)] for _ in range(height)]
    zero_row = int(np.clip(round((y_max - 0.0) / span * (height - 1)), 0, height - 1))
    for c in range(width):
        grid[zero_row][c] = "-"

    # Sample z across width
    x_idx = np.linspace(0, len(z) - 1, width).astype(int)
    for c, idx in enumerate(x_idx):
        row = int(np.clip(round((y_max - float(dg[idx])) / span * (height - 1)), 0, height - 1))
        grid[row][c] = "*"

    lines = [
        f"BILAYER TRANSFER FREE ENERGY DeltaG(z) [kcal/mol]  "
        f"Barrier={perm.dg_barrier_kcal:.2f} kcal/mol  logPe={perm.log10_p_eff:.2f}",
    ]
    for r in range(height):
        y_val = y_max - (r / max(1, height - 1)) * span
        lines.append(f" {y_val:5.1f} |" + "".join(grid[r]) + "|")
    lines.append("       +" + "-" * width + "+")
    lines.append("       -24A (Water)    -15A (Head)    0A (Core)    +15A (Head)    +24A")
    return assert_pure_ascii("\n".join(lines))


def render_pareto_front_chart(
    design: Nsga2DesignResult,
    width: int = 50,
    height: int = 12,
) -> str:
    """Render 2D ASCII Pareto front projection: Binding Affinity (DeltaG) vs Passive Permeability."""
    pts_all = design.all_final_population
    xs = np.array([c.delta_g_bind_kcal for c in pts_all], dtype=float)
    ys = np.array([c.log10_p_eff for c in pts_all], dtype=float)
    x_min, x_max = float(np.min(xs)) - 0.3, float(np.max(xs)) + 0.3
    y_min, y_max = float(np.min(ys)) - 0.2, float(np.max(ys)) + 0.2
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)

    grid = [[" " for _ in range(width)] for _ in range(height)]
    for c in pts_all:
        col = int(np.clip((c.delta_g_bind_kcal - x_min) / x_span * (width - 1), 0, width - 1))
        row = int(np.clip((y_max - c.log10_p_eff) / y_span * (height - 1), 0, height - 1))
        grid[row][col] = "."
    for c in design.pareto_front:
        col = int(np.clip((c.delta_g_bind_kcal - x_min) / x_span * (width - 1), 0, width - 1))
        row = int(np.clip((y_max - c.log10_p_eff) / y_span * (height - 1), 0, height - 1))
        grid[row][col] = "#"
    best = design.best_balanced
    b_col = int(np.clip((best.delta_g_bind_kcal - x_min) / x_span * (width - 1), 0, width - 1))
    b_row = int(np.clip((y_max - best.log10_p_eff) / y_span * (height - 1), 0, height - 1))
    grid[b_row][b_col] = "@"

    lines = [
        f"NSGA-II PARETO FRONT ({design.target_id})  #=Pareto({len(design.pareto_front)})  @=Champion  .=Dominated",
    ]
    for r in range(height):
        yv = y_max - (r / max(1, height - 1)) * y_span
        lines.append(f" {yv:5.2f} |" + "".join(grid[r]) + "|")
    lines.append("       +" + "-" * width + "+")
    lines.append(f"  logPe {x_min:5.1f} kcal/mol (stronger bind) <--- DeltaG_bind ---> {x_max:5.1f}")
    return assert_pure_ascii("\n".join(lines))


def render_chromatogram_chart(
    campaign: FlowSppsCampaignResult,
    width: int = 58,
    height: int = 10,
) -> str:
    """Render preparative RP-HPLC chromatogram with target (#), impurities (:), and heart-cut brackets."""
    hp = campaign.prep_hplc
    t = hp.time_min
    tot = hp.target_elution_mg_min + hp.deletion_elution_mg_min + hp.epimer_elution_mg_min
    y_max = max(float(np.max(tot)), 1e-6)

    grid = [[" " for _ in range(width)] for _ in range(height)]
    x_idx = np.linspace(0, len(t) - 1, width).astype(int)
    cut_l_col = int(np.clip(round((hp.cut_start_min / max(float(t[-1]), 1e-6)) * (width - 1)), 0, width - 1))
    cut_r_col = int(np.clip(round((hp.cut_end_min / max(float(t[-1]), 1e-6)) * (width - 1)), 0, width - 1))

    for col, idx in enumerate(x_idx):
        h_tot = int(np.clip(round(float(tot[idx]) / y_max * (height - 1)), 0, height - 1))
        h_tar = int(np.clip(round(float(hp.target_elution_mg_min[idx]) / y_max * (height - 1)), 0, height - 1))
        for r in range(height - 1, height - 1 - h_tot, -1):
            grid[r][col] = ":"
        for r in range(height - 1, height - 1 - h_tar, -1):
            grid[r][col] = "#"

    cut_bar = [" " for _ in range(width)]
    cut_bar[cut_l_col] = "["
    cut_bar[cut_r_col] = "]"
    for c in range(cut_l_col + 1, cut_r_col):
        cut_bar[c] = "="

    lines = [
        f"PREP RP-HPLC CHROMATOGRAM  Purity={100.0 * hp.purified_purity_frac:.2f}%  "
        f"Recovery={100.0 * hp.purified_recovery_frac:.1f}%  Cut=[{hp.cut_start_min:.1f},{hp.cut_end_min:.1f}] min",
    ]
    for r in range(height):
        lines.append("  |" + "".join(grid[r]) + "|")
    lines.append("  +" + "-" * width + "+")
    lines.append("   " + "".join(cut_bar) + "  (Heart-Cut)")
    lines.append(f"  0.0 min  (#=Target Macrocycle, :=Deletion/Epimer)  {t[-1]:.1f} min")
    return assert_pure_ascii("\n".join(lines))


def render_ladder_logic_diagram(
    rungs: Sequence[LadderRung],
    tags: Mapping[str, object],
) -> str:
    """Render live IEC 61131-3 Ladder Logic safety interlock rungs in pure 7-bit ASCII."""
    lines = ["IEC 61131-3 LADDER LOGIC SAFETY INTERLOCK STATE (Power Rails |...|)"]
    for rung in rungs:
        coil_on = bool(tags.get(rung.coil_tag, False))
        coil_sym = "(*)" if coil_on else "( )"
        lines.append(f"  [{rung.name}]")
        for b_idx, branch in enumerate(rung.branches):
            parts: List[str] = []
            for ct in branch:
                sym = "/" if ct.normally_closed else " "
                state = "1" if ct.energized(tags) else "0"
                parts.append(f"[{sym}{ct.tag}={state}]")
            prefix = "  |--" if b_idx == 0 else "  |+-"
            suffix = f"--{coil_sym} {rung.coil_tag}--|" if b_idx == 0 else "--+"
            lines.append(prefix + "--".join(parts) + suffix)
    return assert_pure_ascii("\n".join(lines))


def render_sobol_tornado_chart(uq: GlobalUqResult, bar_width: int = 34) -> str:
    """Render Jansen-Saltelli Sobol S1 ('#') and ST ('=') sensitivity tornado chart."""
    sorted_idx = sorted(uq.sobol, key=lambda s: s.st, reverse=True)
    max_val = max(1.0, max((s.st for s in sorted_idx), default=1.0))
    lines = [
        f"SOBOL GLOBAL SENSITIVITY TORNADO: {uq.output_name}",
        f"  Mean={uq.mean_output:.3f}  Std={uq.std_output:.3f}  [P05, P95]=[{uq.p05_output:.3f}, {uq.p95_output:.3f}]",
        "  Parameter                 | S1 (#) / ST (=)                      |  S1    ST",
        "  --------------------------+--------------------------------------+-------------",
    ]
    for item in sorted_idx:
        n_s1 = int(np.clip(round(max(0.0, item.s1) / max_val * bar_width), 0, bar_width))
        n_st = int(np.clip(round(max(0.0, item.st) / max_val * bar_width), 0, bar_width))
        bar = "#" * n_s1 + "=" * max(0, n_st - n_s1)
        lines.append(
            f"  {item.parameter:<25s} | {bar:<{bar_width}s}   | {item.s1:5.2f} {item.st:5.2f}"
        )
    return assert_pure_ascii("\n".join(lines))

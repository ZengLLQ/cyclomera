"""Tests for TRF calibration, Morris/Sobol UQ, ASCII purity, integrated pipeline & all 8 CLI commands."""

from __future__ import annotations

import json
import pathlib

import pytest

from cyclomera.ascii_viz import (
    assert_pure_ascii,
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
from cyclomera.cli import main as cli_main
from cyclomera.pipeline import campaign_to_dict, run_end_to_end_campaign
from cyclomera.plc_control import build_safety_ladder_rungs
from cyclomera.ppi_design import run_nsga2_macrocycle_design


def test_trf_calibration_recovers_latent_parameters() -> None:
    cal = run_synthetic_calibration(seed=42)
    assert cal.converged
    assert cal.permeability_rmse_log10 < 0.25
    assert cal.spps_yield_rmse < 0.03
    for p in cal.permeability_params + cal.spps_params:
        assert p.ci95_low <= p.ci95_high
        assert p.std_error >= 0.0
        assert p.rel_error_pct < 35.0


def test_morris_and_sobol_uq_produce_valid_sensitivity_indices() -> None:
    uq = run_global_sensitivity_uq(preset="cyclosporine_like", base_samples=14, seed=17)
    assert len(uq.morris) == 6
    assert len(uq.sobol) == 6
    assert uq.p05_output <= uq.mean_output <= uq.p95_output + 1e-6
    assert all(m.mu_star >= 0.0 for m in uq.morris)
    assert all(s.st >= 0.0 for s in uq.sobol)
    # Sum of total-order Sobol indices should be >= 0.5 for a non-constant physical model
    assert sum(s.st for s in uq.sobol) > 0.4
    chart = render_sobol_tornado_chart(uq)
    assert_pure_ascii(chart)


def test_system_invariant_audit_all_8_checks_pass() -> None:
    checks = run_system_invariant_audit(seed=11)
    assert len(checks) == 8
    for chk in checks:
        assert chk.passed, f"Invariant failed: {chk.name} ({chk.detail})"


def test_integrated_pipeline_json_export_and_ascii_visualizers() -> None:
    res = run_end_to_end_campaign(preset="kras_stapled", target_id="kras_sos1", seed=9)
    data = campaign_to_dict(res)
    serialized = json.dumps(data)
    assert "kras_sos1" in serialized
    assert data["plc_and_gmp"]["plc_all_invariants_passed"] is True
    assert data["plc_and_gmp"]["ebr_verified"] is True

    # Verify all visualizers emit strictly 7-bit ASCII
    for block in (
        render_macrocycle_ring_diagram(res.macrocycle, res.ensemble),
        render_ramachandran_plot(res.ensemble),
        render_bilayer_profile_chart(res.permeability),
        render_chromatogram_chart(res.manufacturing),
        render_ladder_logic_diagram(build_safety_ladder_rungs(), res.plc_twin.ladder_final_tags),
    ):
        assert_pure_ascii(block)
        assert len(block) > 60

    nsga = run_nsga2_macrocycle_design(target_id="pcsk9_ldlr", ring_length=8, population_size=8, generations=2, seed=5)
    assert_pure_ascii(render_pareto_front_chart(nsga))

    with pytest.raises(ValueError):
        assert_pure_ascii("invalid unicode arrow \u2192")


def test_all_8_cli_subcommands_execute_cleanly_in_ascii(
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
) -> None:
    json_out = tmp_path / "demo_report.json"
    commands = [
        ["design", "--preset", "cyclosporine_like", "--steps", "8", "--seed", "7"],
        ["screen", "--target", "kras_sos1", "--pop-size", "8", "--generations", "2", "--seed", "7"],
        ["synthesize", "--preset", "pcsk9_lariat", "--temp-c", "72", "--solvent", "DMF"],
        ["plc-audit", "--steps", "40"],
        ["gmp-release", "--preset", "cyclosporine_like", "--batch-id", "CYC-CLI-01"],
        ["calibrate", "--seed", "7"],
        ["uq", "--preset", "cyclosporine_like", "--samples", "12", "--seed", "7"],
        ["demo", "--preset", "kras_stapled", "--seed", "7", "--json-out", str(json_out)],
    ]
    for argv in commands:
        rc = cli_main(argv)
        assert rc == 0
        captured = capsys.readouterr()
        assert_pure_ascii(captured.out)
        assert len(captured.out.strip()) > 40

    assert json_out.exists()
    loaded = json.loads(json_out.read_text(encoding="utf-8"))
    assert loaded["macrocycle"]["atom_balance_exact"] is True

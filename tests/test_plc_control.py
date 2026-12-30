"""Tests for IEC 61131-3 ST compiler, timers/PID, Ladder Logic, 512-state proof & ISA-88 twin."""

from __future__ import annotations

import pytest

from cyclomera.plc_control import (
    AntiWindupPid,
    FLOW_SPPS_PLC_ST_PROGRAM,
    Isa88State,
    PlcRuntime,
    TonTimer,
    TofTimer,
    UpCounter,
    build_safety_ladder_rungs,
    compile_st_program,
    run_closed_loop_plc_twin,
    verify_plc_safety_interlocks,
)


def test_iec61131_function_blocks_ton_tof_ctu_pid() -> None:
    ton = TonTimer(pt_s=2.0)
    assert not ton.step(True, 1.0)
    assert ton.step(True, 1.0)
    assert not ton.step(False, 0.5)

    tof = TofTimer(pt_s=1.5)
    assert tof.step(True, 0.5)
    assert tof.step(False, 1.0)
    assert not tof.step(False, 1.0)

    ctu = UpCounter(pv=2)
    assert not ctu.step(True, False)
    assert not ctu.step(True, False)  # Same high level -> no new rising edge
    assert not ctu.step(False, False)
    assert ctu.step(True, False)
    assert not ctu.step(False, True) and ctu.cv == 0

    pid = AntiWindupPid(kp=2.0, ki=0.5, kd=0.1, out_min=0.0, out_max=100.0)
    out1 = pid.step(75.0, 25.0, 0.5, enable=True)
    assert 0.0 < out1 <= 100.0
    assert pid.step(75.0, 25.0, 0.5, enable=False) == 0.0


def test_st_compiler_executes_conditionals_and_expressions() -> None:
    src = """
    (* Test ST program *)
    A := 10.0 + 2.0 * 5.0;
    IF A > 15.0 AND NOT FALSE THEN
        B := MIN(A, 18.0);
        FLAG := TRUE;
    ELSIF A = 10.0 THEN
        B := 1.0;
    ELSE
        B := 0.0;
    END_IF;
    """
    ast = compile_st_program(src)
    assert len(ast) == 2
    rt = PlcRuntime(src)
    out = rt.execute_scan({})
    assert out["A"] == 20.0
    assert out["B"] == 18.0
    assert out["FLAG"] is True

    with pytest.raises(SyntaxError):
        compile_st_program("IF X > 1 THEN Y := 2;")


def test_formal_512_state_safety_verification_proves_all_invariants() -> None:
    audit = verify_plc_safety_interlocks(FLOW_SPPS_PLC_ST_PROGRAM)
    assert audit.total_states_verified == 512
    assert audit.all_invariants_passed
    assert audit.st_ld_equivalence_exact
    assert all(inv.passed for inv in audit.invariants)


def test_unsafe_plc_program_is_caught_by_formal_verifier() -> None:
    # Deliberately introduce a dangerous bug where MANUAL_PUMP_CMD overrides E_STOP!
    buggy = FLOW_SPPS_PLC_ST_PROGRAM.replace(
        "SYRINGE_PUMP_RUN := FALSE;",
        "SYRINGE_PUMP_RUN := MANUAL_PUMP_CMD;",
    )
    audit = verify_plc_safety_interlocks(buggy)
    assert not audit.all_invariants_passed
    failed_ids = {inv.invariant_id for inv in audit.invariants if not inv.passed}
    assert "INV-01-ESTOP" in failed_ids
    assert "INV-05-NO-OVERRIDE" in failed_ids


def test_closed_loop_isa88_twin_recovers_from_pressure_spike_and_tracks_setpoint() -> None:
    twin = run_closed_loop_plc_twin(
        n_steps=80,
        dt_s=0.5,
        temp_setpoint_c=75.0,
        inject_pressure_spike_step=44,
    )
    assert twin.safety_audit.all_invariants_passed
    assert twin.safety_trips_count >= 1
    assert any(s.bypass_relief_open for s in twin.snapshots)
    assert any(s.isa88_state == Isa88State.HOLDING for s in twin.snapshots)
    assert twin.final_state == Isa88State.COMPLETE
    assert twin.setpoint_tracking_rmse_c < 4.5
    assert len(build_safety_ladder_rungs()) == 4

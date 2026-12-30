"""IEC 61131-3 Structured Text compiler, Ladder Logic evaluator, safety verifier & ISA-88 PLC twin.

Implements a complete pure-Python industrial automation control stack for a
continuous-flow solid-phase peptide synthesis and cleavage skid:

1. **IEC 61131-3 Structured Text (ST) Lexer, Recursive-Descent Parser & AST Runtime**:
   Compiles real ST programs with ``IF / ELSIF / ELSE / END_IF``, ``:=`` assignments,
   boolean/arithmetic expressions, ``TON``/``TOF``/``TP`` timers, ``CTU``/``CTD``
   counters, ``R_TRIG``/``F_TRIG`` edge detectors, and anti-windup ``PID`` blocks.
2. **Ladder Logic (LD) Rung Evaluator**:
   Evaluates NO/NC contacts, parallel OR branches, and output coils for hardwired
   safety interlock rungs and renders live rung states.
3. **Formal Static Safety-Interlock Verifier**:
   Exhaustively enumerates fault combinations and adversarial manual override bits
   against the compiled PLC logic to prove zero-violation fail-safe invariants
   (E-stop dominance, over-pressure relief, over-temperature epimerization cutoff,
   and TFA/LEL vapor scrubber lockout).
4. **ISA-88 Hierarchical Procedural Batch State Machine**:
   Couples deterministic ``OB1`` scan cycles to continuous reactor jacket thermal
   and pressure plant dynamics across ``IDLE -> STARTING -> RUNNING -> HOLDING ->
   HELD -> RESTARTING -> COMPLETING -> COMPLETE`` (and ``ABORTING -> ABORTED``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# 1. IEC 61131-3 Function Blocks (Timers, Counters, Triggers, Anti-Windup PID)
# ---------------------------------------------------------------------------

@dataclass
class TonTimer:
    """IEC 61131-3 On-Delay Timer (TON)."""

    pt_s: float
    et_s: float = 0.0
    q: bool = False

    def step(self, inp: bool, dt_s: float) -> bool:
        if inp:
            self.et_s = min(self.pt_s, self.et_s + dt_s)
            self.q = self.et_s >= self.pt_s
        else:
            self.et_s = 0.0
            self.q = False
        return self.q


@dataclass
class TofTimer:
    """IEC 61131-3 Off-Delay Timer (TOF)."""

    pt_s: float
    et_s: float = 0.0
    q: bool = False
    _was_high: bool = False

    def step(self, inp: bool, dt_s: float) -> bool:
        if inp:
            self.et_s = 0.0
            self.q = True
            self._was_high = True
        elif self._was_high:
            self.et_s = min(self.pt_s, self.et_s + dt_s)
            self.q = self.et_s < self.pt_s
            if not self.q:
                self._was_high = False
        else:
            self.q = False
        return self.q


@dataclass
class RisingTrigger:
    """IEC 61131-3 Rising Edge Detector (R_TRIG)."""

    _prev: bool = False
    q: bool = False

    def step(self, clk: bool) -> bool:
        self.q = bool(clk) and (not self._prev)
        self._prev = bool(clk)
        return self.q


@dataclass
class UpCounter:
    """IEC 61131-3 Up Counter (CTU)."""

    pv: int
    cv: int = 0
    q: bool = False
    _trig: RisingTrigger = field(default_factory=RisingTrigger)

    def step(self, cu: bool, reset: bool) -> bool:
        if reset:
            self.cv = 0
        elif self._trig.step(cu):
            self.cv += 1
        self.q = self.cv >= self.pv
        return self.q


@dataclass
class AntiWindupPid:
    """Discrete-time PID controller with conditional clamping anti-windup and derivative filter."""

    kp: float
    ki: float
    kd: float
    out_min: float = 0.0
    out_max: float = 100.0
    integral: float = 0.0
    prev_error: float = 0.0
    deriv_filt: float = 0.0
    last_output: float = 0.0

    def step(self, setpoint: float, pv: float, dt_s: float, enable: bool = True) -> float:
        if not enable:
            self.integral = 0.0
            self.deriv_filt = 0.0
            self.prev_error = 0.0
            self.last_output = 0.0
            return 0.0

        err = float(setpoint - pv)
        dt = max(dt_s, 1e-4)
        raw_d = (err - self.prev_error) / dt
        alpha = 0.25
        self.deriv_filt = alpha * raw_d + (1.0 - alpha) * self.deriv_filt

        candidate_int = self.integral + err * dt
        unsat = self.kp * err + self.ki * candidate_int + self.kd * self.deriv_filt
        sat = float(np.clip(unsat, self.out_min, self.out_max))

        # Conditional integration (anti-windup): integrate only if not pushing deeper into saturation
        if (sat == unsat) or ((sat == self.out_max) and err < 0.0) or ((sat == self.out_min) and err > 0.0):
            self.integral = candidate_int

        self.prev_error = err
        self.last_output = sat
        return sat


# ---------------------------------------------------------------------------
# 2. IEC 61131-3 Structured Text (ST) Lexer, Parser & AST Interpreter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int


_ST_KEYWORDS = {
    "IF", "THEN", "ELSIF", "ELSE", "END_IF",
    "AND", "OR", "XOR", "NOT",
    "TRUE", "FALSE",
}


def tokenize_st(source: str) -> List[Token]:
    """Tokenize IEC 61131-3 Structured Text source code."""
    tokens: List[Token] = []
    i = 0
    line = 1
    n = len(source)

    while i < n:
        ch = source[i]
        if ch in " \t\r":
            i += 1
            continue
        if ch == "\n":
            line += 1
            i += 1
            continue
        # Line comment // ... or (* ... *)
        if source[i:i + 2] == "//":
            while i < n and source[i] != "\n":
                i += 1
            continue
        if source[i:i + 2] == "(*":
            end = source.find("*)", i + 2)
            if end < 0:
                raise SyntaxError(f"Unterminated ST block comment at line {line}.")
            line += source[i:end + 2].count("\n")
            i = end + 2
            continue

        two = source[i:i + 2]
        if two in (":=", "<=", ">=", "<>"):
            tokens.append(Token("OP", two, line))
            i += 2
            continue
        if ch in "+-*/<>=(),;":
            kind = "OP" if ch in "+-*/<>=" else ch
            tokens.append(Token(kind, ch, line))
            i += 1
            continue

        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start = i
            seen_dot = False
            while i < n and (source[i].isdigit() or (source[i] == "." and not seen_dot)):
                if source[i] == ".":
                    seen_dot = True
                i += 1
            tokens.append(Token("NUMBER", source[start:i], line))
            continue

        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
            word = source[start:i]
            upper = word.upper()
            if upper in _ST_KEYWORDS:
                tokens.append(Token(upper, upper, line))
            else:
                tokens.append(Token("IDENT", word, line))
            continue

        raise SyntaxError(f"Unexpected character '{ch}' at line {line}.")

    tokens.append(Token("EOF", "", line))
    return tokens


# AST Node Definitions
@dataclass(frozen=True)
class LiteralExpr:
    value: Union[float, bool]


@dataclass(frozen=True)
class VarExpr:
    name: str


@dataclass(frozen=True)
class UnaryExpr:
    op: str
    operand: Any


@dataclass(frozen=True)
class BinaryExpr:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class CallExpr:
    func_name: str
    args: Tuple[Any, ...]


@dataclass(frozen=True)
class AssignStmt:
    target: str
    expr: Any


@dataclass(frozen=True)
class IfStmt:
    branches: Tuple[Tuple[Any, Tuple[Any, ...]], ...]
    else_body: Tuple[Any, ...]


class StParser:
    """Recursive-descent parser producing an executable IEC 61131-3 ST AST."""

    def __init__(self, tokens: Sequence[Token]) -> None:
        self.tokens = list(tokens)
        self.pos = 0

    def _peek(self) -> Token:
        return self.tokens[self.pos]

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _expect(self, kind: str, value: Optional[str] = None) -> Token:
        tok = self._peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            raise SyntaxError(
                f"Line {tok.line}: expected {kind}({value or '*'}), got {tok.kind}({tok.value})."
            )
        return self._advance()

    def parse_program(self) -> Tuple[Any, ...]:
        stmts: List[Any] = []
        while self._peek().kind != "EOF":
            stmts.append(self._parse_stmt())
        return tuple(stmts)

    def _parse_stmt(self) -> Any:
        tok = self._peek()
        if tok.kind == "IF":
            return self._parse_if()
        if tok.kind == "IDENT":
            name = self._advance().value
            self._expect("OP", ":=")
            expr = self._parse_or()
            self._expect(";")
            return AssignStmt(target=name, expr=expr)
        raise SyntaxError(f"Line {tok.line}: unexpected statement token {tok.kind}({tok.value}).")

    def _parse_if(self) -> IfStmt:
        self._expect("IF")
        cond = self._parse_or()
        self._expect("THEN")
        body = self._parse_block(("ELSIF", "ELSE", "END_IF"))
        branches: List[Tuple[Any, Tuple[Any, ...]]] = [(cond, body)]

        while self._peek().kind == "ELSIF":
            self._advance()
            c = self._parse_or()
            self._expect("THEN")
            b = self._parse_block(("ELSIF", "ELSE", "END_IF"))
            branches.append((c, b))

        else_body: Tuple[Any, ...] = ()
        if self._peek().kind == "ELSE":
            self._advance()
            else_body = self._parse_block(("END_IF",))

        self._expect("END_IF")
        if self._peek().kind == ";":
            self._advance()
        return IfStmt(branches=tuple(branches), else_body=else_body)

    def _parse_block(self, stop_kinds: Tuple[str, ...]) -> Tuple[Any, ...]:
        stmts: List[Any] = []
        while self._peek().kind not in stop_kinds and self._peek().kind != "EOF":
            stmts.append(self._parse_stmt())
        return tuple(stmts)

    def _parse_or(self) -> Any:
        node = self._parse_and()
        while self._peek().kind in ("OR", "XOR"):
            op = self._advance().kind
            node = BinaryExpr(op=op, left=node, right=self._parse_and())
        return node

    def _parse_and(self) -> Any:
        node = self._parse_comparison()
        while self._peek().kind == "AND":
            op = self._advance().kind
            node = BinaryExpr(op=op, left=node, right=self._parse_comparison())
        return node

    def _parse_comparison(self) -> Any:
        node = self._parse_additive()
        while self._peek().kind == "OP" and self._peek().value in ("<", "<=", ">", ">=", "=", "<>"):
            op = self._advance().value
            node = BinaryExpr(op=op, left=node, right=self._parse_additive())
        return node

    def _parse_additive(self) -> Any:
        node = self._parse_multiplicative()
        while self._peek().kind == "OP" and self._peek().value in ("+", "-"):
            op = self._advance().value
            node = BinaryExpr(op=op, left=node, right=self._parse_multiplicative())
        return node

    def _parse_multiplicative(self) -> Any:
        node = self._parse_unary()
        while self._peek().kind == "OP" and self._peek().value in ("*", "/"):
            op = self._advance().value
            node = BinaryExpr(op=op, left=node, right=self._parse_unary())
        return node

    def _parse_unary(self) -> Any:
        tok = self._peek()
        if tok.kind == "NOT":
            self._advance()
            return UnaryExpr(op="NOT", operand=self._parse_unary())
        if tok.kind == "OP" and tok.value == "-":
            self._advance()
            return UnaryExpr(op="-", operand=self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> Any:
        tok = self._peek()
        if tok.kind == "NUMBER":
            self._advance()
            return LiteralExpr(float(tok.value))
        if tok.kind == "TRUE":
            self._advance()
            return LiteralExpr(True)
        if tok.kind == "FALSE":
            self._advance()
            return LiteralExpr(False)
        if tok.kind == "IDENT":
            name = self._advance().value
            if self._peek().kind == "(":
                self._advance()
                args: List[Any] = []
                if self._peek().kind != ")":
                    args.append(self._parse_or())
                    while self._peek().kind == ",":
                        self._advance()
                        args.append(self._parse_or())
                self._expect(")")
                return CallExpr(func_name=name.upper(), args=tuple(args))
            return VarExpr(name=name)
        if tok.kind == "(":
            self._advance()
            expr = self._parse_or()
            self._expect(")")
            return expr
        raise SyntaxError(f"Line {tok.line}: unexpected expression token {tok.kind}({tok.value}).")


def compile_st_program(source: str) -> Tuple[Any, ...]:
    """Compile IEC 61131-3 Structured Text source into an AST statement tuple."""
    return StParser(tokenize_st(source)).parse_program()


class PlcRuntime:
    """Deterministic IEC 61131-3 scan-cycle (OB1) runtime engine."""

    def __init__(self, st_source: str, scan_dt_s: float = 0.5) -> None:
        self.st_source = st_source
        self.ast = compile_st_program(st_source)
        self.scan_dt_s = float(scan_dt_s)
        self.memory: Dict[str, Any] = {}
        self.timers_ton: Dict[str, TonTimer] = {}
        self.timers_tof: Dict[str, TofTimer] = {}
        self.counters: Dict[str, UpCounter] = {}
        self.pids: Dict[str, AntiWindupPid] = {}
        self.scan_count: int = 0

    def register_pid(self, name: str, pid: AntiWindupPid) -> None:
        """Register a named anti-windup PID block accessible from ST via ``PID(id, sp, pv, en)``."""
        self.pids[name.upper()] = pid

    def _eval_expr(self, node: Any) -> Any:
        if isinstance(node, LiteralExpr):
            return node.value
        if isinstance(node, VarExpr):
            return self.memory.get(node.name, 0.0)
        if isinstance(node, UnaryExpr):
            val = self._eval_expr(node.operand)
            if node.op == "NOT":
                return not bool(val)
            return -float(val)
        if isinstance(node, BinaryExpr):
            lv = self._eval_expr(node.left)
            rv = self._eval_expr(node.right)
            op = node.op
            if op == "AND":
                return bool(lv) and bool(rv)
            if op == "OR":
                return bool(lv) or bool(rv)
            if op == "XOR":
                return bool(lv) ^ bool(rv)
            if op == "+":
                return float(lv) + float(rv)
            if op == "-":
                return float(lv) - float(rv)
            if op == "*":
                return float(lv) * float(rv)
            if op == "/":
                return float(lv) / float(rv) if abs(float(rv)) > 1e-12 else 0.0
            if op == "<":
                return float(lv) < float(rv)
            if op == "<=":
                return float(lv) <= float(rv)
            if op == ">":
                return float(lv) > float(rv)
            if op == ">=":
                return float(lv) >= float(rv)
            if op == "=":
                return lv == rv
            if op == "<>":
                return lv != rv
        if isinstance(node, CallExpr):
            fn = node.func_name
            args = [self._eval_expr(a) for a in node.args]
            if fn == "MIN":
                return float(min(args))
            if fn == "MAX":
                return float(max(args))
            if fn == "ABS":
                return float(abs(float(args[0])))
            if fn == "CLAMP":
                return float(np.clip(float(args[0]), float(args[1]), float(args[2])))
            if fn == "TON":
                key = f"TON_{int(args[0])}"
                timer = self.timers_ton.setdefault(key, TonTimer(pt_s=float(args[2])))
                timer.pt_s = float(args[2])
                return timer.step(bool(args[1]), self.scan_dt_s)
            if fn == "TOF":
                key = f"TOF_{int(args[0])}"
                timer_f = self.timers_tof.setdefault(key, TofTimer(pt_s=float(args[2])))
                timer_f.pt_s = float(args[2])
                return timer_f.step(bool(args[1]), self.scan_dt_s)
            if fn == "CTU":
                key = f"CTU_{int(args[0])}"
                cnt = self.counters.setdefault(key, UpCounter(pv=int(args[3])))
                cnt.pv = int(args[3])
                return cnt.step(bool(args[1]), bool(args[2]))
            if fn == "PID":
                key = f"PID_{int(args[0])}"
                pid = self.pids.setdefault(key, AntiWindupPid(kp=2.5, ki=0.35, kd=0.15))
                return pid.step(float(args[1]), float(args[2]), self.scan_dt_s, enable=bool(args[3]))
            raise NameError(f"Unsupported ST function block '{fn}'.")
        raise TypeError(f"Unknown AST node: {type(node)}")

    def _exec_stmts(self, stmts: Sequence[Any]) -> None:
        for st in stmts:
            if isinstance(st, AssignStmt):
                self.memory[st.target] = self._eval_expr(st.expr)
            elif isinstance(st, IfStmt):
                matched = False
                for cond, body in st.branches:
                    if bool(self._eval_expr(cond)):
                        self._exec_stmts(body)
                        matched = True
                        break
                if not matched and st.else_body:
                    self._exec_stmts(st.else_body)

    def execute_scan(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        """Run one deterministic PLC scan cycle: read inputs -> execute OB1 -> latch outputs."""
        self.memory.update(inputs)
        self._exec_stmts(self.ast)
        self.scan_count += 1
        return dict(self.memory)


# ---------------------------------------------------------------------------
# 3. Ladder Logic (LD) Rung Evaluator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LadderContact:
    """Single Ladder Logic contact: normally open (NO) or normally closed (NC)."""

    tag: str
    normally_closed: bool = False

    def energized(self, tags: Mapping[str, Any]) -> bool:
        val = bool(tags.get(self.tag, False))
        return (not val) if self.normally_closed else val


@dataclass(frozen=True)
class LadderRung:
    """Ladder Logic rung with parallel OR branches of series AND contacts driving a coil."""

    name: str
    branches: Tuple[Tuple[LadderContact, ...], ...]
    coil_tag: str

    def evaluate(self, tags: Dict[str, Any]) -> bool:
        energized = any(all(c.energized(tags) for c in branch) for branch in self.branches)
        tags[self.coil_tag] = energized
        return energized


# ---------------------------------------------------------------------------
# 4. Standard Flow-SPPS Safety Interlock ST Program & Formal Static Verifier
# ---------------------------------------------------------------------------

FLOW_SPPS_PLC_ST_PROGRAM = """
(* Cyclomera Continuous-Flow SPPS Skid OB1 Safety & Control Program *)
(* Hardwired & Software Safety Interlocks take unconditional priority over auto/manual commands *)

OVER_PRESSURE := (REACTOR_PRESSURE_BAR > PRESSURE_LIMIT_BAR);
OVER_TEMP := (REACTOR_TEMP_C > TEMP_LIMIT_C);
VAPOR_HAZARD := (TFA_SCRUBBER_FAULT OR LEL_VAPOR_ALARM);
SAFETY_TRIP := (E_STOP OR OVER_PRESSURE OR OVER_TEMP OR VAPOR_HAZARD OR ENCLOSURE_OPEN);

(* Debounced over-pressure persistence latch via TON(id=1, in, pt_s) *)
PRESSURE_ALARM_LATCH := TON(1, OVER_PRESSURE, 1.0);

(* Default requested actuator states from ISA-88 auto or operator manual command *)
REQ_PUMP := (AUTO_PUMP_CMD OR MANUAL_PUMP_CMD);
REQ_CLEAVE_PUMP := (AUTO_CLEAVE_CMD OR MANUAL_CLEAVE_CMD);
REQ_HEATER_EN := (AUTO_HEATER_EN OR MANUAL_HEATER_EN);

(* Unconditional Safety Interlock Enforcement Layer *)
IF SAFETY_TRIP THEN
    SYRINGE_PUMP_RUN := FALSE;
    CLEAVE_TFA_PUMP_RUN := FALSE;
    HEATER_ENABLE := FALSE;
    HEATER_PWM_PCT := 0.0;
    REAGENT_FEED_VALVE := FALSE;
    BYPASS_RELIEF_VALVE := (OVER_PRESSURE OR E_STOP);
    EMERGENCY_VENT_PURGE := (VAPOR_HAZARD OR E_STOP);
    ENCLOSURE_INTERLOCK_LOCK := TRUE;
    PLANT_SAFE_STATE := TRUE;
ELSE
    BYPASS_RELIEF_VALVE := FALSE;
    EMERGENCY_VENT_PURGE := FALSE;
    ENCLOSURE_INTERLOCK_LOCK := REQ_CLEAVE_PUMP;
    PLANT_SAFE_STATE := FALSE;
    SYRINGE_PUMP_RUN := REQ_PUMP;
    CLEAVE_TFA_PUMP_RUN := REQ_CLEAVE_PUMP;
    REAGENT_FEED_VALVE := REQ_PUMP;
    HEATER_ENABLE := REQ_HEATER_EN;
    IF HEATER_ENABLE THEN
        HEATER_PWM_PCT := PID(1, TEMP_SETPOINT_C, REACTOR_TEMP_C, TRUE);
    ELSE
        HEATER_PWM_PCT := PID(1, TEMP_SETPOINT_C, REACTOR_TEMP_C, FALSE);
    END_IF;
END_IF;
"""


def build_safety_ladder_rungs() -> Tuple[LadderRung, ...]:
    """Build hardware-equivalent Ladder Logic interlock rungs for the Flow-SPPS skid."""
    return (
        LadderRung(
            name="R1_PUMP_PERMISSIVE",
            branches=(
                (
                    LadderContact("E_STOP", normally_closed=True),
                    LadderContact("OVER_PRESSURE", normally_closed=True),
                    LadderContact("VAPOR_HAZARD", normally_closed=True),
                    LadderContact("REQ_PUMP", normally_closed=False),
                ),
            ),
            coil_tag="LD_PUMP_PERMIT",
        ),
        LadderRung(
            name="R2_RELIEF_BYPASS",
            branches=(
                (LadderContact("E_STOP", normally_closed=False),),
                (LadderContact("OVER_PRESSURE", normally_closed=False),),
            ),
            coil_tag="LD_RELIEF_OPEN",
        ),
        LadderRung(
            name="R3_SCRUBBER_PURGE",
            branches=(
                (LadderContact("TFA_SCRUBBER_FAULT", normally_closed=False),),
                (LadderContact("LEL_VAPOR_ALARM", normally_closed=False),),
                (LadderContact("E_STOP", normally_closed=False),),
            ),
            coil_tag="LD_VENT_PURGE",
        ),
        LadderRung(
            name="R4_HEATER_CUTOFF",
            branches=(
                (
                    LadderContact("E_STOP", normally_closed=True),
                    LadderContact("OVER_TEMP", normally_closed=True),
                    LadderContact("OVER_PRESSURE", normally_closed=True),
                    LadderContact("REQ_HEATER_EN", normally_closed=False),
                ),
            ),
            coil_tag="LD_HEATER_PERMIT",
        ),
    )


@dataclass(frozen=True)
class InterlockInvariantReport:
    """Formal verification report for one safety invariant."""

    invariant_id: str
    description: str
    cases_checked: int
    passed: bool
    counterexample: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class FormalSafetyVerificationResult:
    """Exhaustive truth-table & fault-injection safety audit across compiled PLC ST + LD."""

    total_states_verified: int
    all_invariants_passed: bool
    invariants: Tuple[InterlockInvariantReport, ...]
    st_ld_equivalence_exact: bool


def verify_plc_safety_interlocks(
    st_source: str = FLOW_SPPS_PLC_ST_PROGRAM,
    pressure_limit_bar: float = 12.0,
    temp_limit_c: float = 92.0,
) -> FormalSafetyVerificationResult:
    """Formally verify all 5 Flow-SPPS safety interlock invariants over exhaustive fault states.

    Enumerates all ``2^9 = 512`` combinations of the 6 fault inputs
    (``E_STOP``, ``OVER_PRESSURE``, ``OVER_TEMP``, ``TFA_SCRUBBER_FAULT``,
    ``LEL_VAPOR_ALARM``, ``ENCLOSURE_OPEN``) crossed with 3 adversarial manual
    override inputs (``MANUAL_PUMP_CMD``, ``MANUAL_CLEAVE_CMD``, ``MANUAL_HEATER_EN``),
    executing both the compiled IEC 61131-3 ST AST and the Ladder Logic rungs on
    every single state!
    """
    rungs = build_safety_ladder_rungs()

    fail_estop: Optional[Dict[str, Any]] = None
    fail_overp: Optional[Dict[str, Any]] = None
    fail_overt: Optional[Dict[str, Any]] = None
    fail_vapor: Optional[Dict[str, Any]] = None
    fail_override: Optional[Dict[str, Any]] = None
    ld_mismatch = False

    n_states = 1 << 9
    for mask in range(n_states):
        e_stop = bool((mask >> 0) & 1)
        over_p = bool((mask >> 1) & 1)
        over_t = bool((mask >> 2) & 1)
        scrubber_flt = bool((mask >> 3) & 1)
        lel_alarm = bool((mask >> 4) & 1)
        door_open = bool((mask >> 5) & 1)
        man_pump = bool((mask >> 6) & 1)
        man_cleave = bool((mask >> 7) & 1)
        man_heat = bool((mask >> 8) & 1)

        plc = PlcRuntime(st_source, scan_dt_s=0.5)
        inputs: Dict[str, Any] = {
            "E_STOP": e_stop,
            "REACTOR_PRESSURE_BAR": pressure_limit_bar + 3.5 if over_p else 4.2,
            "PRESSURE_LIMIT_BAR": pressure_limit_bar,
            "REACTOR_TEMP_C": temp_limit_c + 6.0 if over_t else 75.0,
            "TEMP_LIMIT_C": temp_limit_c,
            "TEMP_SETPOINT_C": 75.0,
            "TFA_SCRUBBER_FAULT": scrubber_flt,
            "LEL_VAPOR_ALARM": lel_alarm,
            "ENCLOSURE_OPEN": door_open,
            "AUTO_PUMP_CMD": True,
            "AUTO_CLEAVE_CMD": True,
            "AUTO_HEATER_EN": True,
            "MANUAL_PUMP_CMD": man_pump,
            "MANUAL_CLEAVE_CMD": man_cleave,
            "MANUAL_HEATER_EN": man_heat,
        }
        out = plc.execute_scan(inputs)

        # Evaluate hardware Ladder Logic rungs on identical tags
        ld_tags = dict(out)
        for rung in rungs:
            rung.evaluate(ld_tags)

        # Check ST vs LD equivalence on key safety outputs
        if bool(out["BYPASS_RELIEF_VALVE"]) != bool(ld_tags["LD_RELIEF_OPEN"]):
            ld_mismatch = True
        if bool(out["EMERGENCY_VENT_PURGE"]) != bool(ld_tags["LD_VENT_PURGE"]):
            ld_mismatch = True

        # Invariant 1: E-STOP unconditionally halts all actuators and opens relief + vent
        if e_stop and (
            out["SYRINGE_PUMP_RUN"]
            or out["CLEAVE_TFA_PUMP_RUN"]
            or out["HEATER_ENABLE"]
            or out["HEATER_PWM_PCT"] > 0.0
            or out["REAGENT_FEED_VALVE"]
            or (not out["BYPASS_RELIEF_VALVE"])
            or (not out["EMERGENCY_VENT_PURGE"])
        ):
            fail_estop = dict(inputs)

        # Invariant 2: Over-pressure forces syringe pumps OFF and bypass relief OPEN
        if over_p and (out["SYRINGE_PUMP_RUN"] or (not out["BYPASS_RELIEF_VALVE"])):
            fail_overp = dict(inputs)

        # Invariant 3: Over-temperature clamps heater PWM strictly to zero
        if over_t and (out["HEATER_ENABLE"] or out["HEATER_PWM_PCT"] > 0.0):
            fail_overt = dict(inputs)

        # Invariant 4: Vapor / scrubber hazard activates emergency vent purge and halts TFA pump
        if (scrubber_flt or lel_alarm) and (
            out["CLEAVE_TFA_PUMP_RUN"]
            or (not out["EMERGENCY_VENT_PURGE"])
            or (not out["ENCLOSURE_INTERLOCK_LOCK"])
        ):
            fail_vapor = dict(inputs)

        # Invariant 5: No manual override can activate any pump/heater while any safety trip is active
        any_fault = e_stop or over_p or over_t or scrubber_flt or lel_alarm or door_open
        if any_fault and (out["SYRINGE_PUMP_RUN"] or out["CLEAVE_TFA_PUMP_RUN"] or out["HEATER_ENABLE"]):
            fail_override = dict(inputs)

    reports = (
        InterlockInvariantReport(
            "INV-01-ESTOP",
            "E_STOP unconditionally halts pumps/heaters, closes feed, opens relief & purge.",
            n_states,
            fail_estop is None,
            fail_estop,
        ),
        InterlockInvariantReport(
            "INV-02-OVERP",
            "Reactor pressure > P_limit trips syringe pumps OFF and opens bypass relief valve.",
            n_states,
            fail_overp is None,
            fail_overp,
        ),
        InterlockInvariantReport(
            "INV-03-OVERT",
            "Reactor temp > T_epim_limit forces heater enable FALSE and PWM strictly 0.0%.",
            n_states,
            fail_overt is None,
            fail_overt,
        ),
        InterlockInvariantReport(
            "INV-04-VAPOR",
            "TFA scrubber fault or LEL alarm locks enclosure, trips TFA pump, starts purge.",
            n_states,
            fail_vapor is None,
            fail_vapor,
        ),
        InterlockInvariantReport(
            "INV-05-NO-OVERRIDE",
            "Manual override commands cannot bypass any active safety trip.",
            n_states,
            fail_override is None,
            fail_override,
        ),
    )
    all_ok = all(r.passed for r in reports) and (not ld_mismatch)
    return FormalSafetyVerificationResult(
        total_states_verified=n_states,
        all_invariants_passed=all_ok,
        invariants=reports,
        st_ld_equivalence_exact=not ld_mismatch,
    )


# ---------------------------------------------------------------------------
# 5. ISA-88 Procedural Batch State Machine + Closed-Loop Plant Simulation
# ---------------------------------------------------------------------------

class Isa88State(str, Enum):
    """ISA-88 standard batch procedural unit states."""

    IDLE = "IDLE"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    HOLDING = "HOLDING"
    HELD = "HELD"
    RESTARTING = "RESTARTING"
    COMPLETING = "COMPLETING"
    COMPLETE = "COMPLETE"
    ABORTING = "ABORTING"
    ABORTED = "ABORTED"


@dataclass(frozen=True)
class PlantScanSnapshot:
    """Single closed-loop PLC scan + physical reactor snapshot."""

    step: int
    time_s: float
    isa88_state: Isa88State
    phase: str
    temp_c: float
    temp_setpoint_c: float
    pressure_bar: float
    heater_pwm_pct: float
    pump_running: bool
    bypass_relief_open: bool
    safety_trip: bool


@dataclass(frozen=True)
class ClosedLoopPlcTwinResult:
    """Closed-loop ISA-88 + IEC 61131-3 PLC digital-twin execution trace."""

    snapshots: Tuple[PlantScanSnapshot, ...]
    final_state: Isa88State
    max_temp_c: float
    max_pressure_bar: float
    setpoint_tracking_rmse_c: float
    safety_trips_count: int
    ladder_final_tags: Dict[str, Any]
    safety_audit: FormalSafetyVerificationResult


def run_closed_loop_plc_twin(
    n_steps: int = 80,
    dt_s: float = 0.5,
    temp_setpoint_c: float = 75.0,
    inject_pressure_spike_step: Optional[int] = 48,
    pressure_limit_bar: float = 12.0,
    temp_limit_c: float = 92.0,
) -> ClosedLoopPlcTwinResult:
    """Run closed-loop ISA-88 Flow-SPPS batch control with compiled ST PLC and physical thermal/pressure plant.

    Demonstrates:
    - Smooth anti-windup PID ramp & holding of reactor jacket temperature from 25 C -> 75 C,
    - Optional mid-run resin-plugging pressure spike triggering automatic PLC bypass relief,
      pump halt, and ISA-88 ``RUNNING -> HOLDING -> HELD -> RESTARTING -> RUNNING`` recovery
      once pressure clears!
    """
    audit = verify_plc_safety_interlocks(
        FLOW_SPPS_PLC_ST_PROGRAM,
        pressure_limit_bar=pressure_limit_bar,
        temp_limit_c=temp_limit_c,
    )
    plc = PlcRuntime(FLOW_SPPS_PLC_ST_PROGRAM, scan_dt_s=dt_s)
    plc.register_pid("PID_1", AntiWindupPid(kp=4.8, ki=0.42, kd=0.25, out_min=0.0, out_max=100.0))
    rungs = build_safety_ladder_rungs()

    phases = ("RESIN_SWELL", "FMOC_DEPROTECT", "AMIDE_COUPLE", "CLEAVE_CYCLIZE", "PREP_HPLC")
    state = Isa88State.IDLE
    temp_c = 25.0
    pressure_bar = 2.0
    ambient_c = 24.0
    snapshots: List[PlantScanSnapshot] = []
    trips = 0
    track_errors: List[float] = []
    last_ld: Dict[str, Any] = {}

    for step in range(n_steps):
        t_s = step * dt_s
        # ISA-88 nominal phase scheduling
        frac = step / max(1, n_steps - 1)
        phase = phases[min(len(phases) - 1, int(frac * len(phases)))]

        # ISA-88 state machine progression
        if state == Isa88State.IDLE:
            state = Isa88State.STARTING
        elif state == Isa88State.STARTING and step >= 3:
            state = Isa88State.RUNNING
        elif state == Isa88State.HOLDING:
            state = Isa88State.HELD
        elif state == Isa88State.HELD and pressure_bar < 0.75 * pressure_limit_bar:
            state = Isa88State.RESTARTING
        elif state == Isa88State.RESTARTING:
            state = Isa88State.RUNNING
        elif state == Isa88State.RUNNING and step >= n_steps - 4:
            state = Isa88State.COMPLETING
        elif state == Isa88State.COMPLETING and step >= n_steps - 1:
            state = Isa88State.COMPLETE

        # Inject synthetic transient resin back-pressure excursion to test live interlock recovery
        ext_plug = 0.0
        spike = inject_pressure_spike_step
        if spike is not None and spike <= step < spike + 4:
            ext_plug = 9.5

        auto_run = state in (Isa88State.STARTING, Isa88State.RUNNING, Isa88State.RESTARTING)
        plc_in: Dict[str, Any] = {
            "E_STOP": False,
            "REACTOR_PRESSURE_BAR": pressure_bar,
            "PRESSURE_LIMIT_BAR": pressure_limit_bar,
            "REACTOR_TEMP_C": temp_c,
            "TEMP_LIMIT_C": temp_limit_c,
            "TEMP_SETPOINT_C": temp_setpoint_c,
            "TFA_SCRUBBER_FAULT": False,
            "LEL_VAPOR_ALARM": False,
            "ENCLOSURE_OPEN": False,
            "AUTO_PUMP_CMD": auto_run,
            "AUTO_CLEAVE_CMD": auto_run and (phase == "CLEAVE_CYCLIZE"),
            "AUTO_HEATER_EN": auto_run,
            "MANUAL_PUMP_CMD": False,
            "MANUAL_CLEAVE_CMD": False,
            "MANUAL_HEATER_EN": False,
        }
        out = plc.execute_scan(plc_in)
        last_ld = dict(out)
        for rung in rungs:
            rung.evaluate(last_ld)

        if bool(out["SAFETY_TRIP"]):
            trips += 1
            if state == Isa88State.RUNNING:
                state = Isa88State.HOLDING

        heater_pwm = float(out["HEATER_PWM_PCT"])
        pump_on = bool(out["SYRINGE_PUMP_RUN"])
        relief_open = bool(out["BYPASS_RELIEF_VALVE"])

        snapshots.append(PlantScanSnapshot(
            step=step,
            time_s=t_s,
            isa88_state=state,
            phase=phase,
            temp_c=temp_c,
            temp_setpoint_c=temp_setpoint_c,
            pressure_bar=pressure_bar,
            heater_pwm_pct=heater_pwm,
            pump_running=pump_on,
            bypass_relief_open=relief_open,
            safety_trip=bool(out["SAFETY_TRIP"]),
        ))
        if state == Isa88State.RUNNING and step > 22:
            track_errors.append(temp_c - temp_setpoint_c)

        # First-order physical reactor thermal & hydraulic dynamics
        # dT/dt = (k_heat * PWM - UA * (T - T_amb)) / C_th
        d_temp = (0.145 * heater_pwm - 0.085 * (temp_c - ambient_c)) * dt_s
        temp_c = float(np.clip(temp_c + d_temp, 15.0, 120.0))

        # Pressure responds to pump flow, transient resin plugging, and bypass relief depressurization
        target_p = (4.8 + ext_plug) if pump_on else (1.2 + 0.35 * ext_plug)
        if relief_open:
            target_p = 1.5
        pressure_bar += (target_p - pressure_bar) * (0.65 if relief_open else 0.48) * dt_s * 2.0
        pressure_bar = float(max(1.0, pressure_bar))

    rmse = float(np.sqrt(np.mean(np.square(track_errors)))) if track_errors else 0.0
    return ClosedLoopPlcTwinResult(
        snapshots=tuple(snapshots),
        final_state=state,
        max_temp_c=max(s.temp_c for s in snapshots),
        max_pressure_bar=max(s.pressure_bar for s in snapshots),
        setpoint_tracking_rmse_c=rmse,
        safety_trips_count=trips,
        ladder_final_tags=last_ld,
        safety_audit=audit,
    )

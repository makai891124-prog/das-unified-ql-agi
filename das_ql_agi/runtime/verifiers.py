"""Immutable External Verifiers Across All 5 Verifiable Domains.

Enforces `EvolutionGovernanceNoGo.lean`:
- Every proposal (`L0`) is graded by an independent, deterministic external oracle;
- Hidden test charts are isolated from the proposer;
- AST security firewall blocks forbidden imports/syscalls (`os`, `subprocess`, `socket`, `eval`, etc.);
- Lean 4 verifier strictly forbids `sorry`, `admit`, `axiom`, `native_decide`, `unsafe` and invokes
  the real local Lean 4.36.0 compiler;
- Artifact/claim verifier reconciles claimed vs recomputed charts via TCOP Čech obstructions;
- Dynamic constraint planner independently enumerates all feasible plans and verifies optimality
  or honest infeasibility.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..quantum_core.quantum_compute import GateOp, cross_verify_circuit
from ..quantum_core.sheaf_obstruction import EvidenceChart, compute_cech_obstructions

FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "requests",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "builtins",
        "multiprocessing",
        "threading",
        "signal",
    }
)
FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "open", "__import__", "input"})


@dataclass
class VerificationReceipt:
    domain: str
    passed: bool
    sheaf_verdict: str
    obstructions: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Domain 1: Sandboxed Python Code + Obstruction-Driven Edge-Case Probing
# ---------------------------------------------------------------------------

def static_ast_safety_check(code: str) -> Tuple[bool, Optional[str]]:
    """Reject syntax errors, forbidden imports, and dangerous builtin calls before subprocess execution."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                return False, f"Forbidden from-import: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Forbidden call: {node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen", "remove", "unlink"):
                return False, f"Forbidden attribute call: {node.func.attr}"
    return True, None


def _run_python_cases_sandbox(
    code: str,
    func_name: str,
    cases: Sequence[Dict[str, Any]],
    timeout_s: float = 2.5,
) -> Dict[str, Any]:
    """Execute `(args, expected)` or `(args, expect_raises)` test cases in an isolated Python subprocess."""
    ok_ast, err_ast = static_ast_safety_check(code)
    if not ok_ast:
        return {
            "all_passed": False,
            "passed_count": 0,
            "total_count": len(cases),
            "error": err_ast,
            "failures": [{"case_id": "ast_firewall", "reason": err_ast}],
        }

    harness = """
import json, math, sys

code = sys.stdin.read()
payload = json.loads(sys.argv[1])
func_name = payload["func_name"]
cases = payload["cases"]

ns = {}
try:
    exec(compile(code, "<candidate>", "exec"), ns)
except Exception as e:
    print(json.dumps({"all_passed": False, "passed_count": 0, "total_count": len(cases),
                      "error": f"LoadError: {type(e).__name__}: {e}", "failures": [{"case_id": "load", "reason": str(e)}]}))
    sys.exit(0)

if func_name not in ns or not callable(ns[func_name]):
    print(json.dumps({"all_passed": False, "passed_count": 0, "total_count": len(cases),
                      "error": f"Missing callable {func_name}", "failures": [{"case_id": "missing_fn", "reason": func_name}]}))
    sys.exit(0)

fn = ns[func_name]
passed = 0
failures = []

def approx_eq(a, b, tol=1e-6):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
            return False
        return abs(float(a) - float(b)) <= tol
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(approx_eq(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(approx_eq(a[k], b[k], tol) for k in a)
    return a == b

for idx, c in enumerate(cases):
    cid = c.get("id", f"case_{idx}")
    args = c.get("args", [])
    expect_exc = c.get("expect_raises")
    try:
        out = fn(*args)
        if expect_exc:
            failures.append({"case_id": cid, "args": args, "reason": f"Expected {expect_exc}, got {out!r}"})
        else:
            exp = c["expected"]
            if approx_eq(out, exp):
                passed += 1
            else:
                failures.append({"case_id": cid, "args": args, "expected": exp, "observed": out,
                                 "reason": f"Mismatch: got {out!r}, expected {exp!r}"})
    except Exception as e:
        if expect_exc and (expect_exc == "Exception" or type(e).__name__ == expect_exc):
            passed += 1
        else:
            failures.append({"case_id": cid, "args": args, "reason": f"Unexpected {type(e).__name__}: {e}"})

print(json.dumps({"all_passed": passed == len(cases), "passed_count": passed,
                  "total_count": len(cases), "error": None, "failures": failures}))
"""
    payload_str = json.dumps({"func_name": func_name, "cases": list(cases)})
    try:
        sub_env = dict(os.environ)
        sub_env["PYTHONUTF8"] = "1"
        sub_env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", harness, payload_str],
            input=code,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=sub_env,
            capture_output=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {
                "all_passed": False,
                "passed_count": 0,
                "total_count": len(cases),
                "error": proc.stderr.strip() or f"Sandbox exit code {proc.returncode}",
                "failures": [{"case_id": "sandbox_err", "reason": proc.stderr.strip()[:200]}],
            }
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {
            "all_passed": False,
            "passed_count": 0,
            "total_count": len(cases),
            "error": "TimeoutExpired",
            "failures": [{"case_id": "timeout", "reason": f"Exceeded {timeout_s}s"}],
        }


def verify_python_solution(
    code: str,
    func_name: str,
    public_cases: Sequence[Dict[str, Any]],
    edge_probe_cases: Sequence[Dict[str, Any]] = (),
    hidden_cases: Sequence[Dict[str, Any]] = (),
) -> VerificationReceipt:
    """Verify code across public, adversarial edge-probe, and sealed hidden charts, computing Čech obstructions."""
    pub = _run_python_cases_sandbox(code, func_name, public_cases)
    charts = [
        EvidenceChart(
            chart_id="public_tests",
            source_kind="code_public",
            observations={"solution_sound": pub["all_passed"]},
            authority_rank=1,
        )
    ]

    edge = None
    if edge_probe_cases:
        edge = _run_python_cases_sandbox(code, func_name, edge_probe_cases)
        charts.append(
            EvidenceChart(
                chart_id="edge_probes",
                source_kind="code_obstruction_probe",
                observations={"solution_sound": edge["all_passed"]},
                authority_rank=2,
            )
        )

    hid = None
    if hidden_cases:
        hid = _run_python_cases_sandbox(code, func_name, hidden_cases)
        charts.append(
            EvidenceChart(
                chart_id="sealed_hidden_tests",
                source_kind="code_sealed_verifier",
                observations={"solution_sound": hid["all_passed"]},
                authority_rank=3,
            )
        )

    sheaf = compute_cech_obstructions(charts)
    all_ok = pub["all_passed"] and (edge["all_passed"] if edge else True) and (hid["all_passed"] if hid else True)
    obs_list = [o.summary for o in sheaf.obstructions]
    if not all_ok and not obs_list:
        obs_list.append("All test charts agree solution is unsound (public tests failed)")

    return VerificationReceipt(
        domain="code_synthesis",
        passed=all_ok,
        sheaf_verdict=sheaf.verdict if all_ok else "OBSTRUCTION_DETECTED",
        obstructions=obs_list,
        metrics={
            "public_passed": pub["passed_count"],
            "public_total": pub["total_count"],
            "edge_passed": edge["passed_count"] if edge else 0,
            "edge_total": edge["total_count"] if edge else 0,
            "hidden_passed": hid["passed_count"] if hid else 0,
            "hidden_total": hid["total_count"] if hid else 0,
            "public_vs_hidden_obstruction": bool(pub["all_passed"] and hid and not hid["all_passed"]),
        },
        details={"public": pub, "edge": edge, "hidden": hid},
    )


# ---------------------------------------------------------------------------
# Domain 2: Quantum-Inspired Cross-Backend Verification
# ---------------------------------------------------------------------------

def verify_quantum_circuit(
    n_qubits: int,
    gates: Sequence[GateOp],
    target_qubit: int = 0,
    max_terms: int = 8192,
    tol: float = 1e-10,
    min_abs_coeff: float = 1e-12,
) -> VerificationReceipt:
    res = cross_verify_circuit(n_qubits, gates, target_qubit=target_qubit, max_terms=max_terms,
                               tol=tol, min_abs_coeff=min_abs_coeff)
    obs: List[str] = []
    if not res.pauli_telemetry["reference_available"]:
        obs.append("No independent statevector reference above 14 qubits")
    if not res.pauli_telemetry["within_tolerance"]:
        obs.append(f"Observable error budget {res.pauli_telemetry['expectation_error_bound']!r} exceeds {tol!r}")
    if res.abs_diff is not None and not res.pauli_telemetry["reference_agrees"]:
        obs.append(f"Backend mismatch: |exact - pauli| = {res.abs_diff:.3e} > tol={tol}")
    return VerificationReceipt(
        domain="quantum_compute",
        passed=res.passed,
        sheaf_verdict=res.sheaf_verdict,
        obstructions=obs,
        metrics={
            "n_qubits": n_qubits,
            "exact_expectation": res.exact_expectation,
            "pauli_expectation": res.pauli_expectation,
            "abs_diff": res.abs_diff,
            **res.pauli_telemetry,
        },
        details=res.pauli_telemetry,
    )


# ---------------------------------------------------------------------------
# Domain 3: Live Zero-Import Lean 4.36.0 Kernel Verifier
# ---------------------------------------------------------------------------

FORBIDDEN_LEAN_TOKENS = (
    re.compile(r"\bsorry\b"),
    re.compile(r"\badmit\b"),
    re.compile(r"\baxiom\b"),
    re.compile(r"\bnative_decide\b"),
    re.compile(r"\bunsafe\b"),
    re.compile(r"implemented_by"),
    re.compile(r"\bimport\b"),
)


def verify_lean4_theorem(lean_source: str, required_theorem_name: Optional[str] = None, timeout_s: float = 20.0) -> VerificationReceipt:
    """Compile a zero-import Lean 4 theorem with the real local Lean 4.36.0 kernel."""
    for rx in FORBIDDEN_LEAN_TOKENS:
        if rx.search(lean_source):
            return VerificationReceipt(
                domain="lean4_formal",
                passed=False,
                sheaf_verdict="OBSTRUCTION_DETECTED",
                obstructions=[f"Forbidden Lean construct matched: {rx.pattern}"],
            )
    if required_theorem_name and required_theorem_name not in lean_source:
        return VerificationReceipt(
            domain="lean4_formal",
            passed=False,
            sheaf_verdict="OBSTRUCTION_DETECTED",
            obstructions=[f"Missing required theorem declaration: {required_theorem_name}"],
        )

    lean_bin = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.36.0" / "bin" / "lean.exe"
    exe = str(lean_bin) if lean_bin.exists() else "lean"

    with tempfile.TemporaryDirectory(prefix="das_lean_verify_") as tmp:
        fpath = Path(tmp) / "VerifyCandidate.lean"
        src = lean_source
        if required_theorem_name and f"#print axioms {required_theorem_name}" not in src:
            src = src.rstrip() + f"\n#print axioms {required_theorem_name}\n"
        fpath.write_text(src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [exe, str(fpath)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except Exception as exc:
            return VerificationReceipt(
                domain="lean4_formal",
                passed=False,
                sheaf_verdict="OBSTRUCTION_DETECTED",
                obstructions=[f"Lean invocation failed: {exc}"],
            )

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    has_bad_axiom = ("sorryAx" in combined) or ("Lean.ofReduceBool" in combined)
    ok = (proc.returncode == 0) and (not has_bad_axiom)
    return VerificationReceipt(
        domain="lean4_formal",
        passed=ok,
        sheaf_verdict="CERTIFIED_GLOBAL_DESCENT" if ok else "OBSTRUCTION_DETECTED",
        obstructions=[] if ok else [combined[:400]],
        metrics={"returncode": proc.returncode, "has_bad_axiom": has_bad_axiom},
        details={"output": combined[:1000]},
    )


# ---------------------------------------------------------------------------
# Domain 4: Cryptographic Artifact & Claim Reconciliation
# ---------------------------------------------------------------------------

def verify_artifact_claim(
    artifact_path: Path | str,
    claimed_metrics: Mapping[str, Any],
    recompute_fn,
    tol: float = 1e-6,
) -> VerificationReceipt:
    """Independently hash and recompute raw artifact bytes, checking TCOP gluing against claimed metrics."""
    p = Path(artifact_path)
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    recomputed = recompute_fn(raw)

    charts = [
        EvidenceChart("claimed_summary", "proposal", dict(claimed_metrics), authority_rank=0, tolerance=tol),
        EvidenceChart("recomputed_raw_bytes", "verifier", dict(recomputed), authority_rank=2, tolerance=tol),
    ]
    sheaf = compute_cech_obstructions(charts, default_tol=tol)
    return VerificationReceipt(
        domain="artifact_audit",
        passed=sheaf.coboundary_zero,
        sheaf_verdict=sheaf.verdict,
        obstructions=[o.summary for o in sheaf.obstructions],
        metrics={"artifact_sha256": sha, "obstruction_count": len(sheaf.obstructions)},
        details={"recomputed": recomputed, "sheaf_report": sheaf.to_dict()},
    )


# ---------------------------------------------------------------------------
# Domain 5: Dynamic Constraint Planning & Counterfactual Replanning
# ---------------------------------------------------------------------------

def verify_constraint_plan(
    candidates: Sequence[Dict[str, Any]],
    available_minutes: int,
    allow_cloud: bool,
    proposed_choice: Optional[str],
) -> VerificationReceipt:
    """Independently compute the exact optimal feasible candidate under time & offline constraints.

    Priority rule: higher `priority` (int, higher=more urgent), tie-break by shorter `total_minutes`,
    then lexicographic `id`. If no candidate fits, `expected_choice = None` (honest INFEASIBLE).
    """
    feasible = [
        c
        for c in candidates
        if int(c["total_minutes"]) <= int(available_minutes)
        and (allow_cloud or not bool(c.get("requires_cloud", False)))
    ]
    feasible.sort(key=lambda c: (-int(c["priority"]), int(c["total_minutes"]), str(c["id"])))
    expected = feasible[0]["id"] if feasible else None

    charts = [
        EvidenceChart("agent_plan", "proposal", {"selected_id": proposed_choice}, authority_rank=0),
        EvidenceChart("exact_constraint_oracle", "verifier", {"selected_id": expected}, authority_rank=2),
    ]
    sheaf = compute_cech_obstructions(charts)
    return VerificationReceipt(
        domain="constraint_planning",
        passed=sheaf.coboundary_zero,
        sheaf_verdict=sheaf.verdict,
        obstructions=[o.summary for o in sheaf.obstructions],
        metrics={
            "feasible_count": len(feasible),
            "expected_choice": expected,
            "proposed_choice": proposed_choice,
        },
        details={"feasible_ids": [c["id"] for c in feasible]},
    )

"""Unified 5-Domain Cohomological Autonomous Solver.

Integrates:
- TCOP Čech gluing-obstruction detection & obstruction-driven iterative refinement;
- Non-commutative SO(4) trajectory tracking;
- Quantum-inspired `AmplitudeInterferenceRouter` for strategy selection;
- Local LLM proposal engine (HF 4-bit NF4 Qwen2.5-7B + optional H-LoRA, or loopback Ollama, or offline);
- Immutable external verifiers across all 5 domains + durable SQLite state ledger.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..quantum_core.amplitude_router import AmplitudeInterferenceRouter
from ..quantum_core.quantum_compute import GateOp
from .memory_store import NonCommutativeTrajectoryTracker, UnifiedMissionStore
from .verifiers import (
    VerificationReceipt,
    verify_artifact_claim,
    verify_constraint_plan,
    verify_lean4_theorem,
    verify_python_solution,
    verify_quantum_circuit,
)


def extract_code_block(text: str, lang: str = "python") -> str:
    """Extract the last fenced code block for `lang`, falling back to any fenced block or raw text."""
    pattern = re.compile(rf"```{lang}\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    matches = pattern.findall(text)
    if matches:
        return matches[-1].strip()
    generic = re.findall(r"```(?:\w+)?\s*\n(.*?)```", text, re.DOTALL)
    if generic:
        return generic[-1].strip()
    return text.strip()


@dataclass
class AutonomousMissionResult:
    mission_id: str
    domain: str
    status: str  # "SUCCEEDED" | "OBSTRUCTION_REFUSED" | "INFEASIBLE" | "FAILED"
    verdict: str
    iterations: int
    so4_trajectory_state: List[float]
    receipt: VerificationReceipt
    candidate_output: Any
    store_digest: str
    elapsed_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mission_id": self.mission_id,
            "domain": self.domain,
            "status": self.status,
            "verdict": self.verdict,
            "iterations": self.iterations,
            "so4_trajectory_state": self.so4_trajectory_state,
            "passed": self.receipt.passed,
            "sheaf_verdict": self.receipt.sheaf_verdict,
            "obstructions": self.receipt.obstructions,
            "metrics": self.receipt.metrics,
            "candidate_output": self.candidate_output,
            "store_digest": self.store_digest,
            "elapsed_s": self.elapsed_s,
        }


def _format_cases_readable(func_name: str, cases: Sequence[Dict[str, Any]]) -> str:
    lines = []
    for c in cases:
        args_str = ", ".join(repr(a) for a in c.get("args", []))
        if c.get("expect_raises"):
            lines.append(f"- {func_name}({args_str}) raises {c['expect_raises']}")
        else:
            lines.append(f"- {func_name}({args_str}) == {c['expected']!r}")
    return "\n".join(lines)


def _format_failures_readable(func_name: str, failures: Sequence[Dict[str, Any]]) -> str:
    if not failures:
        return "None"
    lines = []
    for f in failures[:4]:
        if "args" in f:
            args_str = ", ".join(repr(a) for a in f["args"])
            lines.append(f"- {func_name}({args_str}): {f.get('reason')}")
        else:
            lines.append(f"- {f.get('case_id')}: {f.get('reason')}")
    return "\n".join(lines)


class UnifiedAutonomousEngine:
    """Locally usable, verifier-gated, cohomologically sound autonomous mission solver."""

    def __init__(
        self,
        store_path: Path | str = Path("results/das_ql_agi_state.sqlite3"),
        llm_backend: Optional[Any] = None,
    ) -> None:
        self.store = UnifiedMissionStore(store_path)
        self.llm = llm_backend
        self.router = AmplitudeInterferenceRouter(
            arm_ids=["direct_propose", "obstruction_probe_refine", "symbolic_exact"],
            n_bits=4,
        )

    def solve_code_task(
        self,
        task_id: str,
        prompt: str,
        func_name: str,
        public_cases: Sequence[Dict[str, Any]],
        edge_probe_cases: Sequence[Dict[str, Any]] = (),
        hidden_cases: Sequence[Dict[str, Any]] = (),
        max_rounds: int = 2,
        enable_obstruction_probing: bool = True,
        initial_code: Optional[str] = None,
    ) -> AutonomousMissionResult:
        """Solve a Python coding task with optional TCOP Obstruction-Driven Edge-Case Probing.

        Crucial fairness invariant: `hidden_cases` are NEVER shown to the LLM!
        When `enable_obstruction_probing=True`, the solver checks BOTH `public_cases` AND
        independently constructed `edge_probe_cases` (representing boundary invariants derived
        from the problem spec, NOT hidden ground truth) to detect Čech obstruction
        `δ(public_chart, edge_probe_chart) ≠ 0` and trigger targeted repair before final grading.
        """
        t0 = time.perf_counter()
        mission_id = f"code_{task_id}_{uuid.uuid4().hex[:8]}"
        tracker = NonCommutativeTrajectoryTracker()
        tracker.step(f"START:{task_id}")

        system_prompt = (
            "You are a rigorous Python engineer. Write ONLY a clean, self-contained Python function "
            f"named `{func_name}` inside a ```python ... ``` code block. Do not use external packages, "
            "file I/O, or OS calls. Handle all boundary conditions carefully."
        )
        public_summary = _format_cases_readable(func_name, public_cases)
        user_msg = (
            f"Specification:\n{prompt}\n\n"
            f"Function name: `{func_name}`\n"
            f"Public test examples:\n{public_summary}\n\n"
            "Return ONLY the complete ```python``` implementation."
        )

        code = initial_code or ""
        rounds_used = 0

        for r in range(max_rounds):
            rounds_used = r + 1
            if r == 0 and not code:
                if self.llm is None:
                    raise RuntimeError("No LLM backend configured and no initial_code provided")
                resp = self.llm.generate(system_prompt, user_msg, max_new_tokens=640, temperature=0.0)
                code = extract_code_block(resp.text, "python")
                tracker.step(f"PROPOSE_R{r}:{resp.response_sha256[:12]}")
                self.store.append_event(mission_id, f"propose_r{r}", {"sha": resp.response_sha256})

            # Local pre-commit check uses ONLY public_cases (+ edge_probe_cases if enabled), NEVER hidden_cases!
            pre_probes = edge_probe_cases if enable_obstruction_probing else ()
            pre_receipt = verify_python_solution(
                code=code,
                func_name=func_name,
                public_cases=public_cases,
                edge_probe_cases=pre_probes,
                hidden_cases=(),
            )
            tracker.step(f"PRECHECK_R{r}:{pre_receipt.sheaf_verdict}")
            self.store.append_event(mission_id, f"precheck_r{r}", pre_receipt.metrics)

            if pre_receipt.passed or r == max_rounds - 1 or self.llm is None:
                break

            # Obstruction-driven targeted repair prompt (citing exact failing public or edge probes)
            pub_fails = _format_failures_readable(func_name, pre_receipt.details["public"]["failures"])
            edge_fails = _format_failures_readable(
                func_name, pre_receipt.details["edge"]["failures"] if pre_receipt.details["edge"] else []
            )
            repair_msg = (
                f"Your previous implementation of `{func_name}` triggered a TCOP verification obstruction.\n"
                f"Specification:\n{prompt}\n\n"
                f"Previous code:\n```python\n{code}\n```\n\n"
                f"Public test failures:\n{pub_fails}\n\n"
                f"Edge-case boundary probe failures (Čech δ≠0):\n{edge_fails}\n\n"
                "Fix the root cause cleanly without hardcoding specific inputs. "
                "Return ONLY the complete corrected ```python``` code block."
            )
            resp = self.llm.generate(system_prompt, repair_msg, max_new_tokens=640, temperature=0.0)
            code = extract_code_block(resp.text, "python")
            tracker.step(f"REPAIR_R{r}:{resp.response_sha256[:12]}")
            self.store.append_event(mission_id, f"repair_r{r}", {"sha": resp.response_sha256})

        # Final immutable grading INCLUDING sealed hidden_cases!
        final_receipt = verify_python_solution(
            code=code,
            func_name=func_name,
            public_cases=public_cases,
            edge_probe_cases=edge_probe_cases if enable_obstruction_probing else (),
            hidden_cases=hidden_cases,
        )
        tracker.step(f"FINAL:{final_receipt.passed}")
        status = "SUCCEEDED" if final_receipt.passed else "FAILED"
        digest = self.store.record_mission(
            mission_id=mission_id,
            domain="code_synthesis",
            objective=prompt[:240],
            status=status,
            verdict=final_receipt.sheaf_verdict,
            so4_state=tracker.signature(),
            result={"metrics": final_receipt.metrics, "obstructions": final_receipt.obstructions},
        )
        return AutonomousMissionResult(
            mission_id=mission_id,
            domain="code_synthesis",
            status=status,
            verdict=final_receipt.sheaf_verdict,
            iterations=rounds_used,
            so4_trajectory_state=tracker.signature(),
            receipt=final_receipt,
            candidate_output=code,
            store_digest=digest,
            elapsed_s=round(time.perf_counter() - t0, 4),
        )

    def solve_lean4_task(
        self,
        task_id: str,
        theorem_statement: str,
        theorem_name: str,
        max_rounds: int = 2,
        initial_lean: Optional[str] = None,
    ) -> AutonomousMissionResult:
        """Synthesize and kernel-verify a zero-import Lean 4.36.0 theorem with obstruction-guided repair."""
        t0 = time.perf_counter()
        mission_id = f"lean_{task_id}_{uuid.uuid4().hex[:8]}"
        tracker = NonCommutativeTrajectoryTracker()
        tracker.step(f"START_LEAN:{task_id}")

        sys_prompt = (
            "You are a Lean 4.36.0 formalization expert. Produce ONLY a zero-import Lean 4 proof "
            "inside ```lean ... ``` with ZERO `import`, ZERO `sorry`, ZERO `admit`, ZERO `axiom`, "
            "and ZERO `native_decide`. Use valid Lean 4 tactics (`omega`, `decide`, `rfl`, `simp`, "
            "`cases b <;> rfl`, `rcases h with rfl | rfl <;> decide`, `exact Nat.add_assoc a b c`). "
            "Do NOT use Lean 3 syntax like `{ ... }` or `;` (use `<;>` in Lean 4)."
        )
        usr_prompt = f"Prove the following theorem in zero-import Lean 4.36.0:\n\n{theorem_statement}"

        lean_src = initial_lean or ""
        rounds_used = 0
        receipt = VerificationReceipt("lean4_formal", False, "OBSTRUCTION_DETECTED")

        for r in range(max_rounds):
            rounds_used = r + 1
            if r == 0 and not lean_src:
                if self.llm is None:
                    raise RuntimeError("No LLM backend configured and no initial_lean provided")
                resp = self.llm.generate(sys_prompt, usr_prompt, max_new_tokens=360, temperature=0.0)
                lean_src = extract_code_block(resp.text, "lean")
                tracker.step(f"LEAN_PROPOSE:{resp.response_sha256[:12]}")

            receipt = verify_lean4_theorem(lean_src, required_theorem_name=theorem_name)
            tracker.step(f"LEAN_CHECK:{receipt.passed}")
            if receipt.passed or r == max_rounds - 1 or self.llm is None:
                break

            repair = (
                f"Lean 4.36.0 rejected your proof:\n```lean\n{lean_src}\n```\n"
                f"Compiler diagnostic:\n{receipt.obstructions}\n"
                "Fix the proof using only built-in zero-import tactics (`omega`, `decide`, `rfl`, `simp`, `grind`, `induction`). "
                "Return ONLY ```lean ... ```."
            )
            resp = self.llm.generate(sys_prompt, repair, max_new_tokens=360, temperature=0.0)
            lean_src = extract_code_block(resp.text, "lean")
            tracker.step(f"LEAN_REPAIR:{resp.response_sha256[:12]}")

        status = "SUCCEEDED" if receipt.passed else "FAILED"
        digest = self.store.record_mission(
            mission_id=mission_id,
            domain="lean4_formal",
            objective=theorem_statement[:240],
            status=status,
            verdict=receipt.sheaf_verdict,
            so4_state=tracker.signature(),
            result={"metrics": receipt.metrics, "obstructions": receipt.obstructions},
        )
        return AutonomousMissionResult(
            mission_id=mission_id,
            domain="lean4_formal",
            status=status,
            verdict=receipt.sheaf_verdict,
            iterations=rounds_used,
            so4_trajectory_state=tracker.signature(),
            receipt=receipt,
            candidate_output=lean_src,
            store_digest=digest,
            elapsed_s=round(time.perf_counter() - t0, 4),
        )

    def solve_quantum_task(
        self,
        task_id: str,
        n_qubits: int,
        gates: Sequence[GateOp],
        target_qubit: int = 0,
        max_terms: int = 8192,
        tol: float = 1e-10,
    ) -> AutonomousMissionResult:
        """Run verifiable quantum-inspired cross-backend simulation with explicit BQP-cliff honesty."""
        t0 = time.perf_counter()
        mission_id = f"qsim_{task_id}_{uuid.uuid4().hex[:8]}"
        tracker = NonCommutativeTrajectoryTracker()
        tracker.step(f"QSIM_START:{n_qubits}Q")
        receipt = verify_quantum_circuit(n_qubits, gates, target_qubit=target_qubit, max_terms=max_terms, tol=tol)
        tracker.step(f"QSIM_VERDICT:{receipt.sheaf_verdict}")
        status = "SUCCEEDED" if receipt.passed else "OBSTRUCTION_REFUSED"
        digest = self.store.record_mission(
            mission_id=mission_id,
            domain="quantum_compute",
            objective=f"{n_qubits}Q circuit target Z_{target_qubit}",
            status=status,
            verdict=receipt.sheaf_verdict,
            so4_state=tracker.signature(),
            result={"metrics": receipt.metrics, "obstructions": receipt.obstructions},
        )
        return AutonomousMissionResult(
            mission_id=mission_id,
            domain="quantum_compute",
            status=status,
            verdict=receipt.sheaf_verdict,
            iterations=1,
            so4_trajectory_state=tracker.signature(),
            receipt=receipt,
            candidate_output=receipt.metrics,
            store_digest=digest,
            elapsed_s=round(time.perf_counter() - t0, 4),
        )

    def solve_artifact_audit_task(
        self,
        task_id: str,
        artifact_path: Path | str,
        claimed_metrics: Dict[str, Any],
        recompute_fn,
        tol: float = 1e-6,
    ) -> AutonomousMissionResult:
        """Independently verify claims against raw bytes, refusing silently glued contradictions."""
        t0 = time.perf_counter()
        mission_id = f"audit_{task_id}_{uuid.uuid4().hex[:8]}"
        tracker = NonCommutativeTrajectoryTracker()
        tracker.step(f"AUDIT_READ:{Path(artifact_path).name}")
        receipt = verify_artifact_claim(artifact_path, claimed_metrics, recompute_fn, tol=tol)
        tracker.step(f"AUDIT_VERDICT:{receipt.sheaf_verdict}")
        status = "SUCCEEDED" if receipt.passed else "OBSTRUCTION_REFUSED"
        digest = self.store.record_mission(
            mission_id=mission_id,
            domain="artifact_audit",
            objective=f"Verify {Path(artifact_path).name}",
            status=status,
            verdict=receipt.sheaf_verdict,
            so4_state=tracker.signature(),
            result={"metrics": receipt.metrics, "obstructions": receipt.obstructions},
        )
        return AutonomousMissionResult(
            mission_id=mission_id,
            domain="artifact_audit",
            status=status,
            verdict=receipt.sheaf_verdict,
            iterations=1,
            so4_trajectory_state=tracker.signature(),
            receipt=receipt,
            candidate_output=receipt.details["recomputed"],
            store_digest=digest,
            elapsed_s=round(time.perf_counter() - t0, 4),
        )

    def solve_dynamic_planning_task(
        self,
        task_id: str,
        candidates: Sequence[Dict[str, Any]],
        events: Sequence[Dict[str, Any]],
    ) -> AutonomousMissionResult:
        """Plan under constraints and dynamically replan whenever environment events break preconditions."""
        t0 = time.perf_counter()
        mission_id = f"plan_{task_id}_{uuid.uuid4().hex[:8]}"
        tracker = NonCommutativeTrajectoryTracker()
        history: List[Dict[str, Any]] = []
        last_receipt = None
        last_choice = None

        for idx, ev in enumerate(events):
            avail = int(ev["available_minutes"])
            allow_cloud = bool(ev.get("allow_cloud", False))
            tracker.step(f"PLAN_EV{idx}:min={avail},cloud={allow_cloud}")
            feasible = [
                c
                for c in candidates
                if int(c["total_minutes"]) <= avail and (allow_cloud or not bool(c.get("requires_cloud", False)))
            ]
            feasible.sort(key=lambda c: (-int(c["priority"]), int(c["total_minutes"]), str(c["id"])))
            choice = feasible[0]["id"] if feasible else None
            rec = verify_constraint_plan(candidates, avail, allow_cloud, choice)
            history.append(
                {
                    "event_idx": idx,
                    "available_minutes": avail,
                    "allow_cloud": allow_cloud,
                    "selected_id": choice,
                    "status": "FEASIBLE" if choice is not None else "INFEASIBLE",
                    "verified": rec.passed,
                }
            )
            last_receipt = rec
            last_choice = choice

        assert last_receipt is not None
        all_verified = all(h["verified"] for h in history)
        status = "SUCCEEDED" if all_verified else "FAILED"
        digest = self.store.record_mission(
            mission_id=mission_id,
            domain="constraint_planning",
            objective=f"Dynamic planning over {len(events)} constraint shifts",
            status=status,
            verdict=last_receipt.sheaf_verdict,
            so4_state=tracker.signature(),
            result={"history": history},
        )
        return AutonomousMissionResult(
            mission_id=mission_id,
            domain="constraint_planning",
            status=status,
            verdict=last_receipt.sheaf_verdict,
            iterations=len(events),
            so4_trajectory_state=tracker.signature(),
            receipt=last_receipt,
            candidate_output={"final_choice": last_choice, "replan_history": history},
            store_digest=digest,
            elapsed_s=round(time.perf_counter() - t0, 4),
        )

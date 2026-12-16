"""Local CLI Entrypoint for DAS-Unified-QL-AGI.

Usage:
  python -m das_ql_agi doctor
  python -m das_ql_agi audit-lean
  python -m das_ql_agi verify-quantum
  python -m das_ql_agi benchmark
  python -m das_ql_agi evolve [--enable-hlora]
  python -m das_ql_agi solve --domain <quantum|lean|plan|code> ...
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from .evolution.fast_evolution import benchmark_quantum_vs_classical_router, run_fast_evolution_ablation
from .evolution.slow_hlora_evolution import run_slow_hlora_self_evolution
from .quantum_core.hypercomplex_scan import verify_hypercomplex_scans
from .quantum_core.quantum_compute import SparsePauliPropagator, cross_verify_circuit
from .runtime.autonomous_engine import UnifiedAutonomousEngine
from .runtime.llm_backends import LocalHF4BitBackend, detect_local_capabilities
from .runtime.memory_store import UnifiedMissionStore


def cmd_doctor(_args: argparse.Namespace) -> int:
    caps = detect_local_capabilities()
    lean_dir = Path(__file__).resolve().parent.parent / "lean"
    caps["lean_tcop_project_present"] = (lean_dir / "AuditUnifiedTCOP.lean").exists()
    print(json.dumps(caps, indent=2, ensure_ascii=False))
    return 0


def cmd_audit_lean(_args: argparse.Namespace) -> int:
    lean_dir = Path(__file__).resolve().parent.parent / "lean"
    p1 = subprocess.run(["lake", "build"], cwd=str(lean_dir), capture_output=True, text=True)
    print(p1.stdout)
    if p1.returncode != 0:
        print(p1.stderr, file=sys.stderr)
        return p1.returncode
    p2 = subprocess.run(
        ["lake", "env", "leanchecker", "--fresh", "AuditUnifiedTCOP"],
        cwd=str(lean_dir),
        capture_output=True,
        text=True,
    )
    print(f"leanchecker --fresh exit code: {p2.returncode}")
    if p2.returncode != 0:
        print(p2.stderr, file=sys.stderr)
    return p2.returncode


def cmd_verify_quantum(_args: argparse.Namespace) -> int:
    scan = verify_hypercomplex_scans(batch_size=32, seq_len=256, device="auto")
    gates = [
        ("H", (0,), None),
        ("RX", (1,), 0.7),
        ("CNOT", (0, 1), None),
        ("RZ", (1,), 0.45),
        ("CZ", (1, 2), None),
        ("RX", (2,), -0.6),
    ]
    qv = cross_verify_circuit(4, gates, target_qubit=2, max_terms=4096, tol=1e-10)
    out = {
        "hypercomplex_gpu_scans": scan,
        "quantum_4q_cross_verify": {
            "exact": qv.exact_expectation,
            "pauli": qv.pauli_expectation,
            "abs_diff": qv.abs_diff,
            "verdict": qv.sheaf_verdict,
            "passed": qv.passed,
            "pauli_telemetry": qv.pauli_telemetry,
        },
        "router_ablation": benchmark_quantum_vs_classical_router(),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if (scan["passed"] and qv.passed) else 1


def cmd_evolve(args: argparse.Namespace) -> int:
    store = UnifiedMissionStore(args.store)
    report: dict = {}
    llm = LocalHF4BitBackend()
    try:
        engine = UnifiedAutonomousEngine(store_path=args.store, llm_backend=llm)
        fast_res = run_fast_evolution_ablation(engine, store)
        report["fast_evolution"] = fast_res
    finally:
        llm.unload()

    if args.enable_hlora:
        slow_res = run_slow_hlora_self_evolution(
            store=store,
            output_dir=Path(args.output_dir),
            extra_verified_trajectories=report["fast_evolution"]["verified_trajectories"],
            alg_dim=args.alg_dim,
            rank=args.rank,
        )
        report["slow_hlora_evolution"] = slow_res

    out_file = Path(args.output_dir) / "evolution_run_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved evolution report to {out_file}")
    print(json.dumps({k: ("completed" if k in report else "skipped") for k in ("fast_evolution", "slow_hlora_evolution")}, indent=2))
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    llm = None if args.offline else LocalHF4BitBackend(adapter_path=args.adapter)
    engine = UnifiedAutonomousEngine(store_path=args.store, llm_backend=llm)
    try:
        if args.domain == "lean":
            res = engine.solve_lean4_task(
                task_id="cli_lean",
                theorem_statement=args.prompt,
                theorem_name=args.theorem_name or "user_theorem",
                max_rounds=args.max_rounds,
            )
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            return 0 if res.receipt.passed else 1
        elif args.domain == "plan":
            spec = json.loads(Path(args.spec_file).read_text(encoding="utf-8"))
            res = engine.solve_dynamic_planning_task(
                task_id="cli_plan",
                candidates=spec["candidates"],
                events=spec["events"],
            )
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            return 0 if res.receipt.passed else 1
        elif args.domain == "quantum":
            spec = json.loads(Path(args.spec_file).read_text(encoding="utf-8"))
            gates = [(g[0], tuple(g[1]), g[2] if len(g) > 2 else None) for g in spec["gates"]]
            res = engine.solve_quantum_task(
                task_id="cli_qsim",
                n_qubits=int(spec["n_qubits"]),
                gates=gates,
                target_qubit=int(spec.get("target_qubit", 0)),
            )
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            return 0 if res.receipt.passed else 1
        else:
            if not args.spec_file:
                raise SystemExit("--spec-file is required for --domain code")
            spec = json.loads(Path(args.spec_file).read_text(encoding="utf-8"))
            res = engine.solve_code_task(
                task_id=spec.get("task_id", "cli_code"),
                prompt=spec["prompt"],
                func_name=spec["func_name"],
                public_cases=spec["public_cases"],
                edge_probe_cases=spec.get("edge_probe_cases", []),
                hidden_cases=spec.get("hidden_cases", []),
                max_rounds=args.max_rounds,
                enable_obstruction_probing=True,
            )
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            return 0 if res.receipt.passed else 1
    finally:
        if llm is not None:
            llm.unload()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="das_ql_agi", description="DAS-Unified-QL-AGI Local System CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Inspect local GPU, Lean 4.36, cached LLMs, and loopback endpoints")
    sub.add_parser("audit-lean", help="Build and leanchecker-verify the zero-import TCOP Lean 4 library")
    sub.add_parser("verify-quantum", help="Run GPU hypercomplex scans, quantum cross-verify & router ablation")

    p_ev = sub.add_parser("evolve", help="Run real dual-speed autonomous self-evolution locally")
    p_ev.add_argument("--store", default="results/das_ql_agi_state.sqlite3")
    p_ev.add_argument("--output-dir", default="results")
    p_ev.add_argument("--enable-hlora", action="store_true", help="Run real GPU 4-bit NF4 H-LoRA/O-LoRA consolidation")
    p_ev.add_argument("--alg-dim", type=int, default=4, choices=[4, 8])
    p_ev.add_argument("--rank", type=int, default=16)

    p_slv = sub.add_parser("solve", help="Solve a verifiable mission in code/lean/quantum/plan domain")
    p_slv.add_argument("--domain", required=True, choices=["code", "lean", "quantum", "plan"])
    p_slv.add_argument("--prompt", default="")
    p_slv.add_argument("--theorem-name", default="")
    p_slv.add_argument("--spec-file", default="")
    p_slv.add_argument("--adapter", default=None)
    p_slv.add_argument("--offline", action="store_true")
    p_slv.add_argument("--max-rounds", type=int, default=2)
    p_slv.add_argument("--store", default="results/das_ql_agi_state.sqlite3")

    args = parser.parse_args(argv)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    if args.cmd == "audit-lean":
        return cmd_audit_lean(args)
    if args.cmd == "verify-quantum":
        return cmd_verify_quantum(args)
    if args.cmd == "evolve":
        return cmd_evolve(args)
    if args.cmd == "solve":
        return cmd_solve(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

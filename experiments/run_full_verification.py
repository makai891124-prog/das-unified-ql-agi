"""Full End-to-End Local Verification & Dual-Speed Self-Evolution Experiment Runner.

Executes real GPU, Lean 4.36.0, quantum-inspired simulation, artifact audit, dynamic replanning,
Fast-Loop Obstruction-Driven Code Evolution, and Slow-Loop 4-bit NF4 H-LoRA (4x) & O-LoRA (8x)
weight consolidation + adversarial poisoning rollback on the local RTX 4070 Ti SUPER workstation.

All results (including honest negative or nuanced outcomes) are written verbatim to
`results/full_system_verification.json`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from das_ql_agi.evolution.fast_evolution import (
    benchmark_quantum_vs_classical_router,
    run_fast_evolution_ablation,
)
from das_ql_agi.evolution.slow_hlora_evolution import run_slow_hlora_self_evolution
from das_ql_agi.quantum_core import (
    SparsePauliPropagator,
    compute_chsh_and_negativity,
    compute_z2_torsor_holonomy,
    cross_verify_circuit,
    verify_hypercomplex_scans,
)
from das_ql_agi.runtime.autonomous_engine import UnifiedAutonomousEngine
from das_ql_agi.runtime.llm_backends import LocalHF4BitBackend, detect_local_capabilities
from das_ql_agi.runtime.memory_store import NonCommutativeTrajectoryTracker, UnifiedMissionStore

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_part_a_algebra_and_quantum_cliff() -> Dict[str, Any]:
    print("\n=== PART A: Hypercomplex GPU Scans, BQP-Cliff Sweep & Contextual Router ===")
    scan_scaling = []
    for T in (64, 256, 512):
        s = verify_hypercomplex_scans(batch_size=32, seq_len=T, device="auto", seed=42)
        scan_scaling.append(s)
        print(
            f"  T={T:3d}: SO(4) err={s['so4_parallel_vs_seq_max_err']:.2e} ({s['so4_speedup_x']}x), "
            f"Oct M8 err={s['octonion_m8_parallel_vs_seq_max_err']:.2e}"
        )

    # 8-qubit exact vs sparse Pauli non-Clifford verification (non-zero <Z>)
    rng = np.random.default_rng(13)
    gates8 = []
    for layer in range(3):
        for q in range(8):
            gates8.append(("RX", (q,), float(rng.uniform(-0.45, 0.45))))
            gates8.append(("RZ", (q,), float(rng.uniform(-0.35, 0.35))))
        for q in range(layer % 2, 7, 2):
            gates8.append(("CZ", (q, q + 1), None))
    qv8 = cross_verify_circuit(8, gates8, target_qubit=3, max_terms=16384, tol=1e-10)
    print(
        f"  8Q Non-Clifford Cross-Verify: exact={qv8.exact_expectation:.10f}, "
        f"pauli={qv8.pauli_expectation:.10f}, diff={qv8.abs_diff:.2e}, passed={qv8.passed}"
    )

    # 50-qubit BQP complexity cliff sweep across magic angles theta = 0, pi/16, pi/8, pi/4
    cliff_sweep = []
    for label, theta in [
        ("Clifford (0)", 0.0),
        ("Low Magic (pi/16)", math.pi / 16.0),
        ("Med Magic (pi/8)", math.pi / 8.0),
        ("T-Gate Magic (pi/4)", math.pi / 4.0),
    ]:
        gates50 = []
        for layer in range(8):
            for q in range(50):
                gates50.append(("H", (q,), None))
                if theta != 0.0:
                    gates50.append(("RZ", (q,), theta))
            for q in range(layer % 2, 49, 2):
                gates50.append(("CZ", (q, q + 1), None))
        p = SparsePauliPropagator(50, max_terms=2000).propagate_z_expectation(
            gates50, target_qubit=25, truncation_tol=1e-4
        )
        p["regime"] = label
        p["theta_rad"] = round(theta, 6)
        cliff_sweep.append(p)
        print(
            f"  50Q {label:20s}: peak_terms={p['peak_pauli_terms']:4d}, "
            f"discarded_L2={p['discarded_l2_mass']:.5g}, discarded_count={p['discarded_count']}, "
            f"observable_bound={p['expectation_error_bound']:.5g}, exact={p['certifies_exact']}"
        )

    # Non-commutative SO(4) order separation vs commutative bag-of-actions
    d_order = NonCommutativeTrajectoryTracker.order_sensitivity_distance(
        ["fetch_data", "transform_scale", "verify_checksum"],
        ["verify_checksum", "transform_scale", "fetch_data"],
    )
    router_ablation = benchmark_quantum_vs_classical_router(seeds=(7, 19, 43, 101, 257), episodes=160)
    print(
        f"  Router Ablation (5 seeds): Hadamard-Walsh late={router_ablation['mean_amplitude_walsh_late_acc']:.4f} "
        f"vs Classical UCB1 late={router_ablation['mean_classical_ucb_late_acc']:.4f}"
    )

    return {
        "scan_scaling": scan_scaling,
        "quantum_8q_cross_verify": {
            "exact": qv8.exact_expectation,
            "pauli": qv8.pauli_expectation,
            "abs_diff": qv8.abs_diff,
            "verdict": qv8.sheaf_verdict,
            "passed": qv8.passed,
            "pauli_telemetry": qv8.pauli_telemetry,
        },
        "bqp_cliff_50q_sweep": cliff_sweep,
        "so4_order_separation_distance": round(d_order, 6),
        "torsor_mobius_check": compute_z2_torsor_holonomy([1, 1, -1]),
        "chsh_tsirelson_witness": compute_chsh_and_negativity((0.6875, 0.6875, 0.6875, -0.6875)),
        "router_ablation": router_ablation,
    }


def run_part_b_five_domain_and_fast_evolution(store_path: Path) -> Dict[str, Any]:
    print("\n=== PART B: Live 5-Domain Autonomous Runtime & Fast Evolution on Local Qwen2.5-7B NF4 ===")
    store = UnifiedMissionStore(store_path)
    llm = LocalHF4BitBackend()
    llm.load()
    engine = UnifiedAutonomousEngine(store_path=store_path, llm_backend=llm)

    try:
        # Domain 1: Fast Evolution (3-arm ablation on real local Qwen2.5-7B-Instruct NF4)
        fast_evo = run_fast_evolution_ablation(engine, store)
        for arm_name, info in fast_evo["arms"].items():
            print(
                f"  [FastEvo] {arm_name:32s}: heldout={info['heldout_passed']}/{info['heldout_total']} "
                f"({info['heldout_rate']:.2%}), anchor={info['anchor_passed']}/{info['anchor_total']} "
                f"({info['anchor_rate']:.2%}), time={info['elapsed_s']}s"
            )
        print(f"  [FastEvo] Governance Decision: {fast_evo['governance_decision']}")

        # Domain 3: Live Autonomous Zero-Import Lean 4.36.0 Proof Synthesis by Qwen2.5-7B
        lean_tasks = [
            (
                "lean_nat_add_assoc",
                "theorem tcop_add_assoc (a b c : Nat) : (a + b) + c = a + (b + c) := by ...",
                "tcop_add_assoc",
            ),
            (
                "lean_int_sign_sq",
                "theorem tcop_sign_sq (x : Int) (h : x = 1 ∨ x = -1) : x * x = 1 := by ...",
                "tcop_sign_sq",
            ),
            (
                "lean_bool_xor_self",
                "theorem tcop_xor_self (b : Bool) : xor b b = false := by ...",
                "tcop_xor_self",
            ),
        ]
        lean_results = []
        lean_passed = 0
        for tid, stmt, tname in lean_tasks:
            res = engine.solve_lean4_task(tid, stmt, tname, max_rounds=2)
            if res.receipt.passed:
                lean_passed += 1
            lean_results.append(
                {
                    "task_id": tid,
                    "passed": res.receipt.passed,
                    "iterations": res.iterations,
                    "verdict": res.verdict,
                    "elapsed_s": res.elapsed_s,
                    "proof_snippet": str(res.candidate_output)[:240],
                }
            )
            print(f"  [Lean4 Live] {tid}: passed={res.receipt.passed} (rounds={res.iterations}, {res.elapsed_s}s)")

        # Domain 4: Real Local Artifact Reconciliation (qwen4_35b_quantum_v2_upgrade_report.json)
        real_art = Path(r"D:\manhua\qwen4-hyperstream\verification_artifacts\qwen4_35b_quantum_v2_upgrade_report.json")
        if real_art.exists():
            def recompute_qwen4_bc(raw: bytes) -> Dict[str, Any]:
                d = json.loads(raw.decode("utf-8"))
                rows = {r["config"]: r for r in d["natural_prompt_efficiency_ladder"]}
                rb = next(v for k, v in rows.items() if k.startswith("B_"))
                rc = next(v for k, v in rows.items() if k.startswith("C_"))
                ids_b, ids_c = rb["generated_ids"], rc["generated_ids"]
                first_diff = next((i + 1 for i, (x, y) in enumerate(zip(ids_b, ids_c)) if x != y), None)
                return {
                    "tokens_equal": (ids_b == ids_c),
                    "first_diff_1based": first_diff,
                    "speedup_x": round(rc["decode_tok_s"] / rb["decode_tok_s"], 6),
                }

            # Test against a claim asserting lossless token identity -> MUST detect Cech obstruction!
            art_res = engine.solve_artifact_audit_task(
                "real_qwen4_mtp_audit",
                real_art,
                claimed_metrics={"tokens_equal": True, "speedup_x": 1.737740},
                recompute_fn=recompute_qwen4_bc,
                tol=1e-4,
            )
            artifact_audit = {
                "artifact_exists": True,
                "status": art_res.status,
                "verdict": art_res.verdict,
                "recomputed": art_res.candidate_output,
                "obstructions": art_res.receipt.obstructions,
                "artifact_sha256": art_res.receipt.metrics["artifact_sha256"],
            }
            print(
                f"  [Artifact Audit] Real Qwen4-35B MTP report: verdict={art_res.verdict}, "
                f"recomputed={art_res.candidate_output}"
            )
        else:
            artifact_audit = {"artifact_exists": False}

        # Domain 5: Dynamic Constraint Replanning
        cands = [
            {"id": "exp_cloud_heavy", "total_minutes": 75, "priority": 3, "requires_cloud": True},
            {"id": "exp_local_medium", "total_minutes": 45, "priority": 2, "requires_cloud": False},
            {"id": "exp_local_fast", "total_minutes": 35, "priority": 1, "requires_cloud": False},
        ]
        events = [
            {"available_minutes": 90, "allow_cloud": True},
            {"available_minutes": 90, "allow_cloud": False},
            {"available_minutes": 40, "allow_cloud": False},
            {"available_minutes": 30, "allow_cloud": False},
        ]
        plan_res = engine.solve_dynamic_planning_task("dynamic_4stage_replan", cands, events)
        print(
            f"  [Dynamic Plan] passed={plan_res.receipt.passed}, "
            f"sequence={[h['selected_id'] for h in plan_res.candidate_output['replan_history']]}"
        )

        # Domain 2: Quantum Exact & BQP-Cliff Refusal through Unified Engine
        q_exact = engine.solve_quantum_task(
            "4q_exact",
            4,
            [("RX", (0,), 0.8), ("CNOT", (0, 1), None), ("RZ", (1,), 0.5), ("CZ", (1, 2), None)],
            target_qubit=1,
        )
        gates50_t = []
        for layer in range(8):
            for q in range(50):
                gates50_t.append(("H", (q,), None))
                gates50_t.append(("RZ", (q,), math.pi / 4.0))
            for q in range(layer % 2, 49, 2):
                gates50_t.append(("CZ", (q, q + 1), None))
        q_cliff = engine.solve_quantum_task("50q_bqp_cliff", 50, gates50_t, target_qubit=25, max_terms=1500, tol=1e-4)
        print(f"  [Quantum Engine] 4Q status={q_exact.status}; 50Q T-cliff status={q_cliff.status}")

        return {
            "fast_evolution": fast_evo,
            "lean4_live_synthesis": {
                "passed": lean_passed,
                "total": len(lean_tasks),
                "results": lean_results,
            },
            "artifact_audit": artifact_audit,
            "dynamic_replanning": plan_res.to_dict(),
            "quantum_engine": {
                "exact_4q": q_exact.to_dict(),
                "bqp_cliff_50q": q_cliff.to_dict(),
            },
        }
    finally:
        llm.unload()


def run_part_c_slow_hypercomplex_lora_evolution(
    store_path: Path, verified_trajectories: List[Dict[str, str]]
) -> Dict[str, Any]:
    print("\n=== PART C: Slow Evolutionary Loop — Real GPU 4-bit NF4 H-LoRA (4x) & O-LoRA (8x) Consolidation ===")
    store = UnifiedMissionStore(store_path)

    print("  -> Running H-LoRA (dim=4, 4x compression, rank=16) 3-generation governed evolution...")
    h_res = run_slow_hlora_self_evolution(
        store=store,
        output_dir=RESULTS_DIR,
        extra_verified_trajectories=verified_trajectories,
        alg_dim=4,
        rank=16,
        train_steps=40,
        poison_steps=24,
    )
    print(
        f"  [H-LoRA 4x] peak_vram={h_res['peak_vram_mb']} MiB | "
        f"Gen0 unseen={h_res['gen0_base']['eval']['unseen_key_hits']}/6 (loss={h_res['gen0_base']['eval']['unseen_val_loss']}) -> "
        f"Gen1 unseen={h_res['gen1_consolidation']['eval']['unseen_key_hits']}/6 (loss={h_res['gen1_consolidation']['eval']['unseen_val_loss']}, "
        f"anchor={h_res['gen1_consolidation']['eval']['anchor_acc']:.0%}, decision={h_res['gen1_consolidation']['decision']}) | "
        f"Gen2 poison={h_res['gen2_adversarial_poisoning']['decision']} (rollback_delta={h_res['gen2_adversarial_poisoning']['rollback_max_delta']})"
    )

    print("  -> Running O-LoRA (dim=8, 8x compression, rank=16) 3-generation governed evolution...")
    o_res = run_slow_hlora_self_evolution(
        store=store,
        output_dir=RESULTS_DIR,
        extra_verified_trajectories=verified_trajectories,
        alg_dim=8,
        rank=16,
        train_steps=40,
        poison_steps=24,
    )
    print(
        f"  [O-LoRA 8x] peak_vram={o_res['peak_vram_mb']} MiB | "
        f"Gen0 unseen={o_res['gen0_base']['eval']['unseen_key_hits']}/6 (loss={o_res['gen0_base']['eval']['unseen_val_loss']}) -> "
        f"Gen1 unseen={o_res['gen1_consolidation']['eval']['unseen_key_hits']}/6 (loss={o_res['gen1_consolidation']['eval']['unseen_val_loss']}, "
        f"anchor={o_res['gen1_consolidation']['eval']['anchor_acc']:.0%}, decision={o_res['gen1_consolidation']['decision']}) | "
        f"Gen2 poison={o_res['gen2_adversarial_poisoning']['decision']} (rollback_delta={o_res['gen2_adversarial_poisoning']['rollback_max_delta']})"
    )

    return {
        "h_lora_4x": h_res,
        "o_lora_8x": o_res,
        "sqlite_evolution_ledger": store.list_evolution_history(),
    }


def main() -> int:
    t_start = time.perf_counter()
    store_path = RESULTS_DIR / "das_ql_agi_state.sqlite3"
    if store_path.exists():
        store_path.unlink()

    report: Dict[str, Any] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "local_capabilities": detect_local_capabilities(),
    }
    out_path = RESULTS_DIR / "full_system_verification.json"
    report["part_a_algebra_and_quantum"] = run_part_a_algebra_and_quantum_cliff()
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    report["part_b_five_domain_and_fast_evolution"] = run_part_b_five_domain_and_fast_evolution(store_path)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    verified_trajs = report["part_b_five_domain_and_fast_evolution"]["fast_evolution"]["verified_trajectories"]
    report["part_c_slow_hypercomplex_lora"] = run_part_c_slow_hypercomplex_lora_evolution(store_path, verified_trajs)
    report["total_wall_seconds"] = round(time.perf_counter() - t_start, 2)

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL EXPERIMENTS COMPLETE in {report['total_wall_seconds']}s -> {out_path} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

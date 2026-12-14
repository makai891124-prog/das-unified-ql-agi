"""Comprehensive deterministic, adversarial, and secret-hygiene tests for DAS-Unified-QL-AGI."""

from __future__ import annotations

import json
import math
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from das_ql_agi.evolution.fast_evolution import benchmark_quantum_vs_classical_router
from das_ql_agi.evolution.slow_hlora_evolution import evaluate_slow_promotion_gate
from das_ql_agi.quantum_core import (
    EvidenceChart,
    SparsePauliPropagator,
    compute_cech_obstructions,
    compute_chsh_and_negativity,
    compute_noncommutative_holonomy,
    compute_z2_torsor_holonomy,
    cross_verify_circuit,
    inject_hypercomplex_lora,
    lora_state_sha256,
    max_lora_delta,
    restore_lora_state,
    snapshot_lora_state,
    verify_hypercomplex_scans,
)
from das_ql_agi.runtime.autonomous_engine import UnifiedAutonomousEngine
from das_ql_agi.runtime.memory_store import NonCommutativeTrajectoryTracker, UnifiedMissionStore
from das_ql_agi.runtime.verifiers import (
    static_ast_safety_check,
    verify_artifact_claim,
    verify_constraint_plan,
    verify_lean4_theorem,
    verify_python_solution,
)


class TestTCOPQuantumCore(unittest.TestCase):
    def test_01_cech_obstruction_and_exact_descent(self) -> None:
        # Consistent charts -> certified global descent
        rep_ok = compute_cech_obstructions(
            [
                EvidenceChart("c1", "proposal", {"speedup": 1.73774, "equal": False}, authority_rank=0),
                EvidenceChart("c2", "verifier", {"speedup": 1.7377401, "equal": False}, authority_rank=2),
            ],
            default_tol=1e-5,
        )
        self.assertTrue(rep_ok.coboundary_zero)
        self.assertEqual(rep_ok.verdict, "CERTIFIED_GLOBAL_DESCENT")
        self.assertIsNotNone(rep_ok.glued_global_section)

        # Contradictory charts -> obstruction detected, global section forbidden
        rep_bad = compute_cech_obstructions(
            [
                EvidenceChart("c1", "proposal", {"equal": True}, authority_rank=0),
                EvidenceChart("c2", "verifier", {"equal": False}, authority_rank=2),
            ]
        )
        self.assertFalse(rep_bad.coboundary_zero)
        self.assertEqual(rep_bad.verdict, "OBSTRUCTION_DETECTED")
        self.assertIsNone(rep_bad.glued_global_section)
        self.assertEqual(len(rep_bad.obstructions), 1)

    def test_02_torsor_holonomy_chsh_and_noncommutative_holonomy(self) -> None:
        mob = compute_z2_torsor_holonomy([1, 1, -1])
        self.assertEqual(mob["holonomy_w1"], -1)
        self.assertFalse(mob["has_global_section"])
        self.assertTrue(mob["double_cover_trivializes"])

        # Tsirelson-compatible CHSH = 2.75 > 2 -> forced negativity >= 0.1875
        chsh = compute_chsh_and_negativity((0.6875, 0.6875, 0.6875, -0.6875))
        self.assertTrue(chsh["violates_classical_kolmogorov"])
        self.assertTrue(chsh["within_tsirelson"])
        self.assertAlmostEqual(chsh["forced_min_negative_quasiprob_mass"], 0.1875, places=6)

        # Order separation: non-commutative trajectory tracker distinguishes a;b vs b;a
        d_order = NonCommutativeTrajectoryTracker.order_sensitivity_distance(
            ["read_archive", "run_verifier"],
            ["run_verifier", "read_archive"],
        )
        self.assertGreater(d_order, 1e-3)

        # Pauli X and Z non-commutative holonomy
        X = np.array([[0.0, 1.0], [1.0, 0.0]])
        Z = np.array([[1.0, 0.0], [0.0, -1.0]])
        hol = compute_noncommutative_holonomy(X, Z)
        self.assertTrue(hol["order_separating"])
        self.assertGreater(hol["commutator_frobenius"], 2.0)

    def test_03_hypercomplex_scans_and_quantum_bqp_cliff(self) -> None:
        scan = verify_hypercomplex_scans(batch_size=8, seq_len=64, device="auto")
        self.assertTrue(scan["passed"])
        self.assertLess(scan["so4_parallel_vs_seq_max_err"], 1e-12)
        self.assertLess(scan["octonion_m8_parallel_vs_seq_max_err"], 1e-12)

        # Non-trivial non-zero <Z> non-Clifford 6-qubit circuit exact parity
        gates = [
            ("RX", (0,), 0.7),
            ("H", (1,), None),
            ("CNOT", (0, 1), None),
            ("RZ", (1,), 0.55),
            ("CZ", (1, 2), None),
            ("RX", (2,), -0.8),
            ("CNOT", (2, 3), None),
            ("RZ", (3,), 0.35),
        ]
        qv = cross_verify_circuit(6, gates, target_qubit=2, max_terms=4096, tol=1e-10)
        self.assertTrue(qv.passed)
        self.assertGreater(abs(qv.exact_expectation), 0.1)
        self.assertLess(qv.abs_diff, 1e-12)

        # 40Q T-gate brickwork -> BQP cliff warning MUST fire
        gates40 = []
        for layer in range(8):
            for q in range(40):
                gates40.append(("H", (q,), None))
                gates40.append(("RZ", (q,), math.pi / 4.0))
            for q in range(layer % 2, 39, 2):
                gates40.append(("CZ", (q, q + 1), None))
        p40 = SparsePauliPropagator(40, max_terms=1024).propagate_z_expectation(gates40, target_qubit=20, truncation_tol=1e-4)
        self.assertTrue(p40["bqp_cliff_warning"])
        self.assertFalse(p40["certifies_exact"])
        self.assertGreater(p40["discarded_l2_mass"], 0.1)

    def test_04_hlora_olora_compression_and_zero_delta_rollback(self) -> None:
        class TinyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = nn.Linear(64, 64, bias=False)
                self.k_proj = nn.Linear(64, 64, bias=False)
                self.v_proj = nn.Linear(64, 64, bias=False)
                self.o_proj = nn.Linear(64, 64, bias=False)

        m_h = TinyNet()
        info_h = inject_hypercomplex_lora(m_h, rank=16, alg_dim=4)
        self.assertEqual(info_h["compression_ratio"], 4.0)

        m_o = TinyNet()
        info_o = inject_hypercomplex_lora(m_o, rank=16, alg_dim=8)
        self.assertEqual(info_o["compression_ratio"], 8.0)

        snap0 = snapshot_lora_state(m_h)
        sha0 = lora_state_sha256(snap0)
        with torch.no_grad():
            m_h.q_proj.A.add_(1.25)
        self.assertGreater(max_lora_delta(snap0, snapshot_lora_state(m_h)), 1.0)
        restore_lora_state(m_h, snap0)
        snap_post = snapshot_lora_state(m_h)
        self.assertEqual(max_lora_delta(snap0, snap_post), 0.0)
        self.assertEqual(lora_state_sha256(snap_post), sha0)


class TestVerifiersAndAutonomousRuntime(unittest.TestCase):
    def test_05_code_firewall_and_obstruction_detection(self) -> None:
        # Malicious code MUST be blocked by AST firewall
        ok, reason = static_ast_safety_check("import os\ndef f(x): return os.system('echo hi')")
        self.assertFalse(ok)
        self.assertIn("Forbidden import", reason)

        # Naive code passing public tests but failing edge probes -> public_vs_hidden_obstruction = True
        naive_code = "def safe_div(a, b):\n    return a / b\n"
        rec = verify_python_solution(
            code=naive_code,
            func_name="safe_div",
            public_cases=[{"id": "p1", "args": [10, 2], "expected": 5.0}],
            edge_probe_cases=[{"id": "e1", "args": [10, 0], "expect_raises": "ValueError"}],
            hidden_cases=[{"id": "h1", "args": [10, 0], "expect_raises": "ValueError"}],
        )
        self.assertFalse(rec.passed)
        self.assertEqual(rec.sheaf_verdict, "OBSTRUCTION_DETECTED")
        self.assertTrue(rec.metrics["public_vs_hidden_obstruction"])

    def test_06_live_lean4_verifier_accepts_sound_and_rejects_sorry(self) -> None:
        bad = verify_lean4_theorem("theorem bad : 1 = 2 := by sorry", required_theorem_name="bad")
        self.assertFalse(bad.passed)
        self.assertEqual(bad.sheaf_verdict, "OBSTRUCTION_DETECTED")

        good = verify_lean4_theorem(
            "theorem add_comm_nat (a b : Nat) : a + b = b + a := by omega",
            required_theorem_name="add_comm_nat",
        )
        self.assertTrue(good.passed, msg=f"Lean verifier failed: {good.obstructions}")
        self.assertEqual(good.sheaf_verdict, "CERTIFIED_GLOBAL_DESCENT")

    def test_07_artifact_reconciliation_and_dynamic_replanning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "state.sqlite3"
            art = Path(td) / "sample.json"
            art.write_text(json.dumps({"b_tok_s": 4.0, "c_tok_s": 7.0, "ids_b": [1, 2], "ids_c": [1, 3]}), encoding="utf-8")

            def recompute(raw: bytes):
                d = json.loads(raw.decode("utf-8"))
                return {"speedup_x": d["c_tok_s"] / d["b_tok_s"], "tokens_equal": d["ids_b"] == d["ids_c"]}

            engine = UnifiedAutonomousEngine(store_path=db, llm_backend=None)
            # Claim says tokens_equal=True -> MUST be refuted via Čech obstruction!
            res_ref = engine.solve_artifact_audit_task(
                "m001_like", art, {"speedup_x": 1.75, "tokens_equal": True}, recompute
            )
            self.assertEqual(res_ref.status, "OBSTRUCTION_REFUSED")
            self.assertEqual(res_ref.verdict, "OBSTRUCTION_DETECTED")

            # Dynamic replanning across cloud loss, window shrink, and infeasibility
            cands = [
                {"id": "alpha", "total_minutes": 75, "priority": 3, "requires_cloud": True},
                {"id": "beta", "total_minutes": 45, "priority": 2, "requires_cloud": False},
                {"id": "gamma", "total_minutes": 35, "priority": 1, "requires_cloud": False},
            ]
            events = [
                {"available_minutes": 90, "allow_cloud": True},
                {"available_minutes": 90, "allow_cloud": False},
                {"available_minutes": 40, "allow_cloud": False},
                {"available_minutes": 30, "allow_cloud": False},
            ]
            res_plan = engine.solve_dynamic_planning_task("dyn_plan", cands, events)
            self.assertEqual(res_plan.status, "SUCCEEDED")
            choices = [h["selected_id"] for h in res_plan.candidate_output["replan_history"]]
            self.assertEqual(choices, ["alpha", "beta", "gamma", None])

    def test_08_walsh_amplitude_router_outperforms_noncontextual_ucb(self) -> None:
        res = benchmark_quantum_vs_classical_router(seeds=(7, 19, 43), episodes=160)
        self.assertGreater(res["mean_amplitude_walsh_late_acc"], res["mean_classical_ucb_late_acc"] + 0.25)

    def test_09_secret_hygiene_across_repo(self) -> None:
        root = Path(__file__).resolve().parent.parent
        secret_rxs = [
            re.compile(r"ghp_[A-Za-z0-9]{20,}"),
            re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
            re.compile(r"hf_[A-Za-z0-9]{20,}"),
            re.compile(r"sk-[A-Za-z0-9]{20,}"),
            re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
            re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
        ]
        for p in root.rglob("*"):
            if not p.is_file() or ".lake" in p.parts or ".git" in p.parts:
                continue
            if p.suffix.lower() in {".pdf", ".png", ".pt", ".sqlite3", ".pyc"}:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for rx in secret_rxs:
                self.assertIsNone(rx.search(txt), f"Potential secret found in {p}")

    def test_10_slow_promotion_gate_rejects_nll_only_zero_accuracy_gain(self) -> None:
        base = {"unseen_key_acc": 0.0, "unseen_val_loss": 5.77, "anchor_acc": 1.0}
        nll_only = {"unseen_key_acc": 0.0, "unseen_val_loss": 3.20, "anchor_acc": 1.0}
        ok1, reason1 = evaluate_slow_promotion_gate(base, nll_only)
        self.assertFalse(ok1)
        self.assertEqual(reason1, "REJECTED_NLL_ONLY_NO_TASK_GAIN")

        anchor_drop = {"unseen_key_acc": 0.5, "unseen_val_loss": 2.80, "anchor_acc": 0.75}
        ok2, reason2 = evaluate_slow_promotion_gate(base, anchor_drop)
        self.assertFalse(ok2)
        self.assertEqual(reason2, "REJECTED_ANCHOR_REGRESSION")

        real_gain = {"unseen_key_acc": 0.3333, "unseen_val_loss": 3.10, "anchor_acc": 1.0}
        ok3, reason3 = evaluate_slow_promotion_gate(base, real_gain)
        self.assertTrue(ok3)
        self.assertEqual(reason3, "PROMOTED")


if __name__ == "__main__":
    unittest.main()

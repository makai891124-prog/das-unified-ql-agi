"""Regression tests for the Pauli observable certificate. CPU only."""
import math
import random
import unittest
from fractions import Fraction

from das_ql_agi.quantum_core.quantum_compute import (
    SparsePauliPropagator, ExactStatevectorSim, cross_verify_circuit,
)
from das_ql_agi.quantum_core.pauli_budget import PauliBudget, rotation_factors
from das_ql_agi.runtime.verifiers import verify_quantum_circuit


class PauliTests(unittest.TestCase):
    def test_coherent_accumulation(self):
        for cap, threshold in [(1, 0), (128, .016)]:
            a = math.pi / 200
            v = SparsePauliPropagator(1, cap, threshold).propagate_z_expectation(
                [("RX", (0,), a)] * 100, 0, .025)
            bias = abs(v["expectation_z"] - math.cos(100*a))
            self.assertGreater(bias, .98)
            self.assertLess(v["discarded_l2_mass"], .025)
            self.assertGreater(v["discarded_l2_mass"], .024)
            self.assertEqual(v["discarded_count"], 100)
            self.assertLessEqual(bias, v["expectation_error_bound"])
            lo, hi = v["expectation_interval"]
            self.assertLessEqual(lo, math.cos(100*a))
            self.assertGreaterEqual(hi, math.cos(100*a))
            self.assertLessEqual(hi, 1.)
            self.assertFalse(v["certifies_exact"] or v["within_tolerance"])
            self.assertTrue(v["bqp_cliff_warning"])

    def test_tiny_losses_cannot_be_certified(self):
        for angle in (1e-17, 1e-200, math.ulp(0.0)):
            v = SparsePauliPropagator(1).propagate_z_expectation([("RX",(0,),angle)], 0)
            self.assertGreaterEqual(v["truncation_error_bound"], angle)
            self.assertEqual(v["discarded_count"], 1)
            self.assertTrue(v["within_tolerance"])
            self.assertFalse(v["certifies_exact"])
        b = PauliBudget()
        b.discard(1.)
        for _ in range(256):
            b.discard(2.**-56)
        self.assertGreaterEqual(Fraction(b.discarded_l1_bound), 1 + Fraction(256, 2**56))

    def test_merge_before_prune_and_signs(self):
        # Each Y contribution lies below .6 but together they give 1.
        v = SparsePauliPropagator(1, min_abs_coeff=.6).propagate_z_expectation(
            [("RX",(0,),math.pi/4)]*2, 0)
        self.assertEqual(v["final_pauli_terms"], 1)
        self.assertAlmostEqual(v["kept_l2_mass"], 1.)
        self.assertLessEqual(v["discarded_count"], 1)
        for cap, threshold in [(0,0.), (1,1.01)]:
            v = SparsePauliPropagator(1, cap, threshold).propagate_z_expectation([], 0)
            self.assertEqual(v["discarded_count"], 1)
            self.assertEqual(v["final_pauli_terms"], 0)
            self.assertFalse(v["certifies_exact"])

    def test_differentiate_exact_agreement_and_missing_reference(self):
        v = verify_quantum_circuit(2, [("X",(0,),None), ("CNOT",(0,1),None)], 1)
        self.assertTrue(v.passed and v.metrics["certifies_exact"])
        self.assertEqual(v.metrics["pauli_expectation"], -1.)
        r = cross_verify_circuit(3,[("RX",(0,),.3)])
        self.assertTrue(r.passed)
        self.assertFalse(r.pauli_telemetry["certifies_exact"])
        v = verify_quantum_circuit(19, [("RX",(0,),9e-8)]*10000, max_terms=1)
        self.assertFalse(v.passed or v.metrics["certifies_exact"])
        self.assertEqual(v.sheaf_verdict, "UNVERIFIED_NO_REFERENCE")
        self.assertGreater(abs(v.metrics["pauli_expectation"] - math.cos(.0009)), 1e-7)
        self.assertLess(v.metrics["discarded_l2_mass"],1e-10)
        self.assertEqual(v.metrics["discarded_count"],10000)
        self.assertEqual(len(v.obstructions),2)
        self.assertFalse(cross_verify_circuit(15, []).passed)
        v = verify_quantum_circuit(1, [("RX",(0,),.005)]*2, max_terms=1, tol=.0001)
        self.assertFalse(v.passed or v.metrics["certifies_exact"])
        self.assertTrue(any("budget" in msg for msg in v.obstructions))

    def test_mixed_circuits_against_dense(self):
        rng = random.Random(132)
        for trial in range(40):
            ops = []
            for _ in range(24):
                name = rng.choice(["H","X","S","CZ","CNOT","RX","RZ","RX"])
                q = tuple(rng.sample(range(3), 2 if name in ("CZ","CNOT") else 1))
                ops.append((name, q, rng.uniform(-3,3) if name in ("RX","RZ") else None))
            sv = ExactStatevectorSim(3)
            sv.run_circuit(ops)
            v = SparsePauliPropagator(3, trial%8+1, .03).propagate_z_expectation(ops,trial%3)
            # Dense reference is floating point too.
            self.assertLessEqual(abs(sv.expectation_z(trial%3)-v["expectation_z"]),
                                 v["expectation_error_bound"]+2e-14)

    def test_invalid_and_large_inputs(self):
        for val in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                cross_verify_circuit(1,[("RX",(0,),val)])
            with self.assertRaises(ValueError):
                cross_verify_circuit(1,[],tol=val)
            with self.assertRaises(ValueError):
                SparsePauliPropagator(1,min_abs_coeff=val)
        for gate in (("CNOT",(0,0),None),("CZ",(0,1),None),("RX",(-1,),0.)):
            with self.assertRaises(ValueError):
                cross_verify_circuit(1,[gate])
        self.assertFalse(cross_verify_circuit(1,[("RX",(0,),1e100)]).passed)
        c,s = rotation_factors(0.0)
        self.assertEqual((c,s), ((1.,0.),(0.,0.)))


if __name__ == "__main__":
    unittest.main()

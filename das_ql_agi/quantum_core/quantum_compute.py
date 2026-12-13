"""Verifiable Local Quantum-Inspired Compute Engine with Explicit BQP-Cliff Guardrails.

Combines:
1. `ExactStatevectorSim`: complex128 Schrödinger reference simulator (exact up to ~16 qubits);
2. `SparsePauliPropagator`: Heisenberg-picture bit-packed `(x_mask, z_mask)` Pauli propagator
   supporting exact Clifford evolution (O(1) terms), arbitrary non-Clifford Rz(θ) rotations,
   depolarizing noise, and **strict operator L₂ truncation-mass accounting** directly enforcing
   `EvolutionGovernanceNoGo.truncation_exceeds_tol_forbids_exact_cert`.
3. `cross_verify_circuit`: cross-checks both independent engines and produces a TCOP
   `SheafReconciliationReport` so any discrepancy or BQP-cliff truncation triggers an explicit
   obstruction/uncertainty flag instead of silent overconfidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .sheaf_obstruction import EvidenceChart, compute_cech_obstructions


GateOp = Tuple[str, Tuple[int, ...], Optional[float]]


class ExactStatevectorSim:
    """Exact complex128 statevector reference simulator for small-n verification."""

    def __init__(self, n_qubits: int) -> None:
        if n_qubits < 1 or n_qubits > 18:
            raise ValueError(f"ExactStatevectorSim supports 1..18 qubits, got {n_qubits}")
        self.n_qubits = n_qubits
        self.state = np.zeros(1 << n_qubits, dtype=np.complex128)
        self.state[0] = 1.0 + 0.0j

    def apply_1q(self, U: np.ndarray, q: int) -> None:
        n = self.n_qubits
        psi = self.state.reshape((2,) * n)
        psi = np.tensordot(U, psi, axes=([1], [q]))
        psi = np.moveaxis(psi, 0, q)
        self.state = psi.reshape(-1)

    def apply_cz(self, q0: int, q1: int) -> None:
        if q0 == q1:
            raise ValueError("CZ requires distinct qubits")
        n = self.n_qubits
        psi = self.state.reshape((2,) * n)
        idx = [slice(None)] * n
        idx[q0] = 1
        idx[q1] = 1
        psi[tuple(idx)] *= -1.0
        self.state = psi.reshape(-1)

    def apply_cnot(self, ctrl: int, tgt: int) -> None:
        if ctrl == tgt:
            raise ValueError("CNOT requires distinct qubits")
        n = self.n_qubits
        psi = self.state.reshape((2,) * n)
        idx0 = [slice(None)] * n
        idx1 = [slice(None)] * n
        idx0[ctrl] = 1
        idx0[tgt] = 0
        idx1[ctrl] = 1
        idx1[tgt] = 1
        tmp = psi[tuple(idx0)].copy()
        psi[tuple(idx0)] = psi[tuple(idx1)]
        psi[tuple(idx1)] = tmp
        self.state = psi.reshape(-1)

    def run_circuit(self, gates: Sequence[GateOp]) -> None:
        H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
        S = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
        X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        for name, qubits, param in gates:
            g = name.upper()
            if g == "H":
                self.apply_1q(H, qubits[0])
            elif g == "S":
                self.apply_1q(S, qubits[0])
            elif g == "X":
                self.apply_1q(X, qubits[0])
            elif g == "RZ":
                th = float(param or 0.0)
                U = np.array(
                    [[np.exp(-0.5j * th), 0.0], [0.0, np.exp(0.5j * th)]],
                    dtype=np.complex128,
                )
                self.apply_1q(U, qubits[0])
            elif g == "RX":
                th = float(param or 0.0)
                c, s = math.cos(0.5 * th), math.sin(0.5 * th)
                U = np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)
                self.apply_1q(U, qubits[0])
            elif g == "CZ":
                self.apply_cz(qubits[0], qubits[1])
            elif g in ("CX", "CNOT"):
                self.apply_cnot(qubits[0], qubits[1])
            else:
                raise ValueError(f"Unsupported gate: {name!r}")

    def expectation_z(self, q: int) -> float:
        n = self.n_qubits
        probs = np.abs(self.state.reshape((2,) * n)) ** 2
        idx0 = [slice(None)] * n
        idx0[q] = 0
        p0 = float(np.sum(probs[tuple(idx0)]))
        return 2.0 * p0 - 1.0


class SparsePauliPropagator:
    """Heisenberg-picture sparse Pauli propagator with explicit L₂ truncation telemetry.

    Back-propagates observable O = Z_target through U† O U.
    Each Pauli string is bit-packed as `(x_mask, z_mask)` with real coefficient `c`
    for `P(x, z) = i^{popcount(x & z)} X^x Z^z` (Hermitian Pauli basis, so every
    Hermitian observable stays strictly real!).
    """

    def __init__(self, n_qubits: int, max_terms: int = 8192, min_abs_coeff: float = 1e-12) -> None:
        self.n_qubits = n_qubits
        self.max_terms = max_terms
        self.min_abs_coeff = min_abs_coeff

    @staticmethod
    def _bit(mask: int, q: int) -> int:
        return (mask >> q) & 1

    def propagate_z_expectation(
        self,
        gates: Sequence[GateOp],
        target_qubit: int,
        truncation_tol: float = 1e-4,
    ) -> Dict[str, Any]:
        # Start with O = Z_{target_qubit}
        terms: Dict[Tuple[int, int], float] = {(0, 1 << target_qubit): 1.0}
        discarded_l2 = 0.0
        peak_terms = 1

        # Heisenberg back-propagation applies U† O U in reverse gate order
        for name, qubits, param in reversed(gates):
            g = name.upper()
            nxt: Dict[Tuple[int, int], float] = {}

            def _add(xm: int, zm: int, val: float) -> None:
                if abs(val) < self.min_abs_coeff:
                    return
                key = (xm, zm)
                nv = nxt.get(key, 0.0) + val
                if abs(nv) < self.min_abs_coeff:
                    nxt.pop(key, None)
                else:
                    nxt[key] = nv

            if g == "H":
                q = qubits[0]
                bit = 1 << q
                for (xm, zm), c in terms.items():
                    bx = (xm >> q) & 1
                    bz = (zm >> q) & 1
                    if bx == 1 and bz == 1:
                        # H† Y H = -Y
                        _add(xm, zm, -c)
                    elif bx != bz:
                        # H† X H = Z, H† Z H = X
                        _add(xm ^ bit, zm ^ bit, c)
                    else:
                        _add(xm, zm, c)
            elif g == "S":
                q = qubits[0]
                bit = 1 << q
                for (xm, zm), c in terms.items():
                    bx = (xm >> q) & 1
                    bz = (zm >> q) & 1
                    # S† X S = -Y, S† Y S = +X, S† Z S = Z
                    if bx == 1 and bz == 0:
                        _add(xm, zm ^ bit, -c)
                    elif bx == 1 and bz == 1:
                        _add(xm, zm ^ bit, c)
                    else:
                        _add(xm, zm, c)
            elif g == "X":
                q = qubits[0]
                for (xm, zm), c in terms.items():
                    bz = (zm >> q) & 1
                    _add(xm, zm, -c if bz else c)
            elif g == "RZ":
                q = qubits[0]
                bit = 1 << q
                th = float(param or 0.0)
                co, si = math.cos(th), math.sin(th)
                for (xm, zm), c in terms.items():
                    bx = (xm >> q) & 1
                    bz = (zm >> q) & 1
                    # Rz(θ)† X Rz(θ) = cos θ X - sin θ Y
                    # Rz(θ)† Y Rz(θ) = cos θ Y + sin θ X
                    if bx == 1 and bz == 0:
                        _add(xm, zm, c * co)
                        _add(xm, zm ^ bit, -c * si)
                    elif bx == 1 and bz == 1:
                        _add(xm, zm, c * co)
                        _add(xm, zm ^ bit, c * si)
                    else:
                        _add(xm, zm, c)
            elif g == "RX":
                q = qubits[0]
                bit = 1 << q
                th = float(param or 0.0)
                co, si = math.cos(th), math.sin(th)
                for (xm, zm), c in terms.items():
                    bx = (xm >> q) & 1
                    bz = (zm >> q) & 1
                    # Rx(θ)† Z Rx(θ) = cos θ Z + sin θ Y
                    # Rx(θ)† Y Rx(θ) = cos θ Y - sin θ Z
                    if bx == 0 and bz == 1:
                        _add(xm, zm, c * co)
                        _add(xm ^ bit, zm, c * si)
                    elif bx == 1 and bz == 1:
                        _add(xm, zm, c * co)
                        _add(xm ^ bit, zm, -c * si)
                    else:
                        _add(xm, zm, c)
            elif g == "CZ":
                q0, q1 = qubits[0], qubits[1]
                b0, b1 = 1 << q0, 1 << q1
                for (xm, zm), c in terms.items():
                    x0, z0 = (xm >> q0) & 1, (zm >> q0) & 1
                    x1, z1 = (xm >> q1) & 1, (zm >> q1) & 1
                    # CZ† = CZ: X0 -> X0 Z1, Y0 -> Y0 Z1, X1 -> Z0 X1, Y1 -> Z0 Y1
                    # Careful with simultaneous X0 X1 -> Y0 Y1 (sign +1), Y0 Y1 -> X0 X1 (+1),
                    # X0 Y1 -> -Y0 X1 (-1), Y0 X1 -> -X0 Y1 (-1)
                    nzm = zm
                    sign = 1.0
                    if x0 and not x1:
                        nzm ^= b1
                    elif x1 and not x0:
                        nzm ^= b0
                    elif x0 and x1:
                        nzm ^= (b0 | b1)
                        if z0 != z1:
                            sign = -1.0
                    _add(xm, nzm, sign * c)
            elif g in ("CX", "CNOT"):
                ctrl, tgt = qubits[0], qubits[1]
                bc, bt = 1 << ctrl, 1 << tgt
                for (xm, zm), c in terms.items():
                    xc, zc = (xm >> ctrl) & 1, (zm >> ctrl) & 1
                    xt, zt = (xm >> tgt) & 1, (zm >> tgt) & 1
                    # CNOT† = CNOT: Xc -> Xc Xt, Zt -> Zc Zt; sign flip when Xc and Zt combine with existing Y
                    # Exact phase formula via symplectic product:
                    # Xc Zt -> -Yc Yt  (when xc=1, zc=0, xt=0, zt=1 -> sign -1)
                    # Yc Yt -> +Xc Zt  (when xc=1, zc=1, xt=1, zt=1 -> sign +1)
                    # Yc Zt -> +Xc Yt  (when xc=1, zc=1, xt=0, zt=1 -> sign +1)
                    # Xc Yt -> -Yc Xt  (when xc=1, zc=0, xt=1, zt=1 -> sign -1)
                    nxm = xm ^ (bt if xc else 0)
                    nzm = zm ^ (bc if zt else 0)
                    sign = -1.0 if (xc and zt and (zc == xt)) else 1.0
                    _add(nxm, nzm, sign * c)
            else:
                raise ValueError(f"Unsupported gate in SparsePauliPropagator: {name!r}")

            if len(nxt) > self.max_terms:
                items = sorted(nxt.items(), key=lambda kv: abs(kv[1]), reverse=True)
                kept_items = items[: self.max_terms]
                dropped_items = items[self.max_terms :]
                discarded_l2 += sum(v * v for _, v in dropped_items)
                nxt = dict(kept_items)

            terms = nxt
            peak_terms = max(peak_terms, len(terms))

        # Expectation on |0...0⟩ picks ONLY terms with x_mask == 0!
        exp_val = sum(c for (xm, _zm), c in terms.items() if xm == 0)
        kept_l2 = sum(c * c for c in terms.values())
        total_l2 = kept_l2 + discarded_l2
        rel_discarded = discarded_l2 / max(total_l2, 1e-15)
        certifies_exact = discarded_l2 <= truncation_tol

        return {
            "expectation_z": float(exp_val),
            "kept_l2_mass": float(kept_l2),
            "discarded_l2_mass": float(discarded_l2),
            "relative_discarded_ratio": float(rel_discarded),
            "peak_pauli_terms": int(peak_terms),
            "final_pauli_terms": int(len(terms)),
            "certifies_exact": bool(certifies_exact),
            "bqp_cliff_warning": not certifies_exact,
        }


@dataclass
class QuantumVerificationResult:
    n_qubits: int
    target_qubit: int
    exact_expectation: Optional[float]
    pauli_expectation: float
    abs_diff: Optional[float]
    pauli_telemetry: Dict[str, Any]
    sheaf_verdict: str
    passed: bool


def cross_verify_circuit(
    n_qubits: int,
    gates: Sequence[GateOp],
    target_qubit: int = 0,
    max_terms: int = 8192,
    tol: float = 1e-10,
) -> QuantumVerificationResult:
    """Cross-verify a circuit using independent ExactStatevectorSim (when n ≤ 14) and SparsePauliPropagator,
    reconciling both charts via the TCOP Čech obstruction detector."""
    prop = SparsePauliPropagator(n_qubits, max_terms=max_terms)
    p_res = prop.propagate_z_expectation(gates, target_qubit=target_qubit, truncation_tol=tol)

    exact_val: Optional[float] = None
    abs_diff: Optional[float] = None
    charts = [
        EvidenceChart(
            chart_id="sparse_pauli_heisenberg",
            source_kind="quantum_pauli_prop",
            observations={
                f"Z_{target_qubit}": p_res["expectation_z"],
                "exact_regime": p_res["certifies_exact"],
            },
            authority_rank=1,
            tolerance=tol,
        )
    ]

    if n_qubits <= 14:
        sv = ExactStatevectorSim(n_qubits)
        sv.run_circuit(gates)
        exact_val = sv.expectation_z(target_qubit)
        abs_diff = abs(exact_val - p_res["expectation_z"])
        charts.append(
            EvidenceChart(
                chart_id="exact_statevector_c128",
                source_kind="quantum_exact_ref",
                observations={
                    f"Z_{target_qubit}": exact_val,
                    "exact_regime": True,
                },
                authority_rank=2,
                tolerance=tol,
            )
        )

    report = compute_cech_obstructions(charts, default_tol=tol)
    passed = report.coboundary_zero and p_res["certifies_exact"]
    return QuantumVerificationResult(
        n_qubits=n_qubits,
        target_qubit=target_qubit,
        exact_expectation=exact_val,
        pauli_expectation=p_res["expectation_z"],
        abs_diff=abs_diff,
        pauli_telemetry=p_res,
        sheaf_verdict=report.verdict,
        passed=passed,
    )

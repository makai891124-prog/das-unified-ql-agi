"""Cohomological Sheaf Gluing-Obstruction Engine (TCOP Operational Core).

Directly operationalizes `TwistedPresheafCore.lean` and `UnifiedSpecializations.lean`:
- Computes exact Čech 1-cocycles δ(s_i, s_j) over overlapping multi-source evidence charts
  (e.g., claim vs. recomputation, public test vs. adversarial edge probe, multi-backend sims);
- Detects non-vanishing Z₂-torsor holonomy w₁ = ∏ t_e ∈ {±1};
- Evaluates Abramsky–Brandenburger / Fine CHSH contextuality ceiling & forced signed-quasiprobability
  negativity (including Kirkwood–Dirac / LP minimum negative mass);
- Quantifies non-commutative path holonomy ‖U_a U_b - U_b U_a‖_F for order-sensitive state tracking.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class EvidenceChart:
    """A local observation chart `U_i` mapping observable keys to verified or proposed values."""

    chart_id: str
    source_kind: str  # e.g. "llm_claim", "recomputed_bytes", "public_test", "edge_probe", "qsim_exact"
    observations: Mapping[str, Any]
    authority_rank: int = 0  # Higher rank = higher external verification authority (0=L0 proposal, 2=verifier)
    tolerance: float = 1e-6


@dataclass(frozen=True)
class GluingObstruction:
    """A concrete non-zero Čech 1-cocycle witness `δ(s_i, s_j) ≠ 0` on an overlap key."""

    chart_a: str
    chart_b: str
    overlap_key: str
    value_a: Any
    value_b: Any
    numeric_delta: Optional[float]
    severity: str  # "HARD_CONTRADICTION" | "TOLERANCE_BREACH"
    summary: str


@dataclass
class SheafReconciliationReport:
    """Result of checking Čech descent across all local evidence charts."""

    coboundary_zero: bool
    verdict: str  # "CERTIFIED_GLOBAL_DESCENT" | "OBSTRUCTION_DETECTED"
    charts_checked: int
    overlap_keys_checked: int
    obstructions: List[GluingObstruction] = field(default_factory=list)
    glued_global_section: Optional[Dict[str, Any]] = None
    digest_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coboundary_zero": self.coboundary_zero,
            "verdict": self.verdict,
            "charts_checked": self.charts_checked,
            "overlap_keys_checked": self.overlap_keys_checked,
            "obstructions": [
                {
                    "chart_a": o.chart_a,
                    "chart_b": o.chart_b,
                    "overlap_key": o.overlap_key,
                    "value_a": o.value_a,
                    "value_b": o.value_b,
                    "numeric_delta": o.numeric_delta,
                    "severity": o.severity,
                    "summary": o.summary,
                }
                for o in self.obstructions
            ],
            "glued_global_section": self.glued_global_section,
            "digest_sha256": self.digest_sha256,
        }


def _is_real_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _values_agree(a: Any, b: Any, tol: float) -> Tuple[bool, Optional[float]]:
    if _is_real_number(a) and _is_real_number(b):
        diff = abs(float(a) - float(b))
        return (diff <= tol), diff
    return (a == b), None


def compute_cech_obstructions(
    charts: Sequence[EvidenceChart],
    default_tol: float = 1e-6,
) -> SheafReconciliationReport:
    """Evaluate exact Čech 0-cocycle gluing across all pairwise chart overlaps.

    Directly mirrors `TwistedPresheafCore.obstruction_forbids_global_lift`:
    - If ANY overlap disagrees beyond tolerance, `coboundary_zero = False`,
      `verdict = "OBSTRUCTION_DETECTED"`, and `glued_global_section = None`.
    - Only when ALL overlaps agree (`δ = 0`) does exact descent construct a certified global section.
    """
    obstructions: List[GluingObstruction] = []
    overlap_count = 0

    for idx_i in range(len(charts)):
        ci = charts[idx_i]
        for idx_j in range(idx_i + 1, len(charts)):
            cj = charts[idx_j]
            shared_keys = sorted(set(ci.observations.keys()) & set(cj.observations.keys()))
            for k in shared_keys:
                overlap_count += 1
                tol = max(default_tol, ci.tolerance, cj.tolerance)
                va, vb = ci.observations[k], cj.observations[k]
                ok, delta = _values_agree(va, vb, tol)
                if not ok:
                    sev = "TOLERANCE_BREACH" if delta is not None else "HARD_CONTRADICTION"
                    obstructions.append(
                        GluingObstruction(
                            chart_a=ci.chart_id,
                            chart_b=cj.chart_id,
                            overlap_key=k,
                            value_a=va,
                            value_b=vb,
                            numeric_delta=delta,
                            severity=sev,
                            summary=(
                                f"Čech δ≠0 on '{k}': {ci.chart_id}({ci.source_kind})={va!r} "
                                f"vs {cj.chart_id}({cj.source_kind})={vb!r}"
                            ),
                        )
                    )

    if obstructions:
        glued = None
        verdict = "OBSTRUCTION_DETECTED"
        cob_zero = False
    else:
        glued = {}
        # Deterministic preference for highest authority_rank when floats agree within tol
        ordered = sorted(charts, key=lambda c: (c.authority_rank, c.chart_id))
        for c in ordered:
            for k, v in c.observations.items():
                glued[k] = v
        verdict = "CERTIFIED_GLOBAL_DESCENT"
        cob_zero = True

    payload = json.dumps(
        {
            "coboundary_zero": cob_zero,
            "verdict": verdict,
            "charts": [c.chart_id for c in charts],
            "obstructions": [o.summary for o in obstructions],
            "glued": glued,
        },
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()

    return SheafReconciliationReport(
        coboundary_zero=cob_zero,
        verdict=verdict,
        charts_checked=len(charts),
        overlap_keys_checked=overlap_count,
        obstructions=obstructions,
        glued_global_section=glued,
        digest_sha256=digest,
    )


def compute_z2_torsor_holonomy(transitions: Sequence[int]) -> Dict[str, Any]:
    """Compute exact Z₂-torsor holonomy w₁ = ∏ t_e ∈ {±1} and global section existence."""
    if not transitions:
        raise ValueError("transitions must be non-empty")
    w1 = 1
    for t in transitions:
        if t not in (-1, 1):
            raise ValueError(f"Transition sign must be ±1, got {t!r}")
        w1 *= int(t)
    return {
        "transitions": list(transitions),
        "holonomy_w1": w1,
        "has_global_section": (w1 == 1),
        "double_cover_w1": w1 * w1,
        "double_cover_trivializes": (w1 * w1 == 1),
    }


def compute_chsh_and_negativity(
    correlators: Tuple[float, float, float, float],
) -> Dict[str, Any]:
    """Compute CHSH value S = E(0,0) + E(0,1) + E(1,0) - E(1,1) and exact signed-section negativity bound.

    By Fine's theorem / Abramsky–Brandenburger sheaf contextuality:
    If |S| > 2, NO nonnegative global joint probability distribution exists.
    For any normalized signed quasiprobability q with ∑ q = 1 and |S(q)| = |S| > 2,
    since every deterministic vertex has |chsh| = 2, the total negative mass
    N_neg = ∑_{q<0} |q| MUST satisfy:
        |S| ≤ 2 (1 + 2 N_neg)  ==>  N_neg ≥ (|S| - 2) / 4.
    """
    e00, e01, e10, e11 = [float(x) for x in correlators]
    s_val = e00 + e01 + e10 - e11
    abs_s = abs(s_val)
    classical_bound = 2.0
    tsirelson_bound = 2.0 * math.sqrt(2.0)
    violates_classical = abs_s > classical_bound + 1e-12
    min_negative_mass = max(0.0, (abs_s - 2.0) / 4.0)
    return {
        "correlators": {"E00": e00, "E01": e01, "E10": e10, "E11": e11},
        "chsh_S": s_val,
        "abs_S": abs_s,
        "classical_bound": classical_bound,
        "tsirelson_bound": tsirelson_bound,
        "violates_classical_kolmogorov": violates_classical,
        "within_tsirelson": abs_s <= tsirelson_bound + 1e-9,
        "forced_min_negative_quasiprob_mass": min_negative_mass,
    }


def compute_noncommutative_holonomy(op_a: np.ndarray, op_b: np.ndarray) -> Dict[str, Any]:
    """Measure exact order-sensitivity (commutator holonomy ‖AB - BA‖_F) of two state operators."""
    a = np.asarray(op_a, dtype=np.float64)
    b = np.asarray(op_b, dtype=np.float64)
    ab = a @ b
    ba = b @ a
    comm = ab - ba
    frob = float(np.linalg.norm(comm, ord="fro"))
    rel = frob / max(1e-12, float(np.linalg.norm(ab, ord="fro") + np.linalg.norm(ba, ord="fro")) * 0.5)
    return {
        "commutator_frobenius": frob,
        "relative_holonomy": rel,
        "order_separating": frob > 1e-9,
    }

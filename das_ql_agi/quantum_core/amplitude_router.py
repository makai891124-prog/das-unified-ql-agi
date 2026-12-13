"""Quantum-Inspired Hadamard-Test Amplitude-Interference & Walsh-Fourier Candidate Router (+ Classical Baseline).

Operationalizes Level k = 0 (Walsh-Hadamard spectral feature decomposition from `TwistedPresheafCore.lean`)
coupled with quantum Hadamard-test interferometry:
- Encodes discrete binary task-signature features `x ∈ {0,1}^n` into orthonormal low-degree
  Walsh-Fourier characters `φ(x) = { χ_S(x) / √D : |S| ≤ max_degree }` (capturing constants,
  single-bit effects, and pairwise XOR interactions while generalizing across unseen bitstrings);
- Scores each candidate arm via the **Hadamard-test interference probability**:
      P_Hadamard(arm | x) = (1 + Re⟨ψ_arm, φ(x)⟩) / 2
  where constructive phase alignment (+1) boosts probability toward 1 and destructive phase
  alignment (-1) suppresses probability toward 0 (unlike naive |⟨ψ, φ⟩|², which is sign-blind!);
- Updates `ψ_arm` via exact interference residual rotation along `φ(x)`;
- Includes a clean `ClassicalUCBRouter` baseline under identical observation budgets so every
  benchmark honestly reports head-to-head empirical performance!
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class CandidateArm:
    arm_id: str
    description: str
    pulls: int = 0
    successes: int = 0
    total_reward: float = 0.0


class WalshFeatureMap:
    """Boolean Walsh-Hadamard character feature map up to degree `max_degree` on `n_bits`."""

    def __init__(self, n_bits: int = 4, max_degree: int = 2) -> None:
        if n_bits < 1 or n_bits > 8:
            raise ValueError("n_bits must be in 1..8")
        self.n_bits = n_bits
        self.max_degree = min(max_degree, n_bits)
        self.subsets: List[Tuple[int, ...]] = []
        for deg in range(self.max_degree + 1):
            for comb in itertools.combinations(range(n_bits), deg):
                self.subsets.append(comb)
        self.dim = len(self.subsets)

    def encode(self, bits: Sequence[int]) -> np.ndarray:
        """Map binary vector `bits` to normalized Walsh character vector φ(x) ∈ R^D (‖φ(x)‖₂ = 1)."""
        if len(bits) != self.n_bits:
            raise ValueError(f"Expected {self.n_bits} bits, got {len(bits)}")
        b_int = [int(b) for b in bits]
        for b in b_int:
            if b not in (0, 1):
                raise ValueError(f"Feature bit must be 0 or 1, got {b!r}")
        feats = np.empty(self.dim, dtype=np.float64)
        for idx, sub in enumerate(self.subsets):
            parity = 0
            for pos in sub:
                parity ^= b_int[pos]
            feats[idx] = -1.0 if parity else 1.0
        return feats / math.sqrt(self.dim)


class AmplitudeInterferenceRouter:
    """Quantum-inspired Hadamard-test amplitude router over low-degree Walsh-Fourier feature space."""

    def __init__(
        self,
        arm_ids: Sequence[str],
        n_bits: int = 4,
        max_degree: int = 2,
        lr: float = 0.5,
        explore_weight: float = 0.18,
    ) -> None:
        self.wmap = WalshFeatureMap(n_bits=n_bits, max_degree=max_degree)
        self.lr = lr
        self.explore_weight = explore_weight
        self.arms: Dict[str, CandidateArm] = {a: CandidateArm(a, a) for a in arm_ids}
        d = self.wmap.dim
        # Start in neutral zero-phase superposition (P_Hadamard = 0.5 for every arm)
        self.amplitudes: Dict[str, np.ndarray] = {
            a: np.zeros(d, dtype=np.complex128) for a in arm_ids
        }
        self.total_pulls = 0

    def hadamard_prob(self, arm_id: str, feature_bits: Sequence[int]) -> float:
        phi = self.wmap.encode(feature_bits).astype(np.complex128)
        psi = self.amplitudes[arm_id]
        # Hadamard-test interference readout: P(0) = (1 + Re⟨ψ, φ⟩) / 2
        re_inner = float(np.real(np.vdot(psi, phi)))
        re_clamped = max(-1.0, min(1.0, re_inner))
        return 0.5 * (1.0 + re_clamped)

    def score_arm(self, arm_id: str, feature_bits: Sequence[int]) -> float:
        p_had = self.hadamard_prob(arm_id, feature_bits)
        arm = self.arms[arm_id]
        bonus = self.explore_weight * math.sqrt(math.log(self.total_pulls + 2.0) / (arm.pulls + 1.0))
        return p_had + bonus

    def select(self, feature_bits: Sequence[int]) -> str:
        return max(self.arms.keys(), key=lambda a: (self.score_arm(a, feature_bits), a))

    def update(self, arm_id: str, feature_bits: Sequence[int], reward: float) -> None:
        """Apply constructive (+1) or destructive (-1) Hadamard-test phase update along φ(x)."""
        arm = self.arms[arm_id]
        arm.pulls += 1
        arm.total_reward += float(reward)
        if reward > 0.5:
            arm.successes += 1
        self.total_pulls += 1

        phi = self.wmap.encode(feature_bits).astype(np.complex128)
        psi = self.amplitudes[arm_id]
        target = 2.0 * float(reward) - 1.0  # in [-1, +1]
        pred = float(np.real(np.vdot(psi, phi)))
        err = target - pred
        # Update along φ(x) with small orthogonal phase memory for stability
        psi_new = psi + self.lr * complex(err, 0.05 * err) * phi
        # Soft norm cap preserving bounded Bloch-sphere interference radius
        norm = float(np.linalg.norm(psi_new))
        max_radius = math.sqrt(self.wmap.dim)
        if norm > max_radius:
            psi_new = psi_new * (max_radius / norm)
        self.amplitudes[arm_id] = psi_new


class ClassicalUCBRouter:
    """Standard non-contextual UCB1 classical router baseline for honest A/B comparison."""

    def __init__(self, arm_ids: Sequence[str], c: float = 0.7) -> None:
        self.c = c
        self.arms: Dict[str, CandidateArm] = {a: CandidateArm(a, a) for a in arm_ids}
        self.total_pulls = 0

    def score_arm(self, arm_id: str, feature_bits: Sequence[int] = ()) -> float:
        arm = self.arms[arm_id]
        if arm.pulls == 0:
            return 1e9
        mean_r = arm.total_reward / arm.pulls
        return mean_r + self.c * math.sqrt(math.log(self.total_pulls + 1.0) / arm.pulls)

    def select(self, feature_bits: Sequence[int] = ()) -> str:
        return max(self.arms.keys(), key=lambda a: (self.score_arm(a, feature_bits), a))

    def update(self, arm_id: str, feature_bits: Sequence[int], reward: float) -> None:
        arm = self.arms[arm_id]
        arm.pulls += 1
        arm.total_reward += float(reward)
        if reward > 0.5:
            arm.successes += 1
        self.total_pulls += 1

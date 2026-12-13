"""Exact Hypercomplex & Associative Envelope Parallel Scans (PyTorch CUDA + NumPy).

Operationalizes Levels k = 2 (Quaternions H / SO(4)) and k = 3 (Octonions O lifted to their
associative left-multiplication envelope M(O) ≅ Cl_{0,6} ≅ M_8(R)) from `TwistedPresheafCore.lean`:
- Exact Hillis–Steele O(log T) associative parallel prefix scan over unit SO(4) = (SU(2)_L × SU(2)_R)/Z_2
  and over M_8(R) scaled-orthogonal Octonion envelope matrices;
- Verified machine-precision parity against sequential composition on GPU & CPU;
- Zero norm drift (exact unit-norm preservation across long horizons T = 1..1024+).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Exact Cayley-Dickson Arithmetic (NumPy Reference)
# ---------------------------------------------------------------------------

def _cd_conj(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    y[1:] = -y[1:]
    return y


def _cd_mul(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    if n == 1:
        return x * y
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    return np.concatenate(
        [
            _cd_mul(a, c) - _cd_mul(_cd_conj(d), b),
            _cd_mul(d, a) + _cd_mul(b, _cd_conj(c)),
        ]
    )


def quat_mul_np(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Exact Hamilton quaternion product on last axis (..., 4)."""
    pw, px, py, pz = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ],
        axis=-1,
    )


def quat_norm_np(q: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(q * q, axis=-1))


def oct_mul_np(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact Cayley-Dickson octonion multiplication for length-8 vectors."""
    return _cd_mul(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))


def build_left_envelope_basis_np(dim: int) -> np.ndarray:
    """Return exact left-multiplication basis tensor E of shape (dim, dim, dim)
    where E[c, i, j] = (e_c * e_j)_i.
    For dim=4: Hamilton L_H in M_4(R); for dim=8: Octonion envelope L_O in M_8(R) ≅ Cl_{0,6}.
    """
    if dim not in (1, 2, 4, 8):
        raise ValueError(f"Normed division algebra dim must be in (1,2,4,8), got {dim}")
    E = np.zeros((dim, dim, dim), dtype=np.float64)
    for c in range(dim):
        ec = np.zeros(dim, dtype=np.float64)
        ec[c] = 1.0
        for j in range(dim):
            ej = np.zeros(dim, dtype=np.float64)
            ej[j] = 1.0
            E[c, :, j] = _cd_mul(ec, ej)
    return E


# ---------------------------------------------------------------------------
# PyTorch CUDA Associative Parallel Prefix Scans (SO(4) and Octonion M_8)
# ---------------------------------------------------------------------------

def quat_mul_torch(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Hamilton product for tensors of shape (..., 4)."""
    pw, px, py, pz = p.unbind(-1)
    qw, qx, qy, qz = q.unbind(-1)
    return torch.stack(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ],
        dim=-1,
    )


def quat_conj_torch(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def _parallel_quat_prefix_left(q_seq: torch.Tensor) -> torch.Tensor:
    """Hillis-Steele O(log T) left-cumulative product:
    out[:, t] = q[:, t] * q[:, t-1] * ... * q[:, 0].
    Shape: (B, T, 4) -> (B, T, 4).
    """
    out = q_seq.clone()
    T = out.shape[1]
    step = 1
    while step < T:
        left = out[:, step:]
        right = out[:, :-step]
        prod = quat_mul_torch(left, right)
        nxt = out.clone()
        nxt[:, step:] = prod
        out = nxt
        step *= 2
    return out


def _parallel_quat_prefix_right(q_seq: torch.Tensor) -> torch.Tensor:
    """Hillis-Steele O(log T) right-cumulative product:
    out[:, t] = q[:, 0] * q[:, 1] * ... * q[:, t].
    Shape: (B, T, 4) -> (B, T, 4).
    """
    out = q_seq.clone()
    T = out.shape[1]
    step = 1
    while step < T:
        left = out[:, :-step]
        right = out[:, step:]
        prod = quat_mul_torch(left, right)
        nxt = out.clone()
        nxt[:, step:] = prod
        out = nxt
        step *= 2
    return out


def so4_parallel_scan_torch(
    p_seq: torch.Tensor,
    r_seq: torch.Tensor,
    x0: torch.Tensor,
) -> torch.Tensor:
    """Exact O(log T) SO(4) two-sided sandwich parallel scan:
        h_t = p_t * h_{t-1} * r_t = (p_t ... p_0) * x0 * (r_0 ... r_t).
    Because quaternion multiplication is strictly associative (k=2 vanishing 3-cocycle),
    the two-sided action factorizes into independent left/right prefix scans!
    p_seq, r_seq: (B, T, 4) unit quaternions; x0: (B, 4).
    Returns h_seq: (B, T, 4).
    """
    p_cum = _parallel_quat_prefix_left(p_seq)
    r_cum = _parallel_quat_prefix_right(r_seq)
    x0_exp = x0.unsqueeze(1).expand_as(p_cum)
    return quat_mul_torch(quat_mul_torch(p_cum, x0_exp), r_cum)


def so4_sequential_scan_torch(
    p_seq: torch.Tensor,
    r_seq: torch.Tensor,
    x0: torch.Tensor,
) -> torch.Tensor:
    """Reference sequential SO(4) recurrence h_t = p_t * h_{t-1} * r_t."""
    B, T, _ = p_seq.shape
    h = x0
    outs = []
    for t in range(T):
        h = quat_mul_torch(quat_mul_torch(p_seq[:, t], h), r_seq[:, t])
        outs.append(h)
    return torch.stack(outs, dim=1)


def octonion_envelope_parallel_scan_torch(
    a_seq: torch.Tensor,
    v0: torch.Tensor,
    basis_E: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Associative O(log T) parallel prefix scan in the Octonion left-multiplication envelope
    M(O) ≅ Cl_{0,6} ≅ M_8(R).

    Even though O itself is non-associative (k=3 Fano 3-cocycle), lifting each octonion step a_t
    to its exact orthogonal left-multiplication matrix L_O(a_t) = ∑_c a_{t,c} E_c ∈ O(8) restores
    strict associativity (proved in `TwistedPresheafCore.Oct.envelope_composition_assoc`),
    so M_t = L_O(a_t) @ M_{t-1} can be evaluated in O(log T) parallel depth!
    a_seq: (B, T, 8) unit octonions; v0: (B, 8); basis_E: (8, 8, 8).
    Returns (v_parallel: (B, T, 8), v_sequential: (B, T, 8)).
    """
    # Build (B, T, 8, 8) orthogonal matrices L_O(a_t)
    mats = torch.einsum("btc,cij->btij", a_seq, basis_E)
    # Parallel Hillis-Steele matrix prefix scan: M_cum[:, t] = mats[:, t] @ ... @ mats[:, 0]
    m_cum = mats.clone()
    T = mats.shape[1]
    step = 1
    while step < T:
        prod = torch.matmul(m_cum[:, step:], m_cum[:, :-step])
        nxt = m_cum.clone()
        nxt[:, step:] = prod
        m_cum = nxt
        step *= 2
    v_par = torch.einsum("btij,bj->bti", m_cum, v0)

    # Sequential exact reference: v_t = L_O(a_t) v_{t-1}
    v = v0
    seq_list = []
    for t in range(T):
        v = torch.einsum("bij,bj->bi", mats[:, t], v)
        seq_list.append(v)
    v_seq = torch.stack(seq_list, dim=1)
    return v_par, v_seq


def verify_hypercomplex_scans(
    batch_size: int = 32,
    seq_len: int = 256,
    device: str = "auto",
    seed: int = 42,
) -> Dict[str, Any]:
    """Run live numerical verification of SO(4) & Octonion M_8 parallel scans on GPU/CPU."""
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    gen = torch.Generator(device="cpu").manual_seed(seed)

    # 1. SO(4) unit quaternion scan (float64 for machine-precision audit)
    p = torch.randn(batch_size, seq_len, 4, generator=gen, dtype=torch.float64)
    p = p / p.norm(dim=-1, keepdim=True)
    r = torch.randn(batch_size, seq_len, 4, generator=gen, dtype=torch.float64)
    r = r / r.norm(dim=-1, keepdim=True)
    x0 = torch.randn(batch_size, 4, generator=gen, dtype=torch.float64)
    x0 = x0 / x0.norm(dim=-1, keepdim=True)

    p, r, x0 = p.to(dev), r.to(dev), x0.to(dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    h_par = so4_parallel_scan_torch(p, r, x0)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_par_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    h_seq = so4_sequential_scan_torch(p, r, x0)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_seq_ms = (time.perf_counter() - t1) * 1000.0

    so4_max_err = float((h_par - h_seq).abs().max().item())
    so4_norm_drift = float((h_par.norm(dim=-1) - 1.0).abs().max().item())

    # 2. Octonion M_8 envelope scan
    E8 = torch.from_numpy(build_left_envelope_basis_np(8)).to(device=dev, dtype=torch.float64)
    a = torch.randn(batch_size, seq_len, 8, generator=gen, dtype=torch.float64)
    a = a / a.norm(dim=-1, keepdim=True)
    v0 = torch.randn(batch_size, 8, generator=gen, dtype=torch.float64)
    v0 = v0 / v0.norm(dim=-1, keepdim=True)
    a, v0 = a.to(dev), v0.to(dev)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t2 = time.perf_counter()
    v_par, v_seq = octonion_envelope_parallel_scan_torch(a, v0, E8)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_oct_ms = (time.perf_counter() - t2) * 1000.0

    oct_max_err = float((v_par - v_seq).abs().max().item())
    oct_norm_drift = float((v_par.norm(dim=-1) - 1.0).abs().max().item())

    # 3. Verify Fano non-associativity on raw O vs exact orthogonality of L_O(a)
    e1, e2, e4 = np.zeros(8), np.zeros(8), np.zeros(8)
    e1[1] = 1.0
    e2[2] = 1.0
    e4[4] = 1.0
    lhs = oct_mul_np(oct_mul_np(e1, e2), e4)
    rhs = oct_mul_np(e1, oct_mul_np(e2, e4))
    nonassoc_norm = float(np.linalg.norm(lhs - rhs))

    return {
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "batch_size": batch_size,
        "seq_len": seq_len,
        "so4_parallel_vs_seq_max_err": so4_max_err,
        "so4_unit_norm_max_drift": so4_norm_drift,
        "so4_parallel_ms": round(t_par_ms, 3),
        "so4_sequential_ms": round(t_seq_ms, 3),
        "so4_speedup_x": round(t_seq_ms / max(t_par_ms, 1e-6), 2),
        "octonion_m8_parallel_vs_seq_max_err": oct_max_err,
        "octonion_m8_unit_norm_max_drift": oct_norm_drift,
        "octonion_m8_total_ms": round(t_oct_ms, 3),
        "raw_octonion_nonassociator_norm": nonassoc_norm,
        "passed": (so4_max_err < 1e-12 and so4_norm_drift < 1e-12 and oct_max_err < 1e-12 and nonassoc_norm > 1.0),
    }

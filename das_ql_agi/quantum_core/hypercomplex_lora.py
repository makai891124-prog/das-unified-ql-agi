"""Zero-Dependency Hypercomplex PHM-LoRA Engine (R-LoRA / H-LoRA 4× / O-LoRA 8×).

Directly operationalizes the Lean 4 verified left-multiplication envelopes from `TwistedPresheafCore.lean`:
- `alg_dim = 1` (`R-LoRA`): Standard dense real LoRA baseline (1× parameters);
- `alg_dim = 4` (`H-LoRA`): Hamilton Quaternion Kronecker LoRA via `L_H(q) ∈ M_4(ℝ)` (exact 4× compression);
- `alg_dim = 8` (`O-LoRA`): Octonion Multiplication-Envelope LoRA via `L_O(a) ∈ M_8(ℝ) ≅ Cl_{0,6}`
  (exact 8× compression with exact scaled orthogonality `L_O(a)ᵀ L_O(a) = N(a) I_8`).

Includes cryptographic state hashing (`lora_state_sha256`), exact deep snapshots, and
exact zero-delta rollback (`restore_lora_state`, `max_lora_delta`).
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hypercomplex_scan import build_left_envelope_basis_np


class HypercomplexLoRALinear(nn.Module):
    """Wraps a frozen linear layer (including 4-bit bitsandbytes Linear4bit) with an R/H/O-LoRA adapter."""

    def __init__(
        self,
        base_layer: nn.Module,
        rank: int = 16,
        alg_dim: int = 4,
        alpha: float = 32.0,
        basis_E: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.rank = int(rank)
        self.alg_dim = int(alg_dim)
        self.scale = float(alpha) / float(rank)

        if self.alg_dim not in (1, 4, 8):
            raise ValueError(f"alg_dim must be 1 (R), 4 (H), or 8 (O), got {alg_dim}")
        if self.in_features % self.alg_dim != 0 or self.out_features % self.alg_dim != 0 or self.rank % self.alg_dim != 0:
            raise ValueError(
                f"Dimensions (in={self.in_features}, out={self.out_features}, rank={self.rank}) "
                f"must be divisible by alg_dim={self.alg_dim}"
            )

        try:
            dev = next(base_layer.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

        if self.alg_dim == 1:
            self.A = nn.Parameter(torch.empty(self.rank, self.in_features, device=dev, dtype=dtype))
            self.B = nn.Parameter(torch.zeros(self.out_features, self.rank, device=dev, dtype=dtype))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.register_buffer("basis_E", None)
        else:
            d = self.alg_dim
            if basis_E is None:
                basis_E = torch.from_numpy(build_left_envelope_basis_np(d))
            r_b = self.rank // d
            in_b = self.in_features // d
            out_b = self.out_features // d
            self.A = nn.Parameter(torch.empty(r_b, in_b, d, device=dev, dtype=dtype))
            self.B = nn.Parameter(torch.zeros(out_b, r_b, d, device=dev, dtype=dtype))
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.A, -bound, bound)
            self.register_buffer("basis_E", basis_E.to(device=dev, dtype=dtype))

    def trainable_param_count(self) -> int:
        return int(self.A.numel() + self.B.numel())

    def dense_equivalent_param_count(self) -> int:
        return int(self.rank * self.in_features + self.out_features * self.rank)

    def _materialize_weight(self, params: torch.Tensor) -> torch.Tensor:
        # params: (out_b, in_b, d), basis_E: (d, d, d) -> W: (out_b * d, in_b * d)
        d = self.alg_dim
        out_b, in_b, _ = params.shape
        blocks = torch.einsum("oid,djk->ojik", params, self.basis_E)
        return blocks.reshape(out_b * d, in_b * d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        x_cast = x.to(dtype=self.A.dtype)
        if self.alg_dim == 1:
            h = F.linear(x_cast, self.A)
            delta = F.linear(h, self.B) * self.scale
        else:
            wA = self._materialize_weight(self.A)
            wB = self._materialize_weight(self.B)
            h = F.linear(x_cast, wA)
            delta = F.linear(h, wB) * self.scale
        return base_out + delta.to(dtype=base_out.dtype)


def inject_hypercomplex_lora(
    model: nn.Module,
    target_module_names: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    rank: int = 16,
    alg_dim: int = 4,
    alpha: float = 32.0,
) -> Dict[str, int]:
    """Freeze base parameters and inject HypercomplexLoRALinear into matching submodules."""
    for p in model.parameters():
        p.requires_grad = False

    target_set = set(target_module_names)
    basis_E = torch.from_numpy(build_left_envelope_basis_np(alg_dim)) if alg_dim > 1 else None

    wrapped = 0
    trainable = 0
    dense_equiv = 0

    for parent_name, parent_mod in list(model.named_modules()):
        for child_name, child_mod in list(parent_mod.named_children()):
            if child_name in target_set and hasattr(child_mod, "in_features") and hasattr(child_mod, "out_features"):
                if isinstance(child_mod, HypercomplexLoRALinear):
                    continue
                if (
                    child_mod.in_features % alg_dim == 0
                    and child_mod.out_features % alg_dim == 0
                    and rank % alg_dim == 0
                ):
                    adapter = HypercomplexLoRALinear(
                        child_mod, rank=rank, alg_dim=alg_dim, alpha=alpha, basis_E=basis_E
                    )
                    setattr(parent_mod, child_name, adapter)
                    wrapped += 1
                    trainable += adapter.trainable_param_count()
                    dense_equiv += adapter.dense_equivalent_param_count()

    return {
        "wrapped_layers": wrapped,
        "trainable_params": trainable,
        "dense_equiv_params": dense_equiv,
        "compression_ratio": round(dense_equiv / max(trainable, 1), 3),
    }


def snapshot_lora_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Create an exact detached CPU clone of all trainable HypercomplexLoRA weights."""
    snap: Dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, HypercomplexLoRALinear):
            snap[f"{name}.A"] = mod.A.detach().cpu().clone()
            snap[f"{name}.B"] = mod.B.detach().cpu().clone()
    return snap


def restore_lora_state(model: nn.Module, snapshot: Dict[str, torch.Tensor]) -> None:
    """Restore an exact HypercomplexLoRA snapshot in-place (zero-delta rollback)."""
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, HypercomplexLoRALinear):
                mod.A.copy_(snapshot[f"{name}.A"].to(device=mod.A.device, dtype=mod.A.dtype))
                mod.B.copy_(snapshot[f"{name}.B"].to(device=mod.B.device, dtype=mod.B.dtype))


def lora_state_sha256(snapshot: Dict[str, torch.Tensor]) -> str:
    """Compute deterministic SHA-256 cryptographic digest of a LoRA snapshot."""
    h = hashlib.sha256()
    for k in sorted(snapshot.keys()):
        t = snapshot[k].detach().cpu().contiguous().to(torch.float32)
        h.update(k.encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def max_lora_delta(snap_a: Dict[str, torch.Tensor], snap_b: Dict[str, torch.Tensor]) -> float:
    """Compute exact L_∞ difference between two LoRA snapshots (0.0 iff byte-exact rollback)."""
    if set(snap_a.keys()) != set(snap_b.keys()):
        raise ValueError("Snapshot keys mismatch")
    mx = 0.0
    for k in snap_a:
        diff = (snap_a[k].float() - snap_b[k].float()).abs().max().item()
        if diff > mx:
            mx = float(diff)
    return mx

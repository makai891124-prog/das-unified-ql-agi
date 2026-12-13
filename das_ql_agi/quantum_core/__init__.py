"""Quantum-inspired algebraic, cohomological sheaf, and hypercomplex engines."""

from .sheaf_obstruction import (
    EvidenceChart,
    GluingObstruction,
    SheafReconciliationReport,
    compute_cech_obstructions,
    compute_z2_torsor_holonomy,
    compute_chsh_and_negativity,
    compute_noncommutative_holonomy,
)
from .hypercomplex_scan import (
    quat_mul_np,
    quat_norm_np,
    oct_mul_np,
    build_left_envelope_basis_np,
    so4_parallel_scan_torch,
    so4_sequential_scan_torch,
    octonion_envelope_parallel_scan_torch,
    verify_hypercomplex_scans,
)
from .quantum_compute import (
    ExactStatevectorSim,
    SparsePauliPropagator,
    QuantumVerificationResult,
    cross_verify_circuit,
)
from .amplitude_router import (
    WalshFeatureMap,
    AmplitudeInterferenceRouter,
    ClassicalUCBRouter,
    CandidateArm,
)
from .hypercomplex_lora import (
    HypercomplexLoRALinear,
    inject_hypercomplex_lora,
    snapshot_lora_state,
    restore_lora_state,
    lora_state_sha256,
    max_lora_delta,
)

__all__ = [
    "EvidenceChart",
    "GluingObstruction",
    "SheafReconciliationReport",
    "compute_cech_obstructions",
    "compute_z2_torsor_holonomy",
    "compute_chsh_and_negativity",
    "compute_noncommutative_holonomy",
    "quat_mul_np",
    "quat_norm_np",
    "oct_mul_np",
    "build_left_envelope_basis_np",
    "so4_parallel_scan_torch",
    "so4_sequential_scan_torch",
    "octonion_envelope_parallel_scan_torch",
    "verify_hypercomplex_scans",
    "ExactStatevectorSim",
    "SparsePauliPropagator",
    "QuantumVerificationResult",
    "cross_verify_circuit",
    "WalshFeatureMap",
    "AmplitudeInterferenceRouter",
    "ClassicalUCBRouter",
    "CandidateArm",
    "HypercomplexLoRALinear",
    "inject_hypercomplex_lora",
    "snapshot_lora_state",
    "restore_lora_state",
    "lora_state_sha256",
    "max_lora_delta",
]

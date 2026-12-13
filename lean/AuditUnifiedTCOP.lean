import TwistedPresheafCore
import UnifiedSpecializations
import EvolutionGovernanceNoGo

/-!
# AuditUnifiedTCOP.lean

Independent axiom & zero-`sorry` audit entrypoint for the Unified TCOP Lean 4.36.0 library.
Run:
  lake build
  lake env leanchecker --fresh AuditUnifiedTCOP
-/

#print axioms DAS.TCOP.global_lift_implies_coboundary_zero
#print axioms DAS.TCOP.obstruction_forbids_global_lift
#print axioms DAS.TCOP.holonomy_gauge_invariant
#print axioms DAS.TCOP.torsor_global_section_iff_holonomy_one
#print axioms DAS.TCOP.walsh_orthogonality
#print axioms DAS.TCOP.walsh_inversion
#print axioms DAS.TCOP.Quat.mul_assoc
#print axioms DAS.TCOP.Quat.noncommutative
#print axioms DAS.TCOP.Quat.normSq_mul
#print axioms DAS.TCOP.Quat.so4_sandwich_normSq
#print axioms DAS.TCOP.Quat.left_envelope_scaled_orthogonal
#print axioms DAS.TCOP.Oct.nonassociative
#print axioms DAS.TCOP.Oct.normSq_mul
#print axioms DAS.TCOP.Oct.left_alternative
#print axioms DAS.TCOP.Oct.left_envelope_scaled_orthogonal
#print axioms DAS.TCOP.Oct.envelope_composition_assoc
#print axioms DAS.TCOP.Sed.sedenion_zero_divisor_obstruction

#print axioms DAS.TCOP.Specializations.mobius_no_global_section
#print axioms DAS.TCOP.Specializations.double_cover_always_trivializes
#print axioms DAS.TCOP.Specializations.discrete_stokes_2plaquette
#print axioms DAS.TCOP.Specializations.forcing_monotonic
#print axioms DAS.TCOP.Specializations.forcing_twist_independent_of_local_charts
#print axioms DAS.TCOP.Specializations.classical_global_section_chsh_bound
#print axioms DAS.TCOP.Specializations.negativity_forced_by_chsh_violation
#print axioms DAS.TCOP.Specializations.signed_witness_exceeds_classical_with_positive_marginals
#print axioms DAS.TCOP.Specializations.commutative_agent_order_blind
#print axioms DAS.TCOP.Specializations.quaternion_agent_separates_action_order
#print axioms DAS.TCOP.Specializations.evidence_obstruction_forbids_certified_descent

#print axioms DAS.TCOP.Governance.self_grading_admits_trivial_hack
#print axioms DAS.TCOP.Governance.external_gate_preserves_anchors_all_generations
#print axioms DAS.TCOP.Governance.poisoned_candidate_exact_zero_delta
#print axioms DAS.TCOP.Governance.truncation_exceeds_tol_forbids_exact_cert

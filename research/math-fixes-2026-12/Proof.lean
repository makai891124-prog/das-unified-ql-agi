/- A finite, scaled-integer model of a Pauli residual certificate.
   A state argument is essential: the same Pauli observable can have different
   signs and expectations under different suffix channels. No external imports. -/
namespace PauliResidual

variable {State : Type} {scale : Nat}

structure Term (State : Type) (scale : Nat) where
  coeff : Int
  response : State → Int
  unit : ∀ ρ, (response ρ).natAbs ≤ scale

def mass : List (Term State scale) → Nat
  | [] => 0
  | t :: ts => t.coeff.natAbs + mass ts

def residual : List (Term State scale) → State → Int
  | [], _ => 0
  | t :: ts, ρ => t.coeff * t.response ρ + residual ts ρ

theorem residual_bound (ts : List (Term State scale)) (ρ : State) :
    (residual ts ρ).natAbs ≤ mass ts * scale := by
  induction ts with
  | nil => simp [mass, residual]
  | cons t ts ih =>
    rw [mass, residual, Nat.add_mul]
    apply Nat.le_trans (Int.natAbs_add_le _ _)
    rw [Int.natAbs_mul]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ (t.unit ρ)) ih

/-- Each pullback must map valid states to valid states. Unital adjoints of
    trace-preserving positive maps on states have this property. -/
structure Step (State : Type) (scale : Nat) where
  push : State → State
  removed : List (Term State scale)
  arithmetic : List (Term State scale)

def cost : List (Step State scale) → Nat
  | [] => 0
  | s :: ss => mass s.removed + mass s.arithmetic + cost ss

def ideal (start : State → Int) : List (Step State scale) → State → Int
  | [], ρ => start ρ
  | s :: ss, ρ => ideal start ss (s.push ρ)

def approx (start : State → Int) : List (Step State scale) → State → Int
  | [], ρ => start ρ
  | s :: ss, ρ => approx start ss (s.push ρ) -
                  (residual s.removed ρ + residual s.arithmetic ρ)

/-- The cumulative L1 budget bounds the observable, including coherent losses.
    The proof does not assume independence, a small number of terms or an
    identity relation between discarded mass and expectation error. -/
theorem accumulated_error (start : State → Int) (ss : List (Step State scale)) (ρ : State) :
    (ideal start ss ρ - approx start ss ρ).natAbs ≤ cost ss * scale := by
  induction ss generalizing ρ with
  | nil => simp [ideal, approx, cost]
  | cons s ss ih =>
    rw [ideal, approx, cost, Nat.add_mul, Nat.add_mul]
    have hlocal := Nat.le_trans (Int.natAbs_add_le _ _)
      (Nat.add_le_add (residual_bound s.removed ρ) (residual_bound s.arithmetic ρ))
    rw [show ideal start ss (s.push ρ) -
        (approx start ss (s.push ρ) - (residual s.removed ρ + residual s.arithmetic ρ))
        = (residual s.removed ρ + residual s.arithmetic ρ) +
          (ideal start ss (s.push ρ) - approx start ss (s.push ρ)) by omega]
    exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add hlocal (ih (s.push ρ)))

theorem zero_budget_exact (start : State → Int) (ss : List (Step State scale))
    (hz : cost ss = 0) (ρ : State) : ideal start ss ρ = approx start ss ρ := by
  have h := accumulated_error start ss ρ
  rw [hz, Nat.zero_mul] at h
  have he := Int.natAbs_eq_zero.mp (Nat.eq_zero_of_le_zero h)
  omega

#print axioms residual_bound
#print axioms accumulated_error
#print axioms zero_budget_exact

/-- A numerical comparison has two independent obligations. Neither silent
    clipping nor a missing reference can satisfy this Boolean decision. -/
def agree (bound tol : Nat) (referenceDelta : Option Nat) : Bool :=
  match referenceDelta with
  | none => false
  | some d => decide (bound ≤ tol ∧ d ≤ tol)

theorem decision_sound (start : State → Int) (ss : List (Step State scale))
    (tol : Nat) (ref : Option Nat) (ρ : State)
    (hx : agree (cost ss * scale) tol ref = true) :
    (ideal start ss ρ - approx start ss ρ).natAbs ≤ tol ∧
      ∃ d, ref = some d ∧ d ≤ tol := by
  cases ref with
  | none => simp [agree] at hx
  | some d =>
    have h : cost ss * scale ≤ tol ∧ d ≤ tol := of_decide_eq_true hx
    exact ⟨Nat.le_trans (accumulated_error start ss ρ) h.1, d, rfl, h.2⟩

#print axioms decision_sound
end PauliResidual

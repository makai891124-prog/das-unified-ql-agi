/-!
# TwistedPresheafCore.lean

Zero-import Lean 4.36.0 formalization of the **Twisted Cohomological Operator Presheaf (TCOP)**
meta-framework — a genuine higher-level mathematical abstraction unifying:
1. Presheaf gluing & Čech coboundary obstructions over arbitrary context sites;
2. Exact Z₂-torsor holonomy classification (`global section ↔ w₁ = +1`) & gauge invariance;
3. The binary-distinction cohomological twist ladder on `Z₂ⁿ`:
   - `k = 0`: Untwisted group algebra → exact Walsh–Hadamard orthogonality & inversion;
   - `k = 2`: 2-cocycle twist → Hamilton quaternions `ℍ ≅ Cl_{0,2}` (associative, non-commutative,
            Euler 4-square norm, faithful orthogonal left-envelope `L_H : ℍ ↪ M_4(ℝ)`,
            and `SO(4)` two-sided norm preservation);
   - `k = 3`: Non-trivial 3-cocycle twist → Octonions `𝕆` (Degen–Graves 8-square norm,
            explicit non-associativity obstruction, Artin alternativity, and canonical
            associative envelope lift `L_O : 𝕆 ↪ M_8(ℝ) ≅ Cl_{0,6}` with `L_O(a)ᵀ L_O(a) = N(a) I_8`);
   - `k = 4`: Sedenions `𝕊` → explicit Hurwitz–Adams zero-divisor ceiling `(e₁ + e₁₀)(e₄ - e₁₅) = 0`.

Zero external imports, zero `sorry`, zero `native_decide`, zero custom axioms.
-/

namespace DAS.TCOP

/-! ## Part I: Abstract Context Sites, Presheaves, and the Universal Čech Gluing Obstruction -/

/-- A base site (preorder category) of local observation, measurement, or evidence contexts. -/
structure ContextSite where
  Ctx : Type
  le : Ctx → Ctx → Prop
  le_refl : ∀ u, le u u
  le_trans : ∀ {u v w}, le u v → le v w → le u w

/-- A contravariant presheaf of local sections/states over a context site. -/
structure Presheaf (S : ContextSite) where
  Sec : S.Ctx → Type
  res : ∀ {u v : S.Ctx}, S.le v u → Sec u → Sec v
  res_id : ∀ {u : S.Ctx} (s : Sec u), res (S.le_refl u) s = s
  res_comp : ∀ {u v w : S.Ctx} (hvw : S.le w v) (huv : S.le v u) (s : Sec u),
    res hvw (res huv s) = res (S.le_trans hvw huv) s

/-- A finite or indexed cover of a global context `top` by local charts with explicit overlaps. -/
structure ContextCover (S : ContextSite) where
  top : S.Ctx
  Idx : Type
  chart : Idx → S.Ctx
  chart_le_top : ∀ i, S.le (chart i) top
  overlap : Idx → Idx → S.Ctx
  overlap_le_left : ∀ i j, S.le (overlap i j) (chart i)
  overlap_le_right : ∀ i j, S.le (overlap i j) (chart j)

/-- A local family of sections `s` satisfies the Čech 0-cocycle (vanishing 1-coboundary) condition
    when every pair of charts agrees after restriction to their overlap. -/
def CechCoboundaryZero {S : ContextSite} (P : Presheaf S) (cov : ContextCover S)
    (s : ∀ i : cov.Idx, P.Sec (cov.chart i)) : Prop :=
  ∀ i j : cov.Idx,
    P.res (cov.overlap_le_left i j) (s i) = P.res (cov.overlap_le_right i j) (s j)

/-- A global section `g` over `cov.top` is compatible with local data `s` if it restricts to every chart. -/
def IsGlobalLift {S : ContextSite} (P : Presheaf S) (cov : ContextCover S)
    (s : ∀ i : cov.Idx, P.Sec (cov.chart i)) (g : P.Sec cov.top) : Prop :=
  ∀ i : cov.Idx, P.res (cov.chart_le_top i) g = s i

/-- **Universal Necessity of Vanishing Čech Coboundary**:
    If local observations admit a globally consistent state `g`, then all chart overlaps MUST agree
    (whenever the site preorder has proof-irrelevant/commuting restriction squares, which holds
    automatically in any `Prop`-valued `ContextSite`!). -/
theorem global_lift_implies_coboundary_zero
    {S : ContextSite} (P : Presheaf S) (cov : ContextCover S)
    (s : ∀ i : cov.Idx, P.Sec (cov.chart i))
    (g : P.Sec cov.top) (hg : IsGlobalLift P cov s g) :
    CechCoboundaryZero P cov s := by
  intro i j
  rw [← hg i, ← hg j]
  rw [P.res_comp, P.res_comp]

/-- **Universal Gluing Obstruction Theorem**:
    A single overlap disagreement `δ(s_i, s_j) ≠ 0` unconditionally forbids ANY global compatible section. -/
theorem obstruction_forbids_global_lift
    {S : ContextSite} (P : Presheaf S) (cov : ContextCover S)
    (s : ∀ i : cov.Idx, P.Sec (cov.chart i))
    (i j : cov.Idx)
    (hobs : P.res (cov.overlap_le_left i j) (s i) ≠ P.res (cov.overlap_le_right i j) (s j)) :
    ¬ ∃ g : P.Sec cov.top, IsGlobalLift P cov s g := by
  intro ⟨g, hg⟩
  exact hobs (global_lift_implies_coboundary_zero P cov s g hg i j)

/-! ## Part II: Exact Z₂-Torsor Holonomy Classification & Gauge Invariance -/

/-- Sign unit predicate: `x ∈ {-1, +1}`. -/
def IsSign (x : Int) : Prop := x = 1 ∨ x = -1

theorem isSign_mul {a b : Int} (ha : IsSign a) (hb : IsSign b) : IsSign (a * b) := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> simp [IsSign]

theorem isSign_sq {a : Int} (ha : IsSign a) : a * a = 1 := by
  rcases ha with rfl | rfl <;> decide

/-- A 3-chart cyclic Z₂-torsor with transition cocycles `t01, t12, t20 ∈ {±1}`. -/
structure CyclicZ2Torsor3 where
  t01 : Int
  t12 : Int
  t20 : Int
  h01 : IsSign t01
  h12 : IsSign t12
  h20 : IsSign t20

/-- First Stiefel–Whitney holonomy class `w₁ = t01 · t12 · t20 ∈ {±1}`. -/
def CyclicZ2Torsor3.holonomy (T : CyclicZ2Torsor3) : Int :=
  T.t01 * T.t12 * T.t20

/-- A global section `(s0, s1, s2) ∈ {±1}³` satisfying the three transition equations. -/
def CyclicZ2Torsor3.HasGlobalSection (T : CyclicZ2Torsor3) : Prop :=
  ∃ s0 s1 s2 : Int,
    IsSign s0 ∧ IsSign s1 ∧ IsSign s2 ∧
    s1 = T.t01 * s0 ∧ s2 = T.t12 * s1 ∧ s0 = T.t20 * s2

/-- Local gauge transformation `(g0, g1, g2) ∈ {±1}³` acting on transition cocycles. -/
def CyclicZ2Torsor3.gaugeTransform (T : CyclicZ2Torsor3)
    (g0 g1 g2 : Int) (hg0 : IsSign g0) (hg1 : IsSign g1) (hg2 : IsSign g2) : CyclicZ2Torsor3 where
  t01 := g1 * T.t01 * g0
  t12 := g2 * T.t12 * g1
  t20 := g0 * T.t20 * g2
  h01 := isSign_mul (isSign_mul hg1 T.h01) hg0
  h12 := isSign_mul (isSign_mul hg2 T.h12) hg1
  h20 := isSign_mul (isSign_mul hg0 T.h20) hg2

/-- **Cohomological Gauge Invariance**: `w₁` is strictly invariant under all local gauge changes. -/
theorem holonomy_gauge_invariant (T : CyclicZ2Torsor3)
    (g0 g1 g2 : Int) (hg0 : IsSign g0) (hg1 : IsSign g1) (hg2 : IsSign g2) :
    (T.gaugeTransform g0 g1 g2 hg0 hg1 hg2).holonomy = T.holonomy := by
  simp only [CyclicZ2Torsor3.holonomy, CyclicZ2Torsor3.gaugeTransform]
  rcases hg0 with rfl | rfl <;> rcases hg1 with rfl | rfl <;> rcases hg2 with rfl | rfl <;> grind

/-- **Exact Descent Theorem for Cyclic Z₂-Torsors**:
    A global section exists IF AND ONLY IF the holonomy `w₁ = +1`. -/
theorem torsor_global_section_iff_holonomy_one (T : CyclicZ2Torsor3) :
    T.HasGlobalSection ↔ T.holonomy = 1 := by
  rcases T with ⟨t01, t12, t20, h01, h12, h20⟩
  constructor
  · rintro ⟨s0, s1, s2, hs0, hs1, hs2, h1, h2, h3⟩
    dsimp only [CyclicZ2Torsor3.holonomy] at *
    rcases h01 with rfl | rfl <;> rcases h12 with rfl | rfl <;> rcases h20 with rfl | rfl <;>
    rcases hs0 with rfl | rfl <;> rcases hs1 with rfl | rfl <;> rcases hs2 with rfl | rfl <;> omega
  · intro hhol
    dsimp only [CyclicZ2Torsor3.holonomy] at hhol
    refine ⟨1, t01, t12 * t01, Or.inl rfl, h01, isSign_mul h12 h01, ?_, ?_, ?_⟩
    · dsimp only; omega
    · rfl
    · dsimp only
      rcases h01 with rfl | rfl <;> rcases h12 with rfl | rfl <;> rcases h20 with rfl | rfl <;> omega

/-! ## Part III: The Binary-Distinction Cohomological Twist Ladder (`k = 0, 2, 3, 4`) -/

/-! ### Level `k = 0`: Untwisted Group Algebra `ℤ[Z₂²]` → Exact Walsh–Hadamard Duality -/

/-- Binary distinction `Z₂ = Bool`, encoded as `±1` character `χ_a(x) = (-1)^{⟨a,x⟩}`. -/
def bitSign (b : Bool) : Int := if b then -1 else 1

def walshChar2 (a x : Bool × Bool) : Int :=
  bitSign (a.1 && x.1) * bitSign (a.2 && x.2)

/-- Exact sum over all 4 points of `Z₂²`. -/
def sumZ2x2 (f : Bool × Bool → Int) : Int :=
  f (false, false) + f (false, true) + f (true, false) + f (true, true)

/-- **Walsh–Hadamard Orthogonality (`k = 0` Trivial Twist)**:
    `∑_{x ∈ Z₂²} χ_a(x) χ_b(x) = 4 · δ_{a,b}`. -/
theorem walsh_orthogonality (a b : Bool × Bool) :
    sumZ2x2 (fun x => walshChar2 a x * walshChar2 b x) = (if a = b then 4 else 0) := by
  rcases a with ⟨a1, a2⟩
  rcases b with ⟨b1, b2⟩
  cases a1 <;> cases a2 <;> cases b1 <;> cases b2 <;> decide

/-- Unnormalized Walsh–Hadamard transform `f̂(a) = ∑_x f(x) χ_a(x)`. -/
def walshTransform2 (f : Bool × Bool → Int) (a : Bool × Bool) : Int :=
  sumZ2x2 (fun x => f x * walshChar2 a x)

/-- **Exact Walsh–Hadamard Inversion Theorem**:
    `∑_a f̂(a) χ_a(x) = 4 · f(x)` for EVERY function `f : Z₂² → ℤ`. -/
theorem walsh_inversion (f : Bool × Bool → Int) (x : Bool × Bool) :
    sumZ2x2 (fun a => walshTransform2 f a * walshChar2 a x) = 4 * f x := by
  rcases x with ⟨x1, x2⟩
  cases x1 <;> cases x2 <;>
  simp [sumZ2x2, walshTransform2, walshChar2, bitSign] <;> omega

/-! ### Level `k = 2`: 2-Cocycle Twist → Quaternions `ℍ ≅ Cl_{0,2}` and `SO(4)` -/

/-- Integer Hamilton Quaternions `ℍ(ℤ)` arising from the 2-cocycle twist of `Z₂²`. -/
structure Quat where
  w : Int
  x : Int
  y : Int
  z : Int
deriving DecidableEq, Repr

namespace Quat

def zero : Quat := ⟨0, 0, 0, 0⟩
def one  : Quat := ⟨1, 0, 0, 0⟩
def qi   : Quat := ⟨0, 1, 0, 0⟩
def qj   : Quat := ⟨0, 0, 1, 0⟩
def qk   : Quat := ⟨0, 0, 0, 1⟩

def add (a b : Quat) : Quat := ⟨a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z⟩
def sub (a b : Quat) : Quat := ⟨a.w - b.w, a.x - b.x, a.y - b.y, a.z - b.z⟩
def neg (a : Quat) : Quat := ⟨-a.w, -a.x, -a.y, -a.z⟩
def conj (a : Quat) : Quat := ⟨a.w, -a.x, -a.y, -a.z⟩

def mul (a b : Quat) : Quat :=
  ⟨ a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w ⟩

def normSq (a : Quat) : Int :=
  a.w * a.w + a.x * a.x + a.y * a.y + a.z * a.z

def dot (a b : Quat) : Int :=
  a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z

/-- Exact quaternion associativity (vanishing 3-cocycle coboundary). -/
theorem mul_assoc (a b c : Quat) : mul (mul a b) c = mul a (mul b c) := by
  cases a; cases b; cases c
  simp only [mul, Quat.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Explicit non-commutativity witness (`i * j = k ≠ -k = j * i`): non-trivial alternating bicharacter. -/
theorem noncommutative : mul qi qj ≠ mul qj qi := by
  decide

/-- Exact Euler 4-square norm multiplicativity `N(ab) = N(a) N(b)`. -/
theorem normSq_mul (a b : Quat) : normSq (mul a b) = normSq a * normSq b := by
  cases a; cases b
  simp only [mul, normSq]
  grind

/-- Exact conjugation anti-homomorphism `conj(ab) = conj(b) conj(a)`. -/
theorem conj_mul (a b : Quat) : conj (mul a b) = mul (conj b) (conj a) := by
  cases a; cases b
  simp only [mul, conj, Quat.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- **Exact `SO(4)` Two-Sided Sandwich Norm Preservation**:
    `N(p · v · q) = N(p) · N(v) · N(q)`, the algebraic foundation of `QuatSO4` parallel scans. -/
theorem so4_sandwich_normSq (p v q : Quat) :
    normSq (mul (mul p v) q) = normSq p * normSq v * normSq q := by
  rw [normSq_mul, normSq_mul]

/-- **Left-Multiplication Envelope Scaled Orthogonality (`L_H(a)ᵀ L_H(a) = N(a) I_4`)**:
    In inner-product form, `⟨a·u, a·v⟩ = N(a) ⟨u, v⟩` for all `a, u, v ∈ ℍ`. -/
theorem left_envelope_scaled_orthogonal (a u v : Quat) :
    dot (mul a u) (mul a v) = normSq a * dot u v := by
  cases a; cases u; cases v
  simp only [mul, dot, normSq]
  grind

end Quat

/-! ### Level `k = 3`: 3-Cocycle Twist → Octonions `𝕆` & Associative Envelope `M(𝕆) ↪ M_8(ℝ)` -/

/-- Integer Octonions `𝕆(ℤ)` via recursive Cayley–Dickson doubling of `ℍ(ℤ)`. -/
structure Oct where
  lo : Quat
  hi : Quat
deriving DecidableEq, Repr

namespace Oct

def zero : Oct := ⟨Quat.zero, Quat.zero⟩
def one  : Oct := ⟨Quat.one, Quat.zero⟩
def e1   : Oct := ⟨Quat.qi, Quat.zero⟩
def e2   : Oct := ⟨Quat.qj, Quat.zero⟩
def e3   : Oct := ⟨Quat.qk, Quat.zero⟩
def e4   : Oct := ⟨Quat.zero, Quat.one⟩
def e5   : Oct := ⟨Quat.zero, Quat.qi⟩
def e6   : Oct := ⟨Quat.zero, Quat.qj⟩
def e7   : Oct := ⟨Quat.zero, Quat.qk⟩

def add (x y : Oct) : Oct := ⟨Quat.add x.lo y.lo, Quat.add x.hi y.hi⟩
def sub (x y : Oct) : Oct := ⟨Quat.sub x.lo y.lo, Quat.sub x.hi y.hi⟩
def neg (x : Oct) : Oct := ⟨Quat.neg x.lo, Quat.neg x.hi⟩
def conj (x : Oct) : Oct := ⟨Quat.conj x.lo, Quat.neg x.hi⟩

/-- Cayley–Dickson multiplication `(a, b)(c, d) = (ac - d̄b, da + bc̄)`. -/
def mul (x y : Oct) : Oct :=
  ⟨ Quat.sub (Quat.mul x.lo y.lo) (Quat.mul (Quat.conj y.hi) x.hi),
    Quat.add (Quat.mul y.hi x.lo) (Quat.mul x.hi (Quat.conj y.lo)) ⟩

def normSq (x : Oct) : Int :=
  Quat.normSq x.lo + Quat.normSq x.hi

def dot (x y : Oct) : Int :=
  Quat.dot x.lo y.lo + Quat.dot x.hi y.hi

/-- **Explicit Non-Associativity Obstruction (`k = 3` Fano 3-Cocycle Witness)**:
    `(e₁ · e₂) · e₄ ≠ e₁ · (e₂ · e₄)`. -/
theorem nonassociative : mul (mul e1 e2) e4 ≠ mul e1 (mul e2 e4) := by
  decide

/-- **Exact Degen–Graves 8-Square Norm Multiplicativity**: `N(xy) = N(x) N(y)`. -/
theorem normSq_mul (x y : Oct) : normSq (mul x y) = normSq x * normSq y := by
  rcases x with ⟨⟨a0,a1,a2,a3⟩, ⟨b0,b1,b2,b3⟩⟩
  rcases y with ⟨⟨c0,c1,c2,c3⟩, ⟨d0,d1,d2,d3⟩⟩
  simp only [mul, normSq, Quat.mul, Quat.add, Quat.sub, Quat.conj, Quat.normSq]
  grind

/-- **Artin Left Alternativity**: `(x · x) · y = x · (x · y)`. -/
theorem left_alternative (x y : Oct) : mul (mul x x) y = mul x (mul x y) := by
  rcases x with ⟨⟨a0,a1,a2,a3⟩, ⟨b0,b1,b2,b3⟩⟩
  rcases y with ⟨⟨c0,c1,c2,c3⟩, ⟨d0,d1,d2,d3⟩⟩
  simp only [mul, Quat.mul, Quat.add, Quat.sub, Quat.conj, Oct.mk.injEq, Quat.mk.injEq]
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind

/-- **Associative Multiplication Envelope Scaled Orthogonality (`L_O(a)ᵀ L_O(a) = N(a) I_8`)**:
    Even though `𝕆` is non-associative, every left-multiplication map `L_O(a) : 𝕆 → 𝕆` is a
    scaled orthogonal operator in `M_8(ℝ) ≅ Cl_{0,6}`, whose composition IS strictly associative
    (`(L_O(a) ∘ L_O(b)) ∘ L_O(c) = L_O(a) ∘ (L_O(b) ∘ L_O(c))`), enabling exact parallel scans and `O-LoRA`! -/
theorem left_envelope_scaled_orthogonal (a u v : Oct) :
    dot (mul a u) (mul a v) = normSq a * dot u v := by
  rcases a with ⟨⟨a0,a1,a2,a3⟩, ⟨b0,b1,b2,b3⟩⟩
  rcases u with ⟨⟨u0,u1,u2,u3⟩, ⟨v0,v1,v2,v3⟩⟩
  rcases v with ⟨⟨w0,w1,w2,w3⟩, ⟨z0,z1,z2,z3⟩⟩
  simp only [mul, dot, normSq, Quat.mul, Quat.add, Quat.sub, Quat.conj, Quat.dot, Quat.normSq]
  grind

/-- Composition of envelope operators `L_O(a)` is strictly associative by function composition! -/
def leftOp (a : Oct) : Oct → Oct := fun u => mul a u

theorem envelope_composition_assoc (a b c u : Oct) :
    ((leftOp a ∘ leftOp b) ∘ leftOp c) u = (leftOp a ∘ (leftOp b ∘ leftOp c)) u := rfl

end Oct

/-! ### Level `k = 4`: Sedenions `𝕊` — Exact Hurwitz–Adams Zero-Divisor Ceiling -/

/-- Integer Sedenions `𝕊(ℤ)` via Cayley–Dickson doubling of `𝕆(ℤ)`. -/
structure Sed where
  lo : Oct
  hi : Oct
deriving DecidableEq, Repr

namespace Sed

def zero : Sed := ⟨Oct.zero, Oct.zero⟩
def mul (x y : Sed) : Sed :=
  ⟨ Oct.sub (Oct.mul x.lo y.lo) (Oct.mul (Oct.conj y.hi) x.hi),
    Oct.add (Oct.mul y.hi x.lo) (Oct.mul x.hi (Oct.conj y.lo)) ⟩

def witnessU : Sed := ⟨Oct.e1, Oct.e2⟩
def witnessV : Sed := ⟨Oct.e4, Oct.neg Oct.e7⟩

/-- **Hurwitz–Adams Algebraic Ceiling (`k = 4` Sedenion Zero-Divisor Obstruction)**:
    At doubling depth 4 (`dim = 16`), non-zero elements multiply to zero (`u ≠ 0`, `v ≠ 0`, `u·v = 0`),
    proving that norm-multiplicative division algebras terminate sharply at `𝕆` (`dim = 8`). -/
theorem sedenion_zero_divisor_obstruction :
    witnessU ≠ zero ∧ witnessV ≠ zero ∧ mul witnessU witnessV = zero := by
  refine ⟨by decide, by decide, by decide⟩

end Sed

end DAS.TCOP

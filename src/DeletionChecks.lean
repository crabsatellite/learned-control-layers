import Mathlib.Tactic

/- Local arguments used in the deletion and repeated-win proofs.
   No claims about the origin of the numerical panel are made here. -/
namespace DeletionChecks

theorem residual (g b q : ℝ) (hb : 0 < b) :
    g - q*b = (g/b - q)*b := by
  rw [sub_mul, div_mul_cancel₀ _ hb.ne']

theorem min_zero {ι : Type} (g b : ι → ℝ) (hb : ∀ i, 0 < b i) (q : ℝ) :
    (∀ i, 0 ≤ g i - q*b i) ∧ (∃ j, g j - q*b j = 0) ↔
    (∀ i, q ≤ g i / b i) ∧ (∃ j, g j / b j = q) := by
  constructor
  · rintro ⟨h, j, hj⟩
    exact ⟨fun i => (le_div_iff₀ (hb i)).2 (sub_nonneg.mp (h i)),
      j, (div_eq_iff (hb j).ne').2 (sub_eq_zero.mp hj)⟩
  · rintro ⟨h, j, hj⟩
    exact ⟨fun i => sub_nonneg.mpr ((le_div_iff₀ (hb i)).1 (h i)),
      j, sub_eq_zero.mpr ((div_eq_iff (hb j).ne').1 hj)⟩

theorem max_zero {ι : Type} (g b : ι → ℝ) (hb : ∀ i, 0 < b i) (q : ℝ) :
    (∀ i, g i - q*b i ≤ 0) ∧ (∃ j, g j - q*b j = 0) ↔
    (∀ i, g i / b i ≤ q) ∧ (∃ j, g j / b j = q) := by
  constructor
  · rintro ⟨h, j, hj⟩
    exact ⟨fun i => (div_le_iff₀ (hb i)).2 (sub_nonpos.mp (h i)),
      j, (div_eq_iff (hb j).ne').2 (sub_eq_zero.mp hj)⟩
  · rintro ⟨h, j, hj⟩
    exact ⟨fun i => sub_nonpos.mpr ((div_le_iff₀ (hb i)).1 (h i)),
      j, sub_eq_zero.mpr ((div_eq_iff (hb j).ne').1 hj)⟩

theorem row_exchange (s x y : ℝ) (h : x ≤ y) :
    s - y + x ≤ s := by linarith

theorem column_bounds (n a b c m : ℕ)
    (emptyCount onlyA onlyB onlyC ab ac bc abc : ℕ)
    (hn : n = emptyCount + onlyA + onlyB + onlyC + ab + ac + bc + abc)
    (ha : a = onlyA + ab + ac + abc)
    (hb : b = onlyB + ab + bc + abc)
    (hc : c = onlyC + ac + bc + abc)
    (hm : m = ab + ac + bc + abc) :
    a+b ≤ n+m ∧ a+b+c ≤ n+2*m ∧ m ≤ n ∧ m ≤ b+c ∧ 2*m ≤ a+b+c := by
  omega

theorem triple_core (n a b c l : ℕ) (h : a+b+c ≤ n+2*l)
    (hc : l ≤ c) (hb : c ≤ b) (ha : b ≤ a) :
    (a-l)+(b-l)+(c-l) ≤ n-l := by omega

theorem pair_fill (a b c u : ℕ) (h : a+b+c = 2*u)
    (ha : a ≤ u) (hb : b ≤ u) (hc : c ≤ u) :
    (u-c)+(u-b) = a ∧ (u-c)+(u-a) = b ∧ (u-b)+(u-a) = c ∧
    (u-c)+(u-b)+(u-a) = u := by omega

theorem missing_marks (n a b c : ℕ) (h : 2*n ≤ a+b+c)
    (ha : a ≤ n) (hb : b ≤ n) (hc : c ≤ n) :
    (n-a)+(n-b)+(n-c) ≤ n := by omega

end DeletionChecks

#print axioms DeletionChecks.residual
#print axioms DeletionChecks.min_zero
#print axioms DeletionChecks.max_zero
#print axioms DeletionChecks.row_exchange
#print axioms DeletionChecks.column_bounds
#print axioms DeletionChecks.triple_core
#print axioms DeletionChecks.pair_fill
#print axioms DeletionChecks.missing_marks

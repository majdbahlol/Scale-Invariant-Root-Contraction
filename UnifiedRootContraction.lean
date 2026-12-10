import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Pow.Complex
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Complex.LogDeriv
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace UnifiedRootContraction

section CubicSmartShift
open Real

noncomputable def smartShiftSelector (a b : Real) : Real :=
  if |b| < |a| then 1 else 0

noncomputable def shiftedCurvature (a b : Real) : Real :=
  b - 3 * a * (smartShiftSelector a b)

theorem smart_shift_curvature_bound (a b : Real) (ha : a != 0) :

    |a| <= |shiftedCurvature a b| /\ 0 < |shiftedCurvature a b| := by
  unfold shiftedCurvature smartShiftSelector
  have ha_pos : 0 < |a| := abs_pos.mpr ha
  split_ifs with h_lt
  . simp only [mul_one]
    have h_rev : |3 * a| - |b| <= |3 * a - b| := abs_sub_abs_le_abs_sub (3 * a) b
    rw [abs_sub_comm] at h_rev
    rw [abs_mul, abs_of_pos (by norm_num : (0 : Real) < 3)] at h_rev
    have h_bound : |a| <= |b - 3 * a| := by linarith
    exact And.intro h_bound (lt_of_lt_of_le ha_pos h_bound)
  . push_neg at h_lt
    simp only [mul_zero, sub_zero]
    exact And.intro h_lt (lt_of_lt_of_le ha_pos h_lt)

noncomputable def dominantSeed (a b c d : Real) : Real :=
  let s := smartShiftSelector a b
  let P0 := b - 3 * a * s
  let R0 := c - 2 * b * s + 3 * a * s ^ 2
  let Q0 := d - c * s + b * s ^ 2 - a * s ^ 3
  -s - P0 / a + R0 / P0 - (a * Q0) / P0 ^ 2

theorem depressed_cubic_linear_seed (p q : Real) :
    dominantSeed 1 0 p q = 10 / 9 - (1 / 3) * p - (1 / 9) * q := by
  unfold dominantSeed smartShiftSelector
  have h_cond : |(0 : Real)| < |(1 : Real)| := by norm_num
  simp only [h_cond, ite_true]
  norm_num; ring
theorem central_symmetry_inflection_root (a b c d : Real) (ha : a != 0)
    (h_sym : 2 * b ^ 3 - 9 * a * b * c + 27 * a ^ 2 * d = 0) :
    let M := -b / (3 * a)
    a * M ^ 3 + b * M ^ 2 + c * M + d = 0 := by
  dsimp only
  calc
    a * (-b / (3 * a)) ^ 3 + b * (-b / (3 * a)) ^ 2 + c * (-b / (3 * a)) + d
      = (2 * b ^ 3 - 9 * a * b * c + 27 * a ^ 2 * d) / (27 * a ^ 2) := by
          field_simp [ha]; ring
    _ = 0 / (27 * a ^ 2) := by rw [h_sym]
    _ = 0 := zero_div _

end CubicSmartShift

section ContractionBounds
open Real

theorem composite_ninth_order_bound
    (e0 e1 e2 C1 C2 : Real)
    (he0 : 0 <= e0) (he1 : 0 <= e1) (he2 : 0 <= e2)
    (hC1 : 0 <= C1) (hC2 : 0 <= C2)
    (h_quad : e1 <= C1 * e0 ^ 3)
    (h_pade : e2 <= C2 * e1 ^ 3) :
    e2 <= (C2 * C1 ^ 3) * e0 ^ 9 := by
  have h1_cube : e1 ^ 3 <= (C1 * e0 ^ 3) ^ 3 := pow_le_pow_left he1 h_quad 3
  have h_mul : C2 * e1 ^ 3 <= C2 * (C1 * e0 ^ 3) ^ 3 :=
    mul_le_mul_of_nonneg_left h1_cube hC2
  calc
    e2 <= C2 * e1 ^ 3 := h_pade
    _ <= C2 * (C1 * e0 ^ 3) ^ 3 := h_mul
    _ = (C2 * C1 ^ 3) * e0 ^ 9 := by ring

theorem inductive_error_contraction
    (rho : Nat -> Real) (h_nonneg : forall m, 0 <= rho m)
    (h_step : forall m, rho (m + 1) <= (rho m) ^ 9) :
    forall m : Nat, rho m <= (rho 0) ^ (9 ^ m) := by
  intro m
  induction m with
  | zero => simp
  | succ k ih =>
    have h_pow9 : (rho k) ^ 9 <= ((rho 0) ^ (9 ^ k)) ^ 9 :=
      pow_le_pow_left (h_nonneg k) ih 9
    calc
      rho (k + 1) <= (rho k) ^ 9 := h_step k
      _ <= ((rho 0) ^ (9 ^ k)) ^ 9 := h_pow9
      _ = (rho 0) ^ (9 ^ k * 9) := by rw [<- pow_mul]
      _ = (rho 0) ^ (9 ^ (k + 1)) := by rw [pow_succ]

end ContractionBounds

end UnifiedRootContraction

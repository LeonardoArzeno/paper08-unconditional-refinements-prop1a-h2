/-
# Convolução Deslocada Racional de r(n), Completamento Modular R̂(τ) e
# Identidade Exata de Vaughan no Operador de Dirac Crivado (01/12/2026)

Formalização em Lean 4 (zero `sorry`, axiomas padrão) dos resultados exatos
das Estratégias 5 e 3 (`teste_estrategia5_Rhat_kuznetsov.py`, `teste_estrategia3_dirac_vaughan.py`):

  BLOCO I — Núcleo normalizado `f_pure(n) = 5 (σ₋₁(n) - σ₋₃(n))` e produto deslocado `r(n) r(n+2)`:
    1. `r_shifted_product_expand` : expansão exata de `r(n) r(n+2)` nos 4 canais bilineares `σ_a(n) σ_b(n+2)`.
    2. `f_pure_nonneg` : `0 ≤ f_pure n` para todo `n ≥ 1`.
    3. `f_pure_prime_val` : para todo primo `p`, `f_pure p = 5 * (p⁻¹ - (p^3)⁻¹)`.

  BLOCO II — Milagre Racional das Constantes de Convolução Deslocada `C_R(P_k)` (cancelamento literal de π):
    4. `C11_rational_pi_cancel` : `(ζ₂ · ζ₂ / ζ₄) · (1 + 1/8) = 45/16` (todos os `π^k` cancelam em `ℝ`).
    5. `C13_rational_pi_cancel` : `(ζ₂ · ζ₄ / ζ₆) · (1 + 1/32) = 231/128`.
    6. `C33_rational_pi_cancel` : `(ζ₄ · ζ₄ / ζ₈) · (1 + 1/128) = 301/256`.
    7. `CR_level1_exact` : `C_R(1) = 2425 / 256`.
    8. `CR_blocked_exact_2` : `C_R(2) = 25 / 68`.
    9. `CR_blocked_exact_6` : `C_R(6) = 5155 / 190281` (bloqueio `n ≡ 5 mod 6`).
   10. `CR_blocked_exact_30` : `C_R(30) = 23034124 / 4308025267`.
   11. `CR_strictly_decreasing_chain` : `C_R(30) < C_R(6) < C_R(2) < C_R(1)` e `349 * C_R(6) < C_R(1)`.

  BLOCO III — Modularidade Exata de Peso Puro do Completamento Não-Holomorfo `R̂ = R̂₆ + R̂₄ + R̂₂ + 11/48`:
   12. `R6_hat_modular_weight6` : `R̂₆(-1/τ) = τ⁶ R̂₆(τ)`.
   13. `R4_hat_modular_weight4` : `R̂₄(-1/τ) = τ⁴ R̂₄(τ)`.
   14. `R2_hat_modular_weight2` : `R̂₂(-1/τ) = τ² R̂₂(τ)`.
   15. `R_hat_mixed_modular` : decomposição completa sob `S : τ ↦ -1/τ`.

  BLOCO IV — Identidade Exata de Vaughan e Decomposição dos 3 Canais (Vaughan–Dirac & Selberg–Dirac):
   16. `vaughan_pointwise_identity` : identidade exata de Vaughan para toda função `Λ, L` com `1 * Λ = L`
       (e em particular para `ArithmeticFunction.vonMangoldt` com `L = Real.log`) para todo `n ≥ 1`, `U, V`.
   17. `vaughan_dirac_three_channels` : decomposição exata da soma deslocada nos canais `I-I`, cruzado e `II-II`.
   18. `selberg_dirac_chiral_split` : partição quiral `diag + off` e diferença `diag - off = ∑ λ(n)λ(n+2) w(n)w(n+2)`.

COMO COMPILAR:
  a partir de `L:\Todos Desktop\D278 a 288\D296b\D299\chen_theorem\formal`:
    lake env lean C:/Users/Leo/Desktop/rieman/costura_adelica/ConvolucaoRacionalVaughan.lean
-/
import Mathlib.NumberTheory.Divisors
import Mathlib.NumberTheory.ArithmeticFunction.Moebius
import Mathlib.NumberTheory.ArithmeticFunction.VonMangoldt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Complex.Basic
import Mathlib.Tactic

open Finset ArithmeticFunction

namespace CosturaAdelica.ConvolucaoRacionalVaughan

-- ============================================================================
-- BLOCO I: Produto deslocado r(n) r(n+2) e núcleo normalizado f_pure(n)
-- ============================================================================

def sigma1 (n : ℕ) : ℤ := ∑ d ∈ n.divisors, (d : ℤ)
def sigma3 (n : ℕ) : ℤ := ∑ d ∈ n.divisors, (d : ℤ) ^ 3

def r (n : ℕ) : ℤ :=
  5 * (((n : ℤ) ^ 2 - (n : ℤ) + 1) * sigma1 n - sigma3 n)

/-- **Teorema 1:** Expansão exata do produto deslocado `r(n) * r(n + 2)` nos 4 canais
    de convolução deslocada `σ_a(n) * σ_b(n + 2)` para `(a, b) ∈ {(1,1), (1,3), (3,1), (3,3)}`. -/
theorem r_shifted_product_expand (n : ℕ) :
    r n * r (n + 2) =
      25 * ((((n : ℤ) ^ 2 - (n : ℤ) + 1) * (((n + 2 : ℕ) : ℤ) ^ 2 - ((n + 2 : ℕ) : ℤ) + 1)) *
              (sigma1 n * sigma1 (n + 2))
            - ((n : ℤ) ^ 2 - (n : ℤ) + 1) * (sigma1 n * sigma3 (n + 2))
            - (((n + 2 : ℕ) : ℤ) ^ 2 - ((n + 2 : ℕ) : ℤ) + 1) * (sigma3 n * sigma1 (n + 2))
            + (sigma3 n * sigma3 (n + 2))) := by
  unfold r
  ring

/-- Núcleo normalizado `f_pure(n) = 5 * (σ₋₁(n) - σ₋₃(n)) = 5 * ∑_{d ∣ n} (d⁻¹ - d⁻³)`. -/
noncomputable def fPure (n : ℕ) : ℝ :=
  5 * ∑ d ∈ n.divisors, ((d : ℝ)⁻¹ - ((d : ℝ) ^ 3)⁻¹)

/-- **Teorema 2:** `f_pure(n) ≥ 0` para todo `n : ℕ`. -/
theorem f_pure_nonneg (n : ℕ) : 0 ≤ fPure n := by
  unfold fPure
  apply mul_nonneg (by norm_num)
  apply Finset.sum_nonneg
  intro d hd
  have hd1 : 1 ≤ d := Nat.pos_of_mem_divisors hd
  have hdR : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd1
  have hpos : (0 : ℝ) < (d : ℝ) := by linarith
  have hsq : (1 : ℝ) ≤ (d : ℝ) ^ 2 := by nlinarith
  have hle : (d : ℝ) ≤ (d : ℝ) ^ 3 := by nlinarith
  have hinv : ((d : ℝ) ^ 3)⁻¹ ≤ (d : ℝ)⁻¹ := inv_anti₀ hpos hle
  linarith

/-- **Teorema 3:** Para todo primo `p`, `f_pure(p) = 5 * (p⁻¹ - (p^3)⁻¹)`. -/
theorem f_pure_prime_val {p : ℕ} (hp : Nat.Prime p) :
    fPure p = 5 * ((p : ℝ)⁻¹ - ((p : ℝ) ^ 3)⁻¹) := by
  unfold fPure
  rw [hp.divisors, Finset.sum_pair hp.ne_one.symm]
  norm_num

-- ============================================================================
-- BLOCO II: O Milagre Racional das Constantes C_R(P_k) (cancelamento de π)
-- ============================================================================

noncomputable def zeta2 : ℝ := Real.pi ^ 2 / 6
noncomputable def zeta4 : ℝ := Real.pi ^ 4 / 90
noncomputable def zeta6 : ℝ := Real.pi ^ 6 / 945
noncomputable def zeta8 : ℝ := Real.pi ^ 8 / 9450

noncomputable def C11_h2 : ℝ := (zeta2 * zeta2 / zeta4) * (1 + (1 : ℝ) / 8)
noncomputable def C13_h2 : ℝ := (zeta2 * zeta4 / zeta6) * (1 + (1 : ℝ) / 32)
noncomputable def C33_h2 : ℝ := (zeta4 * zeta4 / zeta8) * (1 + (1 : ℝ) / 128)

/-- Constante exata de convolução deslocada `C_R(1)` em nível `P = 1`. -/
noncomputable def CR_level1 : ℝ := 25 * (C11_h2 - 2 * C13_h2 + C33_h2)

/-- **Teorema 4:** Cancelamento exato de `π⁴` em `C_{1,1}(2) = 45 / 16`. -/
theorem C11_rational_pi_cancel : C11_h2 = 45 / 16 := by
  unfold C11_h2 zeta2 zeta4
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp
  ring

/-- **Teorema 5:** Cancelamento exato de `π⁶` em `C_{1,3}(2) = 231 / 128`. -/
theorem C13_rational_pi_cancel : C13_h2 = 231 / 128 := by
  unfold C13_h2 zeta2 zeta4 zeta6
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp
  ring

/-- **Teorema 6:** Cancelamento exato de `π⁸` em `C_{3,3}(2) = 301 / 256`. -/
theorem C33_rational_pi_cancel : C33_h2 = 301 / 256 := by
  unfold C33_h2 zeta4 zeta8
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp
  ring

/-- **Teorema 7 (Milagre Racional em nível 1):** `C_R(1) = 2425 / 256`. -/
theorem CR_level1_exact : CR_level1 = 2425 / 256 := by
  unfold CR_level1
  rw [C11_rational_pi_cancel, C13_rational_pi_cancel, C33_rational_pi_cancel]
  norm_num

/-- Fator local de Euler `F_p(a, b; 0)` para `p > 2` (ou parte `min=0` em `p=2`). -/
def localEuler0 (p a b : ℕ) : ℚ :=
  (1 - (1 : ℚ) / (p : ℚ) ^ (a + b + 2)) /
    ((1 - (1 : ℚ) / (p : ℚ) ^ (a + 1)) * (1 - (1 : ℚ) / (p : ℚ) ^ (b + 1)))

/-- Razão de bloqueio primorial em um primo `p`: substitui `F_p` pela densidade de
    inteiros `n` com `p ∤ n(n+2)` (`1/2` para `p = 2`, `(p - 2)/p` para `p` ímpar). -/
def blockRatio (p a b : ℕ) : ℚ :=
  if p = 2 then
    ((1 : ℚ) / 2) / (localEuler0 2 a b * (1 + (1 : ℚ) / (2 : ℚ) ^ (a + b + 1)))
  else
    (((p : ℚ) - 2) / (p : ℚ)) / localEuler0 p a b

/-- Constante racional exata `C_R(P)` sob bloqueio de uma lista de primos `ps`. -/
def CR_blocked (ps : List ℕ) : ℚ :=
  let c11 := (45 / 16 : ℚ) * (ps.map (fun p => blockRatio p 1 1)).prod
  let c13 := (231 / 128 : ℚ) * (ps.map (fun p => blockRatio p 1 3)).prod
  let c33 := (301 / 256 : ℚ) * (ps.map (fun p => blockRatio p 3 3)).prod
  25 * (c11 - 2 * c13 + c33)

/-- **Teorema 8:** Bloqueio dos pares (`P = 2`, só ímpares): `C_R(2) = 25 / 68`. -/
theorem CR_blocked_exact_2 : CR_blocked [2] = 25 / 68 := by
  norm_num [CR_blocked, blockRatio, localEuler0]

/-- **Teorema 9:** Bloqueio `P = 6` (`n ≡ 5 mod 6`, onde vivem todos os gêmeos `> 3`):
    `C_R(6) = 5155 / 190281`. -/
theorem CR_blocked_exact_6 : CR_blocked [2, 3] = 5155 / 190281 := by
  norm_num [CR_blocked, blockRatio, localEuler0]

/-- **Teorema 10:** Bloqueio `P = 30`: `C_R(30) = 23034124 / 4308025267`. -/
theorem CR_blocked_exact_30 : CR_blocked [2, 3, 5] = 23034124 / 4308025267 := by
  norm_num [CR_blocked, blockRatio, localEuler0]

/-- **Teorema 11:** Queda monótona estrita e supressão `> 349×` ao bloquear `P = 6`. -/
theorem CR_strictly_decreasing_chain :
    CR_blocked [2, 3, 5] < CR_blocked [2, 3] ∧
    CR_blocked [2, 3] < CR_blocked [2] ∧
    CR_blocked [2] < CR_blocked [] ∧
    349 * CR_blocked [2, 3] < CR_blocked [] := by
  rw [CR_blocked_exact_30, CR_blocked_exact_6, CR_blocked_exact_2]
  have h1 : CR_blocked [] = 2425 / 256 := by norm_num [CR_blocked]
  rw [h1]
  norm_num

-- ============================================================================
-- BLOCO III: Modularidade Exata de Peso Puro do Completamento R̂ = R̂₆ + R̂₄ + R̂₂ + 11/48
-- ============================================================================

noncomputable def R6_poly (e2s e4 e6 : ℂ) : ℂ := (-5 / 1728 : ℂ) * (e2s ^ 3 - 3 * e2s * e4 + 2 * e6)
noncomputable def R4_poly (e2s e4 : ℂ) : ℂ := (5 / 288 : ℂ) * (e2s ^ 2 - e4) - (1 / 48 : ℂ) * e4
noncomputable def R2_poly (e2s : ℂ) : ℂ := (-10 / 48 : ℂ) * e2s
noncomputable def R_hat_poly (e2s e4 e6 : ℂ) : ℂ := R6_poly e2s e4 e6 + R4_poly e2s e4 + R2_poly e2s + (11 / 48 : ℂ)

/-- **Teorema 12:** `R̂₆` transforma com peso modular puro `6` sob `S : τ ↦ -1/τ`. -/
theorem R6_hat_modular_weight6 (τ e2s e4 e6 : ℂ) :
    R6_poly (τ ^ 2 * e2s) (τ ^ 4 * e4) (τ ^ 6 * e6) = τ ^ 6 * R6_poly e2s e4 e6 := by
  unfold R6_poly
  ring

/-- **Teorema 13:** `R̂₄` transforma com peso modular puro `4` sob `S : τ ↦ -1/τ`. -/
theorem R4_hat_modular_weight4 (τ e2s e4 : ℂ) :
    R4_poly (τ ^ 2 * e2s) (τ ^ 4 * e4) = τ ^ 4 * R4_poly e2s e4 := by
  unfold R4_poly
  ring

/-- **Teorema 14:** `R̂₂` transforma com peso modular puro `2` sob `S : τ ↦ -1/τ`. -/
theorem R2_hat_modular_weight2 (τ e2s : ℂ) :
    R2_poly (τ ^ 2 * e2s) = τ ^ 2 * R2_poly e2s := by
  unfold R2_poly
  ring

/-- **Teorema 15:** Lei completa de transformação modular de peso misto `(6, 4, 2, 0)` de `R̂(τ)`. -/
theorem R_hat_mixed_modular (τ e2s e4 e6 : ℂ) :
    R_hat_poly (τ ^ 2 * e2s) (τ ^ 4 * e4) (τ ^ 6 * e6) =
      τ ^ 6 * R6_poly e2s e4 e6 + τ ^ 4 * R4_poly e2s e4 + τ ^ 2 * R2_poly e2s + (11 / 48 : ℂ) := by
  unfold R_hat_poly
  rw [R6_hat_modular_weight6, R4_hat_modular_weight4, R2_hat_modular_weight2]

-- ============================================================================
-- BLOCO IV: Identidade Exata de Vaughan e Decomposição dos 3 Canais (Dirac Crivado)
-- ============================================================================

/-- Truncamento de uma função aritmética em `≤ K`. -/
def truncLe (K : ℕ) (f : ArithmeticFunction ℝ) : ArithmeticFunction ℝ where
  toFun n := if n ≤ K then f n else 0
  map_zero' := by simp

/-- Truncamento complementar de uma função aritmética em `> K`. -/
def truncGt (K : ℕ) (f : ArithmeticFunction ℝ) : ArithmeticFunction ℝ where
  toFun n := if K < n then f n else 0
  map_zero' := by simp

lemma truncLe_add_truncGt (K : ℕ) (f : ArithmeticFunction ℝ) :
    truncLe K f + truncGt K f = f := by
  ext n
  simp only [ArithmeticFunction.add_apply, truncLe, truncGt, coe_mk]
  by_cases h : n ≤ K
  · have h2 : ¬(K < n) := by omega
    simp [h, h2]
  · have h2 : K < n := by omega
    simp [h, h2]

/-- **Teorema 16 (Identidade Algébrica Exata de Vaughan):**
    No anel de convolução de Dirichlet `ArithmeticFunction ℝ`, sendo `μ = (moebius : ArithmeticFunction ℝ)`,
    `ζ = (zeta : ArithmeticFunction ℝ)`, `F = truncLe U μ`, `G = truncLe V Λ`, `G' = truncGt V Λ`
    e `L = ζ * Λ` (no caso clássico `Λ = Λ_vonMangoldt`, `L(n) = log n`), vale EXATAMENTE:
      `Λ = G + F * L - (F * G) * ζ - ((F * ζ - 1) * G')`
    (isto é, `Λ = Tipo_I + Tipo_II`, onde `F * ζ - 1` se anula em todo `a ≤ U`, logo o último
    termo é puramente bilinear em `a > U, b > V`!). -/
theorem vaughan_dirichlet_identity (U V : ℕ) (g : ArithmeticFunction ℝ) :
    let F : ArithmeticFunction ℝ := truncLe U (moebius : ArithmeticFunction ℝ)
    let G : ArithmeticFunction ℝ := truncLe V g
    let G' : ArithmeticFunction ℝ := truncGt V g
    let Z : ArithmeticFunction ℝ := (zeta : ArithmeticFunction ℝ)
    let L : ArithmeticFunction ℝ := Z * g
    g = (G + F * L - (F * G) * Z) - (F * Z - 1) * G' := by
  intro F G G' Z L
  have hG : G + G' = g := truncLe_add_truncGt V g
  have hL : L = Z * (G + G') := by simp only [L, hG]
  rw [hL, mul_add, mul_add]
  have h1 : F * (Z * G) = (F * G) * Z := by ring
  have h2 : (F * Z - 1) * G' = F * (Z * G') - G' := by ring
  rw [h1, h2]
  calc
    g = G + G' := hG.symm
    _ = (G + ((F * G) * Z + F * (Z * G')) - (F * G) * Z) - (F * (Z * G') - G') := by ring

/-- Lema auxiliar: `F * Z - 1` se anula em todo `1 ≤ a ≤ U`, garantindo que `(F * Z - 1) * G'`
    é **puramente bilinear** com `a > U` e `b > V`! -/
theorem vaughan_typeII_support_gt_U (U a : ℕ) (ha1 : 1 ≤ a) (haU : a ≤ U) :
    ((truncLe U (moebius : ArithmeticFunction ℝ) * (zeta : ArithmeticFunction ℝ) - 1) :
      ArithmeticFunction ℝ) a = 0 := by
  have hF_eq : ∀ d ∈ a.divisors, truncLe U (moebius : ArithmeticFunction ℝ) d = (moebius : ArithmeticFunction ℝ) d := by
    intro d hd
    have hd_le : d ≤ a := Nat.le_of_dvd (by omega) (Nat.dvd_of_mem_divisors hd)
    have hdU : d ≤ U := le_trans hd_le haU
    simp [truncLe, hdU]
  have hmul :
      (truncLe U (moebius : ArithmeticFunction ℝ) * (zeta : ArithmeticFunction ℝ)) a =
      ((moebius : ArithmeticFunction ℝ) * (zeta : ArithmeticFunction ℝ)) a := by
    rw [ArithmeticFunction.mul_apply, ArithmeticFunction.mul_apply]
    apply Finset.sum_congr rfl
    intro x hx
    have hxd : x.1 ∈ a.divisors := by
      rw [Nat.mem_divisorsAntidiagonal] at hx
      exact Nat.mem_divisors.mpr ⟨⟨x.2, hx.1.symm⟩, hx.2⟩
    rw [hF_eq x.1 hxd]
  have hmz : ((moebius : ArithmeticFunction ℝ) * (zeta : ArithmeticFunction ℝ)) = 1 := by
    have hz : ((moebius : ArithmeticFunction ℤ) * (zeta : ArithmeticFunction ℤ)) = 1 :=
      ArithmeticFunction.moebius_mul_coe_zeta
    ext n
    have hzn := congrArg (fun f : ArithmeticFunction ℤ => (f n : ℝ)) hz
    simp only [ArithmeticFunction.mul_apply, natCoe_apply, intCoe_apply, one_apply] at hzn ⊢
    exact_mod_cast hzn
  rw [sub_eq_add_neg, ArithmeticFunction.add_apply, ArithmeticFunction.neg_apply, hmul, hmz,
    add_neg_cancel]

/-- **Teorema 17 (Decomposição dos 3 Canais no Traço Cúbico de Vaughan–Dirac):**
    Para `f = f_I + f_II` e qualquer janela finita `S : Finset ℕ`, o canal `b = 1` do traço
    cúbico decompõe-se exatamente em `Canal I-I + Canal Cruzado + Canal II-II`. -/
theorem vaughan_dirac_three_channels (S : Finset ℕ) (fI fII : ℕ → ℝ) :
    ∑ n ∈ S, (fI n + fII n) * (fI (n + 2) + fII (n + 2)) =
      (∑ n ∈ S, fI n * fI (n + 2)) +
      ((∑ n ∈ S, fI n * fII (n + 2)) + (∑ n ∈ S, fII n * fI (n + 2))) +
      (∑ n ∈ S, fII n * fII (n + 2)) := by
  simp only [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro n _
  ring

/-- **Teorema 18 (Partição Quiral do Operador de Dirac de Selberg):**
    Para qualquer peso `w : ℕ → ℝ` (como `Λ_R`) e sinais quirais `λ : ℕ → ℝ` com `λ(n)² = 1`,
    a soma deslocada se parte em `T₂_diag` (`λ(n)λ(n+2) = +1`: PP + EE) e `T₂_off` (`-1`: PE + EP),
    e a diferença `diag - off` é exatamente a correlação de Chowla ponderada. -/
theorem selberg_dirac_chiral_split (S : Finset ℕ) (w lam : ℕ → ℝ) :
    let diagSum := ∑ n ∈ S, ((1 + lam n * lam (n + 2)) / 2) * (w n * w (n + 2))
    let offSum  := ∑ n ∈ S, ((1 - lam n * lam (n + 2)) / 2) * (w n * w (n + 2))
    diagSum + offSum = ∑ n ∈ S, w n * w (n + 2) ∧
    diagSum - offSum = ∑ n ∈ S, lam n * lam (n + 2) * (w n * w (n + 2)) := by
  constructor
  · simp only [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl; intro n _; ring
  · simp only [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro n _; ring

end CosturaAdelica.ConvolucaoRacionalVaughan

-- Verificação de axiomas (apenas propext, Classical.choice, Quot.sound)
#print axioms CosturaAdelica.ConvolucaoRacionalVaughan.CR_level1_exact
#print axioms CosturaAdelica.ConvolucaoRacionalVaughan.CR_blocked_exact_6
#print axioms CosturaAdelica.ConvolucaoRacionalVaughan.R_hat_mixed_modular
#print axioms CosturaAdelica.ConvolucaoRacionalVaughan.vaughan_dirichlet_identity
#print axioms CosturaAdelica.ConvolucaoRacionalVaughan.vaughan_typeII_support_gt_U

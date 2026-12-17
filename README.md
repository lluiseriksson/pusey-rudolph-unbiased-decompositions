# Unbiased Decompositions of Quantum States: Resolution of the Pusey-Rudolph Conjectures

Companion formal and computational verification repository for:

> **Unbiased Decompositions of Quantum States: Disproof of the Pusey-Rudolph Minimal-Rank Conjecture and All-Dimension Resolution for Commuting and Projector-Coupled States**  
> Author: Lluis Eriksson (2026)

## Main Results

1. **Theorem 1 (All-Dimension Affirmative Resolution for Commuting and Projector-Coupled States):** Whenever `[sigma, sigma^(1/2) rho sigma^(1/2)] = 0` on `C^d` (`d >= 2`), which includes every commuting pair `[rho, sigma] = 0` and every non-commuting pair where `sigma = P / r_2` is any normalized orthogonal projector of arbitrary rank `r_2 >= 1` and `rho` is arbitrary, explicit finite unbiased pure-state decompositions exist with linear sizes `m <= max(r_1, 2 r_1 - 2)` and `n <= 2^ceil(log2 r_2) < 2 r_2`.
2. **Theorem 2 (Disproof of the Minimal-Rank Conjecture and Even-Odd Parity Dichotomy in All `d >= 4`):** For commuting normalized projectors `P_1` (rank 3) and `P_2^(r)` (rank `r >= 3`) with 2D support intersection in `C^(r+1)` (embeddable in any `C^d`, `d >= r + 1`), minimal `(3, r)` unbiased decompositions exist if and only if `r` is even, with open spectral stability `(r - 3) lambda_max < (r - 1) lambda_min` for the complementary block `D` in `(P_1, (s/2) I_W (+) D)` (`s in (0, 1)`) for every odd `r >= 3`.
3. **Theorem 3 (Exact Critical-Angle Phase Transition in `C^4`):** For the family of rank-3 normalized projectors `(Q_1, Q_2(theta))` in `C^4` with principal angles `(0, 0, theta)` and `theta in [0, pi/2]` (non-commuting for `0 < theta < pi/2`), minimal `(3, 3)` unbiased decompositions exist if and only if `theta in [0, pi/3]` (`cos(theta) >= 1/2`, `Tr(Q_1 Q_2(theta)) >= 1/4`).
4. **Theorem 4 (Unconditional Quantitative Variance and Operational Trace-Distance Gap):** For `(P_1, P_2^(3))` in `C^4`, every minimal `(3, 3)` decomposition satisfies `Var >= (2/27)(4/3 - 2^(1/3))` and `Delta <= sqrt(7)/3 - (1/108)(4/3 - 2^(1/3)) < sqrt(7)/3 = Delta_max`.

## Verification Layers

- `verify/verify_zero_float.py`: Syntactically audited zero-float symbolic/rational verification (`AST_AUDIT=(0,0,0)`), checking exact witnesses, symbolic triangle frame-matrix determinants, `4t`-cancellation, quartic minimization, and rational cube-root bracket.
- `verify/hp_check.py`: 60-digit working precision `mpmath` checks (`HP_ALL_PASS`), verifying 50-digit algebraic self-consistency and exact 12-decimal-place rounding for all 10 Table 2 constants.
- `tests/test_unbiased_decompositions.py`: `pytest -W error` suite (18 tests covering commuting, non-commuting projector-arbitrary, rank-deficient, near-degenerate, block-coupled non-commuting non-projector, boundary, negative controls, and 5000 random `U(3) x U(3)` trials).
- `lean/`: Pure-`Init` Lean 4.36.0 (`-DwarningAsError=true`, 14 algebraic theorems over `Nat`, `Int`, and `Fin`, zero `sorry`/`admit`/`native_decide`, audited axiom dependencies contained in `{propext, Quot.sound}`, with no `Classical.choice`, `sorryAx`, or compiler-trust axioms).
- `paper/main.tex` and `paper/main.pdf`: Complete self-contained manuscript.

## Environment & Reproduction

Tested with Python 3.12 (`sympy`, `mpmath`, `numpy`, `pytest`) and Lean 4.36.0 (`elan`):

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
pytest -v -W error tests/
cd lean && lake build && lake env lean AuditAxioms.lean
```

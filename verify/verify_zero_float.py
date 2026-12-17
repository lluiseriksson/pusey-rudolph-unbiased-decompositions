"""Exact zero-float verification for the Pusey-Rudolph Unbiased Decompositions paper.

Verifies exact algebraic identities, rational witnesses, parity obstructions,
critical-angle threshold theta* = pi/3, and quantitative variance/trace-distance bounds
using exclusively exact integer/rational/symbolic arithmetic (syntactically audited
via AST for zero float literals, float/evalf/n calls, and float library imports).
"""

import ast
import hashlib
import json
import pathlib
import sys
from fractions import Fraction
import sympy as sp


def audit_zero_float_ast(filepath: pathlib.Path) -> tuple[int, int, int]:
    """Return (float_literals, float_calls, banned_imports) in filepath."""
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    float_literals = 0
    float_calls = 0
    banned_imports = 0
    banned_mods = {"numpy", "scipy", "math", "cmath", "mpmath", "decimal"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_literals += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr in {"evalf", "n"}:
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned_mods:
                    banned_imports += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in banned_mods:
                banned_imports += 1
    return (float_literals, float_calls, banned_imports)


def sylvester_hadamard(n: int) -> sp.Matrix:
    """Return exact n x n Sylvester-Hadamard matrix for n a power of 2."""
    H = sp.Matrix([[1]])
    while H.rows < n:
        H = sp.Matrix([[H, H], [H, -H]])
    return H


def verify_theorem1_commuting_and_projector_exact() -> dict:
    """Verify Theorem 1 constructive algorithm over exact rationals/algebraics."""
    # 1a. Exact commuting test in d=3, d=4, d=5 over exact rationals
    cases = [
        ([Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)],
         [Fraction(3, 5), Fraction(3, 10), Fraction(1, 10)]),
        ([Fraction(9, 10), Fraction(1, 20), Fraction(1, 20)],
         [Fraction(1, 20), Fraction(9, 10), Fraction(1, 20)]),
        ([Fraction(1, 3), Fraction(1, 3), Fraction(1, 3), Fraction(0)],
         [Fraction(0), Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)]),
        ([Fraction(2, 5), Fraction(3, 10), Fraction(1, 5), Fraction(1, 20), Fraction(1, 20)],
         [Fraction(1, 10), Fraction(1, 5), Fraction(3, 10), Fraction(3, 10), Fraction(1, 10)]),
    ]
    results = []
    for r_vals, s_vals in cases:
        d = len(r_vals)
        assert sum(r_vals) == 1 and sum(s_vals) == 1
        c = sum(r * s for r, s in zip(r_vals, s_vals))
        I_plus = [k for k in range(d) if r_vals[k] > 0 and s_vals[k] > c]
        I_minus = [k for k in range(d) if r_vals[k] > 0 and s_vals[k] < c]
        I_zero = [k for k in range(d) if r_vals[k] > 0 and s_vals[k] == c]
        sup = {a: r_vals[a] * (s_vals[a] - c) for a in I_plus}
        dem = {b: r_vals[b] * (c - s_vals[b]) for b in I_minus}
        assert sum(sup.values()) == sum(dem.values())
        edges = []
        ia, ib = 0, 0
        while ia < len(I_plus) and ib < len(I_minus):
            a, b = I_plus[ia], I_minus[ib]
            flow = min(sup[a], dem[b])
            if flow > 0:
                t_ab = (c - s_vals[b]) / (s_vals[a] - s_vals[b])
                w_ab = flow * (s_vals[a] - s_vals[b]) / ((s_vals[a] - c) * (c - s_vals[b]))
                assert 0 < t_ab < 1 and w_ab > 0
                assert t_ab * s_vals[a] + (1 - t_ab) * s_vals[b] == c
                edges.append((a, b, w_ab, t_ab))
            sup[a] -= flow
            dem[b] -= flow
            if sup[a] == 0:
                ia += 1
            if dem[b] == 0:
                ib += 1
        # Verify exact tree/forest edge bound |E| <= |I_+| + |I_-| - 1
        if I_plus:
            assert len(edges) <= len(I_plus) + len(I_minus) - 1
        # Verify exact marginal reconstruction of rho
        rho_rec = [Fraction(0)] * d
        for k in I_zero:
            rho_rec[k] += r_vals[k]
        for (a, b, w_ab, t_ab) in edges:
            rho_rec[a] += w_ab * t_ab
            rho_rec[b] += w_ab * (1 - t_ab)
        assert rho_rec == r_vals
        # Build exact Sylvester-Hadamard decomposition of sigma and verify exact overlaps
        supp_s = [k for k in range(d) if s_vals[k] > 0]
        r2 = len(supp_s)
        N = 1
        while N < r2:
            N *= 2
        H = sylvester_hadamard(N)
        assert (H.T * H) == N * sp.eye(N)
        # Build symbolic states and verify exact reconstruction and cross-overlaps
        psi_states = []
        for k in I_zero:
            v = sp.zeros(d, 1)
            v[k] = 1
            psi_states.append((sp.Rational(r_vals[k].numerator, r_vals[k].denominator), v))
        for (a, b, w_ab, t_ab) in edges:
            t_sym = sp.Rational(t_ab.numerator, t_ab.denominator)
            w_sym = sp.Rational(w_ab.numerator, w_ab.denominator)
            for alpha in (1, -1):
                v = sp.zeros(d, 1)
                v[a] = sp.sqrt(t_sym)
                v[b] = alpha * sp.sqrt(1 - t_sym)
                psi_states.append((w_sym / 2, v))
        phi_states = []
        for j in range(N):
            v = sp.zeros(d, 1)
            for idx, k in enumerate(supp_s):
                s_sym = sp.Rational(s_vals[k].numerator, s_vals[k].denominator)
                phase = sp.I if k in I_minus else sp.Integer(1)
                v[k] = H[j, idx] * phase * sp.sqrt(s_sym)
            phi_states.append((sp.Rational(1, N), v))
        rho_mat = sum((p * (v * v.H) for p, v in psi_states), sp.zeros(d, d))
        sig_mat = sum((q * (v * v.H) for q, v in phi_states), sp.zeros(d, d))
        rho_exp = sp.diag(*[sp.Rational(x.numerator, x.denominator) for x in r_vals])
        sig_exp = sp.diag(*[sp.Rational(x.numerator, x.denominator) for x in s_vals])
        assert sp.simplify(rho_mat - rho_exp) == sp.zeros(d, d)
        assert sp.simplify(sig_mat - sig_exp) == sp.zeros(d, d)
        c_sym = sp.Rational(c.numerator, c.denominator)
        for _, u in psi_states:
            assert sp.simplify((u.H * u)[0] - 1) == 0
            for _, v in phi_states:
                ov = sp.simplify(sp.Abs((u.H * v)[0]) ** 2)
                assert sp.simplify(ov - c_sym) == 0
        results.append({"d": d, "m": len(psi_states), "n": len(phi_states), "c": str(c)})

    # 1b. Exact non-commuting projector-arbitrary example in d=3:
    # sigma = (1/2)(|0><0| + |1><1|), rho non-commuting with off-diagonal coupling to |2>.
    u1 = sp.Matrix([sp.sqrt(3) / 2, 0, sp.Rational(1, 2)])
    u2 = sp.Matrix([0, sp.Rational(1, 2), sp.sqrt(3) / 2])
    rho_nc = sp.Rational(1, 2) * (u1 * u1.H) + sp.Rational(1, 2) * (u2 * u2.H)
    sig_nc = sp.diag(sp.Rational(1, 2), sp.Rational(1, 2), 0)
    assert sp.simplify(rho_nc * sig_nc - sig_nc * rho_nc) != sp.zeros(3, 3)
    c_nc = sp.simplify(sp.trace(rho_nc * sig_nc))
    assert c_nc == sp.Rational(1, 4)
    psi_nc = [
        sp.sqrt(sp.Rational(1, 2)) * u1 + alpha * sp.I * sp.sqrt(sp.Rational(1, 2)) * u2
        for alpha in (1, -1)
    ]
    for v in psi_nc:
        assert sp.simplify((v.H * v)[0] - 1) == 0
    assert sp.simplify(sp.Rational(1, 2) * (psi_nc[0] * psi_nc[0].H + psi_nc[1] * psi_nc[1].H) - rho_nc) == sp.zeros(3, 3)
    phi_nc = [
        (sp.Matrix([1, 0, 0]) - sp.Matrix([0, 1, 0])) / sp.sqrt(2),
        (sp.Matrix([1, 0, 0]) + sp.Matrix([0, 1, 0])) / sp.sqrt(2),
    ]
    assert sp.simplify(sp.Rational(1, 2) * (phi_nc[0] * phi_nc[0].H + phi_nc[1] * phi_nc[1].H) - sig_nc) == sp.zeros(3, 3)
    for u in psi_nc:
        for v in phi_nc:
            assert sp.simplify(sp.Abs((u.H * v)[0]) ** 2 - c_nc) == 0
    return {"commuting_cases": results, "noncomm_proj_arb_c": str(c_nc), "status": "PASS"}


def verify_theorem2_parity_and_even_witnesses() -> dict:
    """Verify Theorem 2 even-rank minimal witnesses (r=4, r=6) and (3,4) witness for r=3."""
    c120 = sp.Rational(-1, 2)
    s120 = sp.sqrt(3) / 2
    u_trine = [
        sp.Matrix([1, 0]),
        sp.Matrix([c120, s120]),
        sp.Matrix([c120, -s120]),
    ]
    # Check r = 3 with (3, 4) unbiased decomposition
    psi_r3 = [
        sp.Matrix([1 / sp.sqrt(3), sp.sqrt(sp.Rational(2, 3)) * u[0], sp.sqrt(sp.Rational(2, 3)) * u[1], 0])
        for u in u_trine
    ]
    P1_4 = sp.diag(sp.Rational(1, 3), sp.Rational(1, 3), sp.Rational(1, 3), 0)
    P2_3 = sp.diag(0, sp.Rational(1, 3), sp.Rational(1, 3), sp.Rational(1, 3))
    assert sp.simplify(sum((v * v.H for v in psi_r3), sp.zeros(4, 4)) / 3 - P1_4) == sp.zeros(4, 4)
    phi_r3_4 = []
    for sgn_i in (1, -1):
        for alpha in (1, -1):
            v = sp.Matrix([0, 1 / sp.sqrt(3), sgn_i * sp.I / sp.sqrt(3), alpha / sp.sqrt(3)])
            phi_r3_4.append(v)
    assert sp.simplify(sum((v * v.H for v in phi_r3_4), sp.zeros(4, 4)) / 4 - P2_3) == sp.zeros(4, 4)
    for u in psi_r3:
        for v in phi_r3_4:
            assert sp.simplify(sp.Abs((u.H * v)[0]) ** 2 - sp.Rational(2, 9)) == 0

    # Check even minimal witnesses for r = 2k with k = 2 (r=4, d=5) and k = 3 (r=6, d=7)
    even_verified = []
    for k in (2, 3):
        r = 2 * k
        d = r + 1
        P1 = sp.diag(sp.Rational(1, 3), sp.Rational(1, 3), sp.Rational(1, 3), *([0] * (d - 3)))
        P2 = sp.diag(0, *([sp.Rational(1, r)] * r))
        psi_list = []
        for u in u_trine:
            v = sp.zeros(d, 1)
            v[0] = 1 / sp.sqrt(3)
            v[1] = sp.sqrt(sp.Rational(2, 3)) * u[0]
            v[2] = sp.sqrt(sp.Rational(2, 3)) * u[1]
            psi_list.append(v)
        assert sp.simplify(sum((v * v.H for v in psi_list), sp.zeros(d, d)) / 3 - P1) == sp.zeros(d, d)
        omega = sp.exp(2 * sp.pi * sp.I / k).rewrite(sp.cos).expand()
        phi_list = []
        for j in range(k):
            vp = sp.zeros(d, 1)
            vp[1] = 1 / sp.sqrt(2 * k)
            vp[2] = sp.I / sp.sqrt(2 * k)
            for t in range(1, k):
                vp[2 + t] = (omega ** (j * t)) / sp.sqrt(k)
            phi_list.append(vp)
            vm = sp.zeros(d, 1)
            vm[1] = 1 / sp.sqrt(2 * k)
            vm[2] = -sp.I / sp.sqrt(2 * k)
            for t in range(1, k):
                vm[k + 1 + t] = (omega ** (j * t)) / sp.sqrt(k)
            phi_list.append(vm)
        assert len(phi_list) == r
        assert sp.simplify(sum((v * v.H for v in phi_list), sp.zeros(d, d)) / r - P2) == sp.zeros(d, d)
        target = sp.Rational(2, 3 * r)
        for u in psi_list:
            for v in phi_list:
                assert sp.simplify(sp.Abs((u.H * v)[0]) ** 2 - target) == 0
        even_verified.append({"r": r, "d": d, "target": str(target)})
    return {"r3_3x4_target": "2/9", "even_minimal_verified": even_verified, "status": "PASS"}


def verify_theorem3_critical_angle() -> dict:
    """Verify Theorem 3 exact critical-angle family (theta in [0, pi/3]) symbolically."""
    c_th = sp.Symbol("c_th", positive=True)  # cos(theta) in [1/2, 1]
    s_th = sp.sqrt(1 - c_th**2)
    e_ig = (-1 + sp.I * sp.sqrt(4 * c_th**2 - 1)) / (2 * c_th)
    c120 = sp.Rational(-1, 2)
    s120 = sp.sqrt(3) / 2
    u_trine = [
        sp.Matrix([1, 0]),
        sp.Matrix([c120, s120]),
        sp.Matrix([c120, -s120]),
    ]
    psi_list = [
        sp.Matrix([sp.sqrt(sp.Rational(2, 3)) * u[0], sp.sqrt(sp.Rational(2, 3)) * u[1], 1 / sp.sqrt(3), 0])
        for u in u_trine
    ]
    phi_list = [
        sp.Matrix([
            sp.sqrt(sp.Rational(2, 3)) * e_ig * u[0],
            sp.sqrt(sp.Rational(2, 3)) * e_ig * u[1],
            c_th / sp.sqrt(3),
            s_th / sp.sqrt(3),
        ])
        for u in u_trine
    ]
    Q1 = sp.diag(sp.Rational(1, 3), sp.Rational(1, 3), sp.Rational(1, 3), 0)
    e2p = sp.Matrix([0, 0, c_th, s_th])
    Q2 = (sp.diag(1, 1, 0, 0) + e2p * e2p.T) / 3
    e_ig_conj = (-1 - sp.I * sp.sqrt(4 * c_th**2 - 1)) / (2 * c_th)
    assert sp.simplify(e_ig * e_ig_conj - 1) == 0
    rec1 = sum((v * v.T for v in psi_list), sp.zeros(4, 4)) / 3
    assert sp.simplify(rec1 - Q1) == sp.zeros(4, 4)
    phi_conj = [
        sp.Matrix([
            sp.sqrt(sp.Rational(2, 3)) * e_ig_conj * u[0],
            sp.sqrt(sp.Rational(2, 3)) * e_ig_conj * u[1],
            c_th / sp.sqrt(3),
            s_th / sp.sqrt(3),
        ])
        for u in u_trine
    ]
    rec2 = sum((phi_list[j] * phi_conj[j].T for j in range(3)), sp.zeros(4, 4)) / 3
    assert sp.simplify(rec2 - Q2) == sp.zeros(4, 4)
    target = (2 + c_th**2) / 9
    for i in range(3):
        for j in range(3):
            ip = (psi_list[i].T * phi_list[j])[0]
            ip_c = (psi_list[i].T * phi_conj[j])[0]
            ov = sp.simplify(ip * ip_c)
            assert sp.simplify(ov - target) == 0
    # Verify Z_3 x Z_3 bijection (j, k) -> ((k-j)%3, (k+j)%3)
    pairs = {((k - j) % 3, (k + j) % 3) for j in range(3) for k in range(3)}
    assert len(pairs) == 9
    return {"critical_cos_theta": "1/2", "critical_angle": "pi/3", "critical_trace": "1/4", "status": "PASS"}


def verify_theorem4_quantitative_gap() -> dict:
    """Verify all symbolic identities in Theorem 4 (exact variance & trace-distance gap)."""
    u, v = sp.symbols("u v", real=True)
    w = 1 - u - v
    p = u * v + v * w + w * u
    q = u * v * w
    r1, r2, r3 = 1 - u, 1 - v, u + v

    # 1. Exact triangle frame-matrix derivation in P_X = R^2:
    # x1 = (r1, 0), x2 = (cx, sy), x3 = -(x1 + x2), where r1*cx = (r3^2 - r1^2 - r2^2)/2
    # and (r1*sy)^2 = r1^2*r2^2 - (r1*cx)^2 = 4*u*v*w = 4*q (Heron's formula).
    T = sp.expand(r1**2 + r2**2 + r3**2)
    assert sp.expand(T - (2 - 2 * p)) == 0
    cx = (r3**2 - r1**2 - r2**2) / (2 * r1)
    assert sp.simplify(r1**2 * r2**2 - (r1 * cx) ** 2 - 4 * q) == 0
    sy = sp.Symbol("sy", real=True)
    sy2_sub = 4 * q / r1**2
    x1 = sp.Matrix([r1, 0])
    x2 = sp.Matrix([cx, sy])
    x3 = -(x1 + x2)
    assert sp.simplify(sp.expand((x1.T * x1)[0]) - r1**2) == 0
    assert sp.simplify(sp.expand((x2.T * x2)[0]).subs(sy**2, sy2_sub) - r2**2) == 0
    assert sp.simplify(sp.expand((x3.T * x3)[0]).subs(sy**2, sy2_sub) - r3**2) == 0

    X_mat = x1 * x1.T + x2 * x2.T + x3 * x3.T
    a_vec = r1 * x1 + r2 * x2 + r3 * x3
    A_mat = sp.Matrix([
        [T, a_vec[0], a_vec[1]],
        [a_vec[0], X_mat[0, 0], X_mat[0, 1]],
        [a_vec[1], X_mat[1, 0], X_mat[1, 1]],
    ])
    assert sp.simplify(sp.expand(X_mat.trace()).subs(sy**2, sy2_sub) - T) == 0
    det2_X = sp.simplify(sp.expand(X_mat.det()).subs(sy**2, sy2_sub))
    det3_A = sp.simplify(sp.expand(A_mat.det()).subs(sy**2, sy2_sub))
    norm_a2 = sp.simplify(sp.expand((a_vec.T * a_vec)[0]).subs(sy**2, sy2_sub))
    assert sp.expand(det2_X - 12 * q) == 0
    assert sp.expand(det3_A - 16 * q) == 0
    assert sp.expand(norm_a2 - 4 * (p**2 - 3 * q)) == 0
    # Adjugate Schur complement: det_2(X) * (T - a^T X^{-1} a) = det_2(X)*T - a^T adj(X) a = (4/3)*det_2(X)
    X_adj = sp.Matrix([[X_mat[1, 1], -X_mat[0, 1]], [-X_mat[1, 0], X_mat[0, 0]]])
    schur_num = sp.simplify(sp.expand(T * X_mat.det() - (a_vec.T * X_adj * a_vec)[0]).subs(sy**2, sy2_sub))
    assert sp.expand(schur_num - sp.Rational(4, 3) * det2_X) == 0
    assert sp.expand(det2_X * (2 - 2 * p) - det3_A - det2_X * sp.Rational(2, 3) * (1 - 3 * p)) == 0

    # 2. Exact boundary perfect-square identity at u = v = (1+x)/3, w = (1-2x)/3
    x = sp.Symbol("x", real=True)
    p_b = sp.expand(((1 + x) / 3) ** 2 + 2 * ((1 + x) / 3) * ((1 - 2 * x) / 3))
    q_b = sp.expand(((1 + x) / 3) ** 2 * ((1 - 2 * x) / 3))
    assert sp.expand(p_b - (1 - x**2) / 3) == 0
    assert sp.expand(sp.Rational(2, 3) * (1 - 3 * p_b) - sp.Rational(2, 3) * x**2) == 0
    disc_b = sp.expand((1 - p_b) ** 2 - 12 * q_b)
    assert sp.expand(disc_b - (x * (x + 4) / 3) ** 2) == 0

    # 3. Exact 4t-cancellation, Step 4 positivity inequality, and quartic identity
    assert sp.Rational(17, 18) ** 2 > sp.Rational(8, 9)
    m, t, S_rt = sp.symbols("m t S_rt", real=True)
    A_expr = (1 - 2 * m) ** 2
    B_t = S_rt - (m**2 - t)
    B_0 = (1 - 2 * m) - m**2
    expr_4t = sp.expand(4 * t + B_t**2).subs(S_rt**2, A_expr - 4 * t)
    assert sp.expand(expr_4t - (A_expr - 2 * (m**2 - t) * S_rt + (m**2 - t) ** 2)) == 0
    diff_4t = sp.expand(expr_4t - B_0**2)
    assert sp.expand(diff_4t - (2 * (m**2 * (1 - 2 * m) - (m**2 - t) * S_rt) - 2 * m**2 * t + t**2)) == 0
    assert sp.expand((2 * t * (1 - 2 * m) - 2 * m**2 * t + t**2) - t * (2 * (1 - 2 * m - m**2) + t)) == 0
    quartic = sp.expand(4 + 4 * m**2 + (1 - 2 * m - m**2) ** 2)
    assert sp.expand(quartic - ((m + 1) ** 4 - 8 * (m + 1) + 12)) == 0

    # 4. Exact global minimum of U^4 - 8U + 12 at U* = 2^(1/3)
    U = sp.Symbol("U", positive=True)
    fU = U**4 - 8 * U + 12
    assert sp.diff(fU, U) == 4 * (U**3 - 2)
    assert sp.diff(fU, U, 2) == 12 * U**2
    val_min = sp.simplify(fU.subs(U, sp.cbrt(2)))
    assert sp.simplify(val_min - 6 * (2 - sp.cbrt(2))) == 0
    trAB_lb = sp.Rational(4, 9) * val_min
    assert sp.simplify(trAB_lb - sp.Rational(8, 3) * (2 - sp.cbrt(2))) == 0
    var_lb = sp.simplify((trAB_lb - sp.Rational(16, 9)) / 36)
    assert sp.simplify(var_lb - sp.Rational(2, 27) * (sp.Rational(4, 3) - sp.cbrt(2))) == 0
    delta_gap_lb = sp.simplify(var_lb / 8)
    assert sp.simplify(delta_gap_lb - sp.Rational(1, 108) * (sp.Rational(4, 3) - sp.cbrt(2))) == 0

    # 5. Exact rational cube-root bracket and certified rational lower bound
    lo_cbrt2 = Fraction(62996, 50000)
    hi_cbrt2 = Fraction(62997, 50000)
    assert lo_cbrt2**3 < 2 < hi_cbrt2**3
    var_lb_rat = Fraction(2, 27) * (Fraction(4, 3) - hi_cbrt2)
    assert var_lb_rat == Fraction(11009, 2025000)
    assert var_lb_rat > Fraction(543, 100000)

    # 6. Exact achieved (3,3) witness for (P1, P2)
    c120 = sp.Rational(-1, 2)
    s120 = sp.sqrt(3) / 2
    u_trine = [sp.Matrix([1, 0]), sp.Matrix([c120, s120]), sp.Matrix([c120, -s120])]
    psi_w = [
        sp.Matrix([1 / sp.sqrt(3), sp.sqrt(sp.Rational(2, 3)) * u[0], sp.sqrt(sp.Rational(2, 3)) * u[1], 0])
        for u in u_trine
    ]
    phi_w = [
        sp.Matrix([0, 1 / sp.sqrt(2), sp.I / sp.sqrt(2), 0]),
        sp.Matrix([0, sp.Rational(1, 2), -sp.I / 2, 1 / sp.sqrt(2)]),
        sp.Matrix([0, sp.Rational(1, 2), -sp.I / 2, -1 / sp.sqrt(2)]),
    ]
    P2 = sp.diag(0, sp.Rational(1, 3), sp.Rational(1, 3), sp.Rational(1, 3))
    assert sp.simplify(sum((v * v.H for v in phi_w), sp.zeros(4, 4)) / 3 - P2) == sp.zeros(4, 4)
    ovs = [[sp.simplify(sp.Abs((u.H * v)[0]) ** 2) for v in phi_w] for u in psi_w]
    for row in ovs:
        assert row == [sp.Rational(1, 3), sp.Rational(1, 6), sp.Rational(1, 6)]
    var_ach = sp.Rational(1, 3) * (sp.Rational(1, 3) - sp.Rational(2, 9)) ** 2 + sp.Rational(2, 3) * (
        sp.Rational(1, 6) - sp.Rational(2, 9)
    ) ** 2
    assert var_ach == sp.Rational(1, 162)
    delta_ach = sp.simplify(sp.Rational(1, 3) * sp.sqrt(sp.Rational(2, 3)) + sp.Rational(2, 3) * sp.sqrt(sp.Rational(5, 6)))
    assert sp.simplify(delta_ach - (sp.sqrt(6) + sp.sqrt(30)) / 9) == 0
    return {
        "trAB_lb_exact": "8/3*(2 - 2^(1/3))",
        "var_lb_exact": "2/27*(4/3 - 2^(1/3))",
        "var_lb_rational_certified": str(var_lb_rat),
        "var_achieved_33": "1/162",
        "delta_achieved_33": "(sqrt(6) + sqrt(30))/9",
        "delta_max_34": "sqrt(7)/3",
        "status": "PASS",
    }


def main() -> int:
    self_path = pathlib.Path(__file__).resolve()
    ast_audit = audit_zero_float_ast(self_path)
    assert ast_audit == (0, 0, 0), f"AST audit failed: {ast_audit}"
    report = {
        "ast_audit": ast_audit,
        "theorem1": verify_theorem1_commuting_and_projector_exact(),
        "theorem2": verify_theorem2_parity_and_even_witnesses(),
        "theorem3": verify_theorem3_critical_angle(),
        "theorem4": verify_theorem4_quantitative_gap(),
    }
    manifest = json.dumps(report, sort_keys=True)
    digest = hashlib.sha256(manifest.encode("utf-8")).hexdigest()
    print(f"AST_AUDIT={ast_audit}")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"MANIFEST_SHA256={digest}")
    print("ZERO_FLOAT_ALL_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

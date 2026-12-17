"""50-digit mpmath precision verification for Pusey-Rudolph Unbiased Decompositions.

Works at 60 decimal digits in mpmath, asserts 50-digit algebraic self-consistency checks,
and asserts exact 12-decimal-place rounding for all 10 constants reported in Table 2.
"""

import sys
import mpmath as mp

mp.mp.dps = 60  # work at 60 digits, assert to 50+ digits


TABLE2_EXPECTED_12DP = {
    "theta_star": "1.047197551197",
    "x_star": "0.259921049895",
    "trAB_lb": "1.973543866947",
    "var_lb": "0.005437946921",
    "var_lb_rat": "0.005436543210",
    "var_ach": "0.006172839506",
    "delta_max": "0.881917103688",
    "delta_gap_lb": "0.000679743365",
    "delta_ub": "0.881237360323",
    "delta_ach": "0.880746146426",
}


def assert_exact_12dp(name: str, val: mp.mpf, expected: str) -> None:
    """Assert that val rounds to exact 12-decimal-place string expected."""
    scaled_expected = int(expected.replace(".", ""))
    scaled_actual = int(mp.nint(val * mp.mpf("1e12")))
    assert scaled_actual == scaled_expected, (
        f"12-dp mismatch for {name}: actual={mp.nstr(val, 20)}, expected={expected}"
    )
    assert abs(val - mp.mpf(expected)) < mp.mpf("0.5e-12")


def check_table2_and_theorem4_constants() -> dict:
    theta_star = mp.pi / 3
    cbrt2 = mp.cbrt(2)
    x_star = cbrt2 - 1
    trAB_lb = mp.mpf(8) / 3 * (2 - cbrt2)
    var_lb = mp.mpf(2) / 27 * (mp.mpf(4) / 3 - cbrt2)
    var_lb_rat = mp.mpf(11009) / 2025000
    var_ach = mp.mpf(1) / 162
    delta_max = mp.sqrt(7) / 3
    delta_gap_lb = var_lb / 8
    delta_ub = delta_max - delta_gap_lb
    delta_ach = (mp.sqrt(6) + mp.sqrt(30)) / 9

    # 50-digit algebraic self-consistency checks
    assert abs(mp.cos(theta_star) - mp.mpf(1) / 2) < mp.mpf("1e-55")
    assert abs((2 + mp.cos(theta_star) ** 2) / 9 - mp.mpf(1) / 4) < mp.mpf("1e-55")
    assert abs(cbrt2**3 - 2) < mp.mpf("1e-55")
    assert abs(var_lb_rat - mp.mpf(2) / 27 * (mp.mpf(4) / 3 - mp.mpf(62997) / 50000)) < mp.mpf("1e-55")
    assert trAB_lb > mp.mpf(16) / 9
    assert var_lb_rat < var_lb < var_ach
    assert delta_ach < delta_ub < delta_max

    # Check x* = cbrt(2) - 1 minimizes P(x) = (4/9)*(x^4 + 4x^3 + 6x^2 - 4x + 5)
    P_xstar = mp.mpf(4) / 9 * (x_star**4 + 4 * x_star**3 + 6 * x_star**2 - 4 * x_star + 5)
    assert abs(P_xstar - trAB_lb) < mp.mpf("1e-55")

    # Check Taylor strong-concavity bound at 101 grid points for c = 2/9
    c = mp.mpf(2) / 9
    for k in range(0, 101):
        t = mp.mpf(k) / 100
        lhs = mp.sqrt(1 - t)
        rhs = mp.sqrt(1 - c) - (t - c) / (2 * mp.sqrt(1 - c)) - (t - c) ** 2 / 8
        assert lhs <= rhs + mp.mpf("1e-55")

    values = {
        "theta_star": theta_star,
        "x_star": x_star,
        "trAB_lb": trAB_lb,
        "var_lb": var_lb,
        "var_lb_rat": var_lb_rat,
        "var_ach": var_ach,
        "delta_max": delta_max,
        "delta_gap_lb": delta_gap_lb,
        "delta_ub": delta_ub,
        "delta_ach": delta_ach,
    }
    for key, expected_str in TABLE2_EXPECTED_12DP.items():
        assert_exact_12dp(key, values[key], expected_str)

    return {k: mp.nstr(v, 20) for k, v in values.items()}


def check_theorem3_angle_family_hp() -> None:
    """Verify explicit (3,3) unbiased decomposition at 50 digits for multiple theta in [0, pi/3]."""
    c120 = mp.mpf(-1) / 2
    s120 = mp.sqrt(3) / 2
    u_trine = [mp.matrix([1, 0]), mp.matrix([c120, s120]), mp.matrix([c120, -s120])]
    angles = [mp.mpf(0), mp.pi / 12, mp.pi / 6, mp.pi / 4, mp.pi / 3]
    for th in angles:
        c_th = mp.cos(th)
        s_th = mp.sin(th)
        e_ig = (-1 + mp.j * mp.sqrt(max(mp.mpf(0), 4 * c_th**2 - 1))) / (2 * c_th)
        assert abs(abs(e_ig) - 1) < mp.mpf("1e-55")
        psi = [
            mp.matrix([mp.sqrt(mp.mpf(2) / 3) * u[0], mp.sqrt(mp.mpf(2) / 3) * u[1], 1 / mp.sqrt(3), 0])
            for u in u_trine
        ]
        phi = [
            mp.matrix([
                mp.sqrt(mp.mpf(2) / 3) * e_ig * u[0],
                mp.sqrt(mp.mpf(2) / 3) * e_ig * u[1],
                c_th / mp.sqrt(3),
                s_th / mp.sqrt(3),
            ])
            for u in u_trine
        ]
        tgt = (2 + c_th**2) / 9
        for i in range(3):
            for j in range(3):
                ip = sum(mp.conj(psi[i][a]) * phi[j][a] for a in range(4))
                assert abs(abs(ip) ** 2 - tgt) < mp.mpf("1e-52")


def check_theorem2_even_family_hp() -> None:
    """Verify Theorem 2 explicit minimal (3, 2k) decompositions at 50 digits for k=2,3,4,5."""
    c120 = mp.mpf(-1) / 2
    s120 = mp.sqrt(3) / 2
    u_trine = [mp.matrix([1, 0]), mp.matrix([c120, s120]), mp.matrix([c120, -s120])]
    for k in (2, 3, 4, 5):
        r = 2 * k
        d = r + 1
        psi = []
        for u in u_trine:
            v = mp.zeros(d, 1)
            v[0] = 1 / mp.sqrt(3)
            v[1] = mp.sqrt(mp.mpf(2) / 3) * u[0]
            v[2] = mp.sqrt(mp.mpf(2) / 3) * u[1]
            psi.append(v)
        omega = mp.exp(2 * mp.pi * mp.j / k)
        phi = []
        for j in range(k):
            vp = mp.zeros(d, 1)
            vp[1] = 1 / mp.sqrt(2 * k)
            vp[2] = mp.j / mp.sqrt(2 * k)
            for t in range(1, k):
                vp[2 + t] = (omega ** (j * t)) / mp.sqrt(k)
            phi.append(vp)
            vm = mp.zeros(d, 1)
            vm[1] = 1 / mp.sqrt(2 * k)
            vm[2] = -mp.j / mp.sqrt(2 * k)
            for t in range(1, k):
                vm[k + 1 + t] = (omega ** (j * t)) / mp.sqrt(k)
            phi.append(vm)
        P2_rec = mp.zeros(d, d)
        for v in phi:
            for a in range(d):
                for b in range(d):
                    P2_rec[a, b] += v[a] * mp.conj(v[b]) / r
        for a in range(d):
            for b in range(d):
                exp_val = mp.mpf(1) / r if (a == b and a >= 1) else mp.mpf(0)
                assert abs(P2_rec[a, b] - exp_val) < mp.mpf("1e-52")
        tgt = mp.mpf(2) / (3 * r)
        for u in psi:
            for v in phi:
                ip = sum(mp.conj(u[a]) * v[a] for a in range(d))
                assert abs(abs(ip) ** 2 - tgt) < mp.mpf("1e-52")


def main() -> int:
    consts = check_table2_and_theorem4_constants()
    check_theorem3_angle_family_hp()
    check_theorem2_even_family_hp()
    for k, v in consts.items():
        print(f"{k} = {v}")
    print("HP_ALL_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

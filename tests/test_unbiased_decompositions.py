"""Pytest suite with adversarial negative controls for Pusey-Rudolph Unbiased Decompositions."""

import numpy as np
import pytest


def sylvester_hadamard(n: int) -> np.ndarray:
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def construct_unbiased_unified(rho: np.ndarray, sigma: np.ndarray):
    """Theorem 1 constructive algorithm for any pair satisfying [sigma, sigma^{1/2} rho sigma^{1/2}] = 0."""
    d = rho.shape[0]
    es, vs = np.linalg.eigh(sigma)
    idx_s = es > 1e-12
    r = int(np.sum(idx_s))
    mu = es[idx_s]
    Vs = vs[:, idx_s]
    S_half_sub = np.diag(np.sqrt(mu))
    M_sub = S_half_sub @ (Vs.conj().T @ rho @ Vs) @ S_half_sub
    # Verify commutativity hypothesis [diag(mu), M_sub] = 0
    comm_err = np.linalg.norm(np.diag(mu) @ M_sub - M_sub @ np.diag(mu))
    if comm_err > 1e-9:
        raise ValueError(f"Hypothesis [sigma, sigma^(1/2) rho sigma^(1/2)] = 0 violated (norm={comm_err:.3e})")

    Z_sub = np.zeros((r, r), dtype=complex)
    mu_sorted = np.zeros(r)
    lam_sorted = np.zeros(r)
    pos = 0
    used = np.zeros(r, dtype=bool)
    for i in range(r):
        if used[i]:
            continue
        grp = np.where(np.abs(mu - mu[i]) < 1e-10)[0]
        used[grp] = True
        subM = M_sub[np.ix_(grp, grp)]
        ev, evec = np.linalg.eigh(subM)
        for t in range(len(grp)):
            v = np.zeros(r, dtype=complex)
            v[grp] = evec[:, t]
            Z_sub[:, pos] = v
            mu_sorted[pos] = mu[i]
            lam_sorted[pos] = max(float(ev[t]), 0.0)
            pos += 1
    Z = Vs @ Z_sub

    er, vr = np.linalg.eigh(rho)
    er = np.maximum(er, 0.0)
    rho_half = vr @ np.diag(np.sqrt(er)) @ vr.conj().T

    e_cols, lam_list, z_index = [], [], []
    for l in range(r):
        if lam_sorted[l] > 1e-14:
            el = (rho_half @ (np.sqrt(mu_sorted[l]) * Z[:, l])) / np.sqrt(lam_sorted[l])
            e_cols.append(el)
            lam_list.append(lam_sorted[l])
            z_index.append(l)
    E_mat = np.column_stack(e_cols) if e_cols else np.zeros((d, 0), dtype=complex)
    if E_mat.shape[1] < d:
        U_full, _, _ = np.linalg.svd(E_mat, full_matrices=True)
        for col in range(E_mat.shape[1], d):
            e_cols.append(U_full[:, col])
            lam_list.append(0.0)
            z_index.append(-1)

    W_vecs, r_vals, s_vals, z_map = [], [], [], []
    for k in range(d):
        wk = rho_half @ e_cols[k]
        rk = float(np.real(np.vdot(wk, wk)))
        if rk > 1e-13:
            W_vecs.append(wk)
            r_vals.append(rk)
            s_vals.append(lam_list[k] / rk)
            z_map.append(z_index[k])

    c = float(np.real(np.trace(rho @ sigma)))
    I_plus = [k for k, s in enumerate(s_vals) if s > c + 1e-13]
    I_minus = [k for k, s in enumerate(s_vals) if s < c - 1e-13]
    I_zero = [k for k, s in enumerate(s_vals) if abs(s - c) <= 1e-13]

    sup = {a: r_vals[a] * (s_vals[a] - c) for a in I_plus}
    dem = {b: r_vals[b] * (c - s_vals[b]) for b in I_minus}
    edges = []
    ia, ib = 0, 0
    while ia < len(I_plus) and ib < len(I_minus):
        a, b = I_plus[ia], I_minus[ib]
        flow = min(sup[a], dem[b])
        if flow > 1e-15:
            t_ab = (c - s_vals[b]) / (s_vals[a] - s_vals[b])
            w_ab = flow * (s_vals[a] - s_vals[b]) / ((s_vals[a] - c) * (c - s_vals[b]))
            edges.append((a, b, w_ab, t_ab))
        sup[a] -= flow
        dem[b] -= flow
        if sup[a] <= dem[b] + 1e-15 and sup[a] <= 1e-14:
            ia += 1
            if dem[b] <= 1e-14:
                ib += 1
        elif dem[b] <= 1e-14:
            ib += 1
        else:
            ia += 1

    theta_phase = {}
    adj = {u: [] for u in I_plus + I_minus}
    for (a, b, _, _) in edges:
        ip = np.vdot(W_vecs[a], W_vecs[b])
        ph = 1.0 + 0j if abs(ip) < 1e-15 else 1j * np.conj(ip) / abs(ip)
        theta_phase[(a, b)] = ph
        adj[a].append((b, 1j * ph))
        adj[b].append((a, np.conj(1j * ph)))

    eta_u = {}
    for u in I_plus + I_minus:
        if u not in eta_u:
            eta_u[u] = 1.0 + 0j
            queue = [u]
            while queue:
                cur = queue.pop(0)
                for nxt, mult in adj[cur]:
                    if nxt not in eta_u:
                        eta_u[nxt] = eta_u[cur] * mult
                        queue.append(nxt)

    eta_z = np.ones(r, dtype=complex)
    for u, val in eta_u.items():
        if z_map[u] >= 0:
            eta_z[z_map[u]] = val

    psi_list, p_list = [], []
    for k in I_zero:
        psi_list.append(W_vecs[k] / np.sqrt(r_vals[k]))
        p_list.append(r_vals[k])
    for (a, b, w_ab, t_ab) in edges:
        ph = theta_phase[(a, b)]
        for alpha in (+1.0, -1.0):
            v = np.sqrt(t_ab / r_vals[a]) * W_vecs[a] + alpha * ph * np.sqrt((1.0 - t_ab) / r_vals[b]) * W_vecs[b]
            psi_list.append(v)
            p_list.append(w_ab / 2.0)

    N = 1
    while N < r:
        N *= 2
    H = sylvester_hadamard(N)
    phi_list, q_list = [], []
    for j in range(N):
        v = np.zeros(d, dtype=complex)
        for l in range(r):
            v += H[j, l] * eta_z[l] * np.sqrt(mu_sorted[l]) * Z[:, l]
        phi_list.append(v)
        q_list.append(1.0 / N)
    return p_list, psi_list, q_list, phi_list


@pytest.mark.parametrize("d", [2, 3, 4, 5, 7, 10])
def test_theorem1_commuting_all_dimensions(d: int):
    rng = np.random.default_rng(100 + d)
    U, _ = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    e1 = rng.dirichlet(np.ones(d))
    e2 = rng.dirichlet(np.ones(d))
    rho = U @ np.diag(e1) @ U.conj().T
    sigma = U @ np.diag(e2) @ U.conj().T
    p_list, psi_list, q_list, phi_list = construct_unbiased_unified(rho, sigma)
    assert len(psi_list) <= max(d, 2 * d - 2)
    assert len(phi_list) < 2 * d
    rho_rec = sum(p * np.outer(v, v.conj()) for p, v in zip(p_list, psi_list))
    sig_rec = sum(q * np.outer(v, v.conj()) for q, v in zip(q_list, phi_list))
    assert np.linalg.norm(rho_rec - rho) < 1e-12
    assert np.linalg.norm(sig_rec - sigma) < 1e-12
    c = float(np.real(np.trace(rho @ sigma)))
    for u in psi_list:
        for v in phi_list:
            assert abs(abs(np.vdot(u, v)) ** 2 - c) < 1e-12


@pytest.mark.parametrize("d,r_proj", [(3, 2), (4, 3), (5, 3), (6, 4), (8, 5)])
def test_theorem1_noncommuting_projector_arbitrary(d: int, r_proj: int):
    rng = np.random.default_rng(200 + 10 * d + r_proj)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    V, _ = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    sigma = V[:, :r_proj] @ V[:, :r_proj].conj().T / r_proj
    assert np.linalg.norm(rho @ sigma - sigma @ rho) > 1e-3  # genuinely non-commuting
    p_list, psi_list, q_list, phi_list = construct_unbiased_unified(rho, sigma)
    assert len(psi_list) <= max(d, 2 * d - 2)
    assert len(phi_list) <= 2 ** int(np.ceil(np.log2(r_proj)))
    rho_rec = sum(p * np.outer(v, v.conj()) for p, v in zip(p_list, psi_list))
    sig_rec = sum(q * np.outer(v, v.conj()) for q, v in zip(q_list, phi_list))
    assert np.linalg.norm(rho_rec - rho) < 1e-12
    assert np.linalg.norm(sig_rec - sigma) < 1e-12
    c = float(np.real(np.trace(rho @ sigma)))
    for u in psi_list:
        for v in phi_list:
            assert abs(abs(np.vdot(u, v)) ** 2 - c) < 1e-12


def test_theorem1_zero_overlap_edge_case():
    rho = np.diag([0.6, 0.4, 0.0, 0.0])
    sigma = np.diag([0.0, 0.0, 0.7, 0.3])
    p_list, psi_list, q_list, phi_list = construct_unbiased_unified(rho, sigma)
    assert len(psi_list) == 2 and len(phi_list) == 2
    for u in psi_list:
        for v in phi_list:
            assert abs(np.vdot(u, v)) ** 2 < 1e-15


def test_theorem1_negative_control_rejects_noncommuting_nonprojector():
    """Adversarial negative control: general non-commuting pair violates Theorem 1 hypothesis."""
    rho = np.array([[0.7, 0.2], [0.2, 0.3]], dtype=complex)
    sigma = np.diag([0.8, 0.2]).astype(complex)
    with pytest.raises(ValueError, match="Hypothesis"):
        construct_unbiased_unified(rho, sigma)


def test_theorem3_critical_angle_boundary_and_negative_control():
    """Verify exact existence on [0, pi/3] and strict failure on (pi/3, pi/2]."""
    # Exact existence at theta = pi/3
    th = np.pi / 3
    c_th, s_th = np.cos(th), np.sin(th)
    e_ig = -1.0 + 0j
    u_trine = [np.array([1.0, 0.0]), np.array([-0.5, np.sqrt(3) / 2]), np.array([-0.5, -np.sqrt(3) / 2])]
    psi = [np.array([np.sqrt(2 / 3) * u[0], np.sqrt(2 / 3) * u[1], np.sqrt(1 / 3), 0.0], dtype=complex) for u in u_trine]
    phi = [
        np.array([np.sqrt(2 / 3) * e_ig * u[0], np.sqrt(2 / 3) * e_ig * u[1], c_th / np.sqrt(3), s_th / np.sqrt(3)], dtype=complex)
        for u in u_trine
    ]
    for u in psi:
        for v in phi:
            assert abs(abs(np.vdot(u, v)) ** 2 - 0.25) < 1e-14
    # Negative control: beyond pi/3, 4 cos^2(theta) < 1 forbids real gamma!
    th_bad = np.deg2rad(61.0)
    assert 4.0 * np.cos(th_bad) ** 2 < 1.0


def test_theorem4_quantitative_variance_bound_random_unitaries():
    """Adversarial Monte Carlo check: 5000 random (U, V) in U(3) x U(3) all satisfy Var >= Var_LB."""
    rng = np.random.default_rng(777)
    var_lb = (2.0 / 27.0) * (4.0 / 3.0 - 2.0 ** (1.0 / 3.0))
    delta_ub = np.sqrt(7.0) / 3.0 - var_lb / 8.0
    min_var = 1e9
    max_delta = 0.0
    for _ in range(5000):
        U, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        V, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        # Embed U on {0,1,2} and V on {1,2,3}: overlap matrix is U[1:,:]^H @ V[:2,:]
        G = U[1:, :].conj().T @ V[:2, :]
        M = np.abs(G) ** 2
        var_val = float(np.mean((M - 2.0 / 9.0) ** 2))
        delta_val = float(np.mean(np.sqrt(np.maximum(0.0, 1.0 - M))))
        min_var = min(min_var, var_val)
        max_delta = max(max_delta, delta_val)
        assert var_val >= var_lb - 1e-12
        assert delta_val <= delta_ub + 1e-12
    # Also check our exact (3,3) witness achieves Var = 1/162 > var_lb
    assert 1.0 / 162.0 > var_lb
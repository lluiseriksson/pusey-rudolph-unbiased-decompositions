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
    r2 = int(np.sum(idx_s))
    mu = es[idx_s]
    Vs = vs[:, idx_s]
    S_half_sub = np.diag(np.sqrt(mu))
    M_sub = S_half_sub @ (Vs.conj().T @ rho @ Vs) @ S_half_sub
    # Verify commutativity hypothesis [diag(mu), M_sub] = 0
    comm_err = np.linalg.norm(np.diag(mu) @ M_sub - M_sub @ np.diag(mu))
    if comm_err > 1e-9:
        raise ValueError(f"Hypothesis [sigma, sigma^(1/2) rho sigma^(1/2)] = 0 violated (norm={comm_err:.3e})")

    er, vr = np.linalg.eigh(rho)
    idx_r = er > 1e-12
    r1 = int(np.sum(idx_r))
    er_pos = er[idx_r]
    Vr = vr[:, idx_r]

    c = float(np.real(np.trace(rho @ sigma)))
    if c <= 1e-14:
        # Orthogonal supports: spectral decompositions are immediately unbiased with m = r1, n = r2.
        p_list = [float(x) for x in er_pos]
        psi_list = [Vr[:, k] for k in range(r1)]
        q_list = [float(x) for x in mu]
        phi_list = [Vs[:, l] for l in range(r2)]
        return p_list, psi_list, q_list, phi_list

    # Disjoint consecutive eigenvalue clustering on sorted mu (eigh returns ascending order)
    Z_sub = np.zeros((r2, r2), dtype=complex)
    mu_sorted = np.zeros(r2)
    lam_sorted = np.zeros(r2)
    pos = 0
    i = 0
    while i < r2:
        j = i + 1
        while j < r2 and (mu[j] - mu[j - 1]) < 1e-12:
            j += 1
        grp = np.arange(i, j)
        subM = M_sub[np.ix_(grp, grp)]
        ev, evec = np.linalg.eigh(subM)
        for t in range(len(grp)):
            v = np.zeros(r2, dtype=complex)
            v[grp] = evec[:, t]
            Z_sub[:, pos] = v
            mu_sorted[pos] = float(np.real(np.vdot(v, mu * v)))
            lam_sorted[pos] = max(float(ev[t]), 0.0)
            pos += 1
        i = j
    Z = Vs @ Z_sub

    # Construct orthonormal basis {e_k} strictly inside supp(rho) ~= C^{r1}
    sqrt_er = np.sqrt(er_pos)
    rho_half_sub = Vr @ np.diag(sqrt_er)
    e_coords, lam_list, z_index = [], [], []
    for l in range(r2):
        if lam_sorted[l] > 1e-14:
            el_coord = (sqrt_er * (Vr.conj().T @ (np.sqrt(mu_sorted[l]) * Z[:, l]))) / np.sqrt(lam_sorted[l])
            e_coords.append(el_coord)
            lam_list.append(lam_sorted[l])
            z_index.append(l)
    E_sub = np.column_stack(e_coords) if e_coords else np.zeros((r1, 0), dtype=complex)
    if E_sub.shape[1] < r1:
        U_sub, _, _ = np.linalg.svd(E_sub, full_matrices=True)
        for col in range(E_sub.shape[1], r1):
            e_coords.append(U_sub[:, col])
            lam_list.append(0.0)
            z_index.append(-1)

    W_vecs, nu_vals, s_vals, z_map = [], [], [], []
    for k in range(r1):
        wk = rho_half_sub @ e_coords[k]
        nuk = float(np.real(np.vdot(wk, wk)))
        W_vecs.append(wk)
        nu_vals.append(nuk)
        s_vals.append(lam_list[k] / nuk)
        z_map.append(z_index[k])

    # Compute centered deviations ds_k = s_k - c_eff with compensated shift so sum(nu_k * ds_k) = 0 to relative eps_mach
    c_eff = float(sum(nu * s for nu, s in zip(nu_vals, s_vals)))
    ds = [s - c_eff for s in s_vals]
    ds_shift = float(sum(nu * d_val for nu, d_val in zip(nu_vals, ds))) / float(sum(nu_vals))
    ds = [d_val - ds_shift for d_val in ds]
    tol_s = 1e-12
    I_plus = [k for k, d_val in enumerate(ds) if d_val > tol_s]
    I_minus = [k for k, d_val in enumerate(ds) if d_val < -tol_s]
    I_zero = [k for k, d_val in enumerate(ds) if abs(d_val) <= tol_s]
    if not I_plus or not I_minus:
        I_zero = list(range(r1))
        I_plus, I_minus = [], []
    else:
        # Re-center active vertices I_plus U I_minus so sum(sup) == sum(dem) to O(eps_mach * max |ds|)
        active = I_plus + I_minus
        act_shift = float(sum(nu_vals[k] * ds[k] for k in active)) / float(sum(nu_vals[k] for k in active))
        for k in active:
            ds[k] -= act_shift

    sup = {a: nu_vals[a] * ds[a] for a in I_plus}
    dem = {b: nu_vals[b] * (-ds[b]) for b in I_minus}
    edges = []
    ia, ib = 0, 0
    while ia < len(I_plus) and ib < len(I_minus):
        a, b = I_plus[ia], I_minus[ib]
        if sup[a] <= dem[b]:
            flow = sup[a]
            dem[b] -= flow
            sup[a] = 0.0
            ia += 1
            if dem[b] <= 1e-14 * max(abs(nu_vals[b] * (-ds[b])), 1e-30):
                dem[b] = 0.0
                ib += 1
        else:
            flow = dem[b]
            sup[a] -= flow
            dem[b] = 0.0
            ib += 1
        if flow > 0.0:
            t_ab = (-ds[b]) / (ds[a] - ds[b])
            w_ab = flow * (ds[a] - ds[b]) / (ds[a] * (-ds[b]))
            edges.append((a, b, w_ab, t_ab))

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

    eta_z = np.ones(r2, dtype=complex)
    for u, val in eta_u.items():
        if z_map[u] >= 0:
            eta_z[z_map[u]] = val

    psi_list, p_list = [], []
    for k in I_zero:
        psi_list.append(W_vecs[k] / np.sqrt(nu_vals[k]))
        p_list.append(nu_vals[k])
    for (a, b, w_ab, t_ab) in edges:
        ph = theta_phase[(a, b)]
        for alpha in (+1.0, -1.0):
            v = np.sqrt(t_ab / nu_vals[a]) * W_vecs[a] + alpha * ph * np.sqrt((1.0 - t_ab) / nu_vals[b]) * W_vecs[b]
            psi_list.append(v)
            p_list.append(w_ab / 2.0)

    N = 1
    while N < r2:
        N *= 2
    H = sylvester_hadamard(N)
    phi_list, q_list = [], []
    for j in range(N):
        v = np.zeros(d, dtype=complex)
        for l in range(r2):
            v += H[j, l] * eta_z[l] * np.sqrt(mu_sorted[l]) * Z[:, l]
        phi_list.append(v)
        q_list.append(1.0 / N)
    return p_list, psi_list, q_list, phi_list


def _assert_valid_unbiased(rho, sigma, p_list, psi_list, q_list, phi_list, tol=1e-11):
    rho_rec = sum(p * np.outer(v, v.conj()) for p, v in zip(p_list, psi_list))
    sig_rec = sum(q * np.outer(v, v.conj()) for q, v in zip(q_list, phi_list))
    assert np.linalg.norm(rho_rec - rho) < tol
    assert np.linalg.norm(sig_rec - sigma) < tol
    c = float(np.real(np.trace(rho @ sigma)))
    for u in psi_list:
        assert abs(np.linalg.norm(u) - 1.0) < tol
        for v in phi_list:
            assert abs(abs(np.vdot(u, v)) ** 2 - c) < tol
    for v in phi_list:
        assert abs(np.linalg.norm(v) - 1.0) < tol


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
    _assert_valid_unbiased(rho, sigma, p_list, psi_list, q_list, phi_list, tol=1e-12)


@pytest.mark.parametrize("d,r_proj", [(3, 2), (4, 3), (5, 3), (6, 4), (8, 5)])
def test_theorem1_noncommuting_projector_arbitrary(d: int, r_proj: int):
    rng = np.random.default_rng(200 + 10 * d + r_proj)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    V, _ = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    sigma = V[:, :r_proj] @ V[:, :r_proj].conj().T / r_proj
    assert np.linalg.norm(rho @ sigma - sigma @ rho) > 1e-3
    p_list, psi_list, q_list, phi_list = construct_unbiased_unified(rho, sigma)
    assert len(psi_list) <= max(d, 2 * d - 2)
    assert len(phi_list) <= 2 ** int(np.ceil(np.log2(r_proj)))
    _assert_valid_unbiased(rho, sigma, p_list, psi_list, q_list, phi_list, tol=1e-12)


def test_theorem1_rank_deficient_rho_size_bound():
    """Regression test: completion inside supp(rho) preserves m <= max(r1, 2*r1 - 2) on rank-deficient rho."""
    b = np.array([0.0, 1.0, 1j], dtype=complex) / np.sqrt(2.0)
    e0 = np.array([1.0, 0.0, 0.0], dtype=complex)
    rho = 0.5 * np.outer(e0, e0.conj()) + 0.5 * np.outer(b, b.conj())
    sigma = np.outer(e0, e0.conj())
    p_list, psi_list, q_list, phi_list = construct_unbiased_unified(rho, sigma)
    assert len(psi_list) == 2  # r1 = 2 => max(2, 2*2 - 2) = 2
    assert len(phi_list) == 1
    _assert_valid_unbiased(rho, sigma, p_list, psi_list, q_list, phi_list, tol=1e-12)

    # Also test random rank-deficient pair in C^6 with r1 = 3, r2 = 4
    rng = np.random.default_rng(31415)
    A = rng.normal(size=(6, 3)) + 1j * rng.normal(size=(6, 3))
    rho2 = A @ A.conj().T
    rho2 /= np.trace(rho2)
    V, _ = np.linalg.qr(rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)))
    sig2 = V[:, :4] @ V[:, :4].conj().T / 4.0
    p2, psi2, q2, phi2 = construct_unbiased_unified(rho2, sig2)
    assert len(psi2) <= max(3, 2 * 3 - 2)
    assert len(phi2) <= 4
    _assert_valid_unbiased(rho2, sig2, p2, psi2, q2, phi2, tol=1e-12)


def test_theorem1_near_degenerate_sigma_eigenvalues():
    """Regression test: disjoint consecutive clustering handles near-degenerate sigma spectra cleanly."""
    for eps in (7.5e-11, 5.0e-13):
        sigma = np.diag([1.0 / 3.0 - eps, 1.0 / 3.0, 1.0 / 3.0 + eps]).astype(complex)
        rho = np.diag([0.5, 0.3, 0.2]).astype(complex)
        p_list, psi_list, q_list, phi_list = construct_unbiased_unified(rho, sigma)
        assert len(psi_list) <= 4
        assert len(phi_list) == 4
        _assert_valid_unbiased(rho, sigma, p_list, psi_list, q_list, phi_list, tol=1e-11)


def test_theorem1_noncommuting_nonprojector_block_coupled():
    """Positive test: genuinely non-commuting, non-projector pair satisfying [sigma, sigma^(1/2) rho sigma^(1/2)] = 0."""
    # sigma has distinct nonzero eigenvalues 2/5 (multiplicity 2) and 1/5 (multiplicity 1) plus kernel |3>.
    sigma = np.diag([0.4, 0.4, 0.2, 0.0]).astype(complex)
    # rho couples the 0.4-eigenspace {0,1} to ker(sigma) = {3} and has a non-diagonal block on {0,1},
    # while remaining block-diagonal with respect to {0,1,3} (+) {2}, so Pi_{0.4} rho Pi_{0.2} = 0.
    u1 = np.array([0.6, 0.2j, 0.0, np.sqrt(1.0 - 0.36 - 0.04)], dtype=complex)
    u2 = np.array([0.2, 0.7, 0.0, np.sqrt(1.0 - 0.04 - 0.49)], dtype=complex)
    e2 = np.array([0.0, 0.0, 1.0, 0.0], dtype=complex)
    rho = 0.35 * np.outer(u1, u1.conj()) + 0.40 * np.outer(u2, u2.conj()) + 0.25 * np.outer(e2, e2.conj())
    assert np.linalg.norm(rho @ sigma - sigma @ rho) > 1e-2  # genuinely non-commuting
    p_list, psi_list, q_list, phi_list = construct_unbiased_unified(rho, sigma)
    r1 = int(np.sum(np.linalg.eigvalsh(rho) > 1e-12))
    assert len(psi_list) <= max(r1, 2 * r1 - 2)
    assert len(phi_list) == 4
    _assert_valid_unbiased(rho, sigma, p_list, psi_list, q_list, phi_list, tol=1e-12)


def test_theorem1_zero_overlap_edge_case():
    rho = np.diag([0.6, 0.4, 0.0, 0.0]).astype(complex)
    sigma = np.diag([0.0, 0.0, 0.7, 0.3]).astype(complex)
    p_list, psi_list, q_list, phi_list = construct_unbiased_unified(rho, sigma)
    assert len(psi_list) == 2 and len(phi_list) == 2
    _assert_valid_unbiased(rho, sigma, p_list, psi_list, q_list, phi_list, tol=1e-12)


def test_theorem1_negative_control_rejects_noncommuting_nonprojector():
    """Adversarial negative control: hypothesis-violating non-commuting pair in C^2 is rejected."""
    rho = np.array([[0.7, 0.2], [0.2, 0.3]], dtype=complex)
    sigma = np.diag([0.8, 0.2]).astype(complex)
    with pytest.raises(ValueError, match="Hypothesis"):
        construct_unbiased_unified(rho, sigma)


def test_theorem3_critical_angle_boundary_and_negative_control():
    """Verify exact existence at theta = pi/3 and numerical check 4 cos^2(61 deg) < 1."""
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
    th_bad = np.deg2rad(61.0)
    assert 4.0 * np.cos(th_bad) ** 2 < 1.0


def test_theorem4_quantitative_variance_bound_random_unitaries():
    """Adversarial Monte Carlo check: 5000 random (U, V) in U(3) x U(3) all satisfy Var >= Var_LB."""
    rng = np.random.default_rng(777)
    var_lb = (2.0 / 27.0) * (4.0 / 3.0 - 2.0 ** (1.0 / 3.0))
    delta_ub = np.sqrt(7.0) / 3.0 - var_lb / 8.0
    for _ in range(5000):
        U, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        V, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
        G = U[1:, :].conj().T @ V[:2, :]
        M = np.abs(G) ** 2
        var_val = float(np.mean((M - 2.0 / 9.0) ** 2))
        delta_val = float(np.mean(np.sqrt(np.maximum(0.0, 1.0 - M))))
        assert var_val >= var_lb - 1e-12
        assert delta_val <= delta_ub + 1e-12
    assert 1.0 / 162.0 > var_lb

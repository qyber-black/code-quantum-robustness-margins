# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Certificates for the worst case over input states.

Reference values are shared with matlab/tests/test_worst_case.m. The soundness
tests compare each bound with exact propagation and a brute-force minimum
over inputs. The Lindblad check uses the dephasing closed form and, for a
driven example, the cvxpy Watrous SDP of lindblad.diamond_norm.
"""

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize

from qrobustness import iterative_margin
from qrobustness import lindblad as lb
from qrobustness import timevarying as tv
from qrobustness import worstcase as wc

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
I2 = np.eye(2, dtype=complex)
LOWER = np.array([[0, 1], [0, 0]], dtype=complex)
H_LIST = [X + 0.3 * Z, 0.5 * Y - Z]
STRUCTURES = [[Z, Z], [X, 0.5 * X + Y]]
DT = [0.4, 0.6]

Q_LIST = [
    np.array([[0.3, 0.5, 0], [0.5, -0.1, 0.2j], [0, -0.2j, -0.2]]),
    np.array([[0.4, 0, 0.3], [0, 0, 0], [0.3, 0, -0.4]], dtype=complex),
]
Q_STRUCTURES = [
    [np.diag([1.0, 0.0, -1.0]).astype(complex)] * 2,
    [
        np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=complex),
        np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]]),
    ],
]
Q_DT = [0.5, 0.7]

P1 = np.diag([0.0, 1.0])
IDLE_A, IDLE_B, IDLE_E = np.kron(P1, X), np.kron(P1, Z), np.zeros((4, 4))
IDLE_RADIUS = 0.030948153875019188
IDLE_CROSSING = 0.03162804943757034


def _propagate(H_list, structures, dt, delta_fn=None, n=1):
    """Propagator with ``delta_fn(k, i)`` on sub-step ``i`` of interval ``k``."""
    N = np.asarray(H_list[0]).shape[0]
    U = np.eye(N, dtype=complex)
    for k, H in enumerate(H_list):
        for i in range(n):
            Hk = np.asarray(H, dtype=complex)
            if delta_fn is not None:
                delta = delta_fn(k, i)
                Hk = Hk + sum(
                    dj * s[k] for dj, s in zip(delta, structures, strict=True)
                )
            U = expm(-1j * dt[k] / n * Hk) @ U
    return U


def _witness(W):
    """A unit state attaining the hull distance, built from two eigenvectors."""
    lam, V = np.linalg.eig(W)
    order = np.argsort(np.angle(lam))
    angles = np.angle(lam)[order]
    gaps = np.append(np.diff(angles), 2 * np.pi - (angles[-1] - angles[0]))
    i = int(np.argmax(gaps))
    a, b = order[(i + 1) % len(order)], order[i]
    psi = V[:, a] + V[:, b]
    return psi / np.linalg.norm(psi)


def _brute_force(W, rng, n_random=2000, n_starts=6):
    """Smallest ``|<psi|W|psi>|`` over random and locally optimised states."""
    N = W.shape[0]

    def value(v):
        psi = v[:N] + 1j * v[N:]
        psi = psi / np.linalg.norm(psi)
        return float(abs(psi.conj() @ W @ psi))

    best = np.inf
    for _ in range(n_random):
        best = min(best, value(rng.normal(size=2 * N)))
    for _ in range(n_starts):
        res = minimize(
            value,
            rng.normal(size=2 * N),
            method="Nelder-Mead",
            options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000},
        )
        best = min(best, float(res.fun))
    return best


def test_amplitude_on_diagonal_unitaries():
    def diag(*angles):
        return np.diag(np.exp(1j * np.array(angles)))

    assert wc.worst_case_amplitude(diag(0.0, 0.4, -0.2), np.eye(3)) == pytest.approx(
        np.cos(0.3), rel=1e-14
    )
    phase = np.exp(2.0j)
    assert wc.worst_case_amplitude(
        phase * diag(0.0, 0.4, -0.2), np.eye(3)
    ) == pytest.approx(np.cos(0.3), rel=1e-14)
    # Zero lies in the hull: no gap exceeds pi, or the largest gap equals pi.
    assert wc.worst_case_amplitude(diag(0.0, 2.1, -2.1), np.eye(3)) == 0.0
    assert wc.worst_case_amplitude(diag(0.0, np.pi), np.eye(2)) == 0.0
    assert wc.worst_case_angle(diag(0.0, 2.1, -2.1), np.eye(3)) == pytest.approx(
        np.pi / 2
    )
    # The shortest arc may cross the branch cut of the angle.
    assert wc.worst_case_amplitude(diag(3.0, -3.0), np.eye(2)) == pytest.approx(
        np.cos(np.pi - 3.0), rel=1e-14
    )
    assert wc.worst_case_amplitude(diag(0.7), np.eye(1)) == 1.0
    # Tiny angles come from the arc, not from arccos.
    assert wc.worst_case_angle(diag(0.0, 1e-9), np.eye(2)) == pytest.approx(
        5e-10, rel=1e-6
    )
    # SU(2) with trace 2 cos(phi).
    phi = 0.9
    n = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    U = expm(-1j * phi * (n[0] * X + n[1] * Y + n[2] * Z))
    assert wc.worst_case_amplitude(U, I2) == pytest.approx(abs(np.cos(phi)), rel=1e-13)
    # Conditional idle I (+) exp(-i z Z) exp(-i x X): F_wc = cos x cos z.
    x, z = 0.03, 0.05
    W = np.eye(4, dtype=complex)
    W[2:, 2:] = expm(-1j * z * Z) @ expm(-1j * x * X)
    assert wc.worst_case_amplitude(W, np.eye(4)) == pytest.approx(
        np.cos(x) * np.cos(z), rel=1e-14
    )
    assert wc.worst_case_amplitude(W, W) == pytest.approx(1.0, rel=1e-15)


def test_amplitude_rejects_bad_input():
    with pytest.raises(ValueError):
        wc.worst_case_amplitude(np.eye(2), np.eye(3))
    with pytest.raises(ValueError):
        wc.worst_case_amplitude(np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError):
        wc.worst_case_amplitude(1.1 * np.eye(2), np.eye(2))
    with pytest.raises(ValueError):
        wc.worst_case_amplitude(np.full((2, 2), np.nan), np.eye(2))


@pytest.mark.parametrize("N", [2, 3, 4])
def test_amplitude_against_brute_force(N):
    rng = np.random.default_rng(100 + N)
    for eps in (0.05, 0.4, 3.0):
        A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        H = (A + A.conj().T) / 2
        W = expm(-1j * eps * H / np.linalg.norm(H, 2))
        F = wc.worst_case_amplitude(W, np.eye(N))
        best = _brute_force(W, rng)
        assert F <= best + 1e-12
        assert best <= F + 1e-6
        if F > 0:
            psi = _witness(W)
            assert abs(psi.conj() @ W @ psi) == pytest.approx(F, abs=1e-12)
        assert np.cos(wc.worst_case_angle(W, np.eye(N))) == pytest.approx(F, abs=1e-15)


def test_gauge_reference_values():
    g = wc.worst_case_gauge(STRUCTURES, DT)
    x, m = [0.7, -0.4], [0.3, 0.2]
    assert (g.C(x), g.C_box(m), g.separable(m), g.alpha()) == pytest.approx(
        (
            0.8208877417070265,
            0.36872149422499606,
            0.5141640786499874,
            1.0723805294763609,
        ),
        rel=1e-10,
    )
    q = wc.worst_case_gauge(Q_STRUCTURES, Q_DT)
    assert (q.C(x), q.C_box(m), q.separable(m), q.alpha()) == pytest.approx(
        QUTRIT_GAUGE, rel=1e-10
    )
    budget = wc.WorstCaseGauge.budget(0.9999, 0.999)
    assert budget == pytest.approx(np.arccos(0.999) - np.arccos(0.9999))
    assert g.boundary_radius(x, 0.9999, 0.999) == pytest.approx(budget / g.C(x))
    assert g.inradius(0.9999, 0.999) == pytest.approx(budget / g.alpha())
    assert g.contains(np.array(x) * 0.99 * budget / g.C(x), 0.9999, 0.999)
    assert not g.contains(np.array(x) * 1.01 * budget / g.C(x), 0.9999, 0.999)
    assert g.L_dir(x, 0.999) == pytest.approx(np.sqrt(1 - 0.999**2) * g.C(x))
    assert g.lipschitz_radius(x, 0.9999, 0.999) == pytest.approx(
        (0.9999 - 0.999) / g.L_dir(x, 0.999)
    )
    # The Lipschitz form is weaker than the angle form.
    assert g.lipschitz_radius(x, 0.9999, 0.999) <= g.boundary_radius(x, 0.9999, 0.999)
    with pytest.raises(ValueError):
        g.C([1.0])
    with pytest.raises(ValueError):
        g.C_box([-1.0, 1.0])


#: Qutrit gauge values C([0.7, -0.4]), C_box([0.3, 0.2]), separable, alpha.
QUTRIT_GAUGE = (
    1.0035275517228563,
    0.451155281280883,
    0.6414213562373094,
    1.42828568570857,
)


@pytest.mark.parametrize("case", ["qubit", "qutrit"])
def test_gauge_soundness_static_and_bang_bang(case):
    H_list, structures, dt = (
        (H_LIST, STRUCTURES, DT) if case == "qubit" else (Q_LIST, Q_STRUCTURES, Q_DT)
    )
    N = np.asarray(H_list[0]).shape[0]
    rng = np.random.default_rng(11)
    g = wc.worst_case_gauge(structures, dt)
    U0 = _propagate(H_list, structures, dt)
    R = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Uf = U0 @ expm(-0.05j * (R + R.conj().T))
    theta0 = wc.worst_case_angle(U0, Uf)
    for _ in range(30):
        x = rng.normal(size=2) * rng.uniform(0.01, 0.5)
        Ux = _propagate(H_list, structures, dt, lambda k, i, x=x: x)
        assert wc.worst_case_angle(Ux, Uf) <= theta0 + g.C(x) + 1e-12
        assert g.C(x) <= g.alpha() * np.linalg.norm(x) + 1e-12
    m = np.array([0.3, 0.2])
    assert g.C_box(m) <= g.separable(m) + 1e-15
    for _ in range(30):
        signs = rng.choice([-1.0, 1.0], size=(2, 6, 2))
        U = _propagate(
            H_list, structures, dt, lambda k, i, signs=signs: signs[k, i] * m, n=6
        )
        assert wc.worst_case_angle(U, Uf) <= theta0 + g.C_box(m) + 1e-12


def test_single_pauli_string_speeds_coincide():
    XI = np.kron(X, I2)
    F0, FT = 0.9999, 0.999
    worst = wc.worst_case_fs_margin([XI, XI], 0.5, F0, FT)
    average = tv.fs_margin([XI, XI], 0.5, F0, FT)
    assert worst.speed == pytest.approx(average.speed, rel=1e-14)
    assert worst.speed == pytest.approx(1.0, rel=1e-14)
    assert worst.r == pytest.approx((np.arccos(FT) - np.arccos(F0)) / 1.0)
    # The average speed never exceeds the worst-case speed (Bhatia-Davis).
    ZZ = np.kron(Z, I2) + np.kron(I2, Z)
    assert wc.worst_case_fs_margin([ZZ], 1.0, F0, FT).speed == pytest.approx(2.0)
    assert tv.fs_margin([ZZ], 1.0, F0, FT).speed == pytest.approx(np.sqrt(2.0))
    with pytest.raises(ValueError):
        wc.worst_case_fs_margin([XI], 1.0, FT, FT)


def test_fs_margin_is_sound_for_trajectories():
    F0 = wc.worst_case_amplitude(
        _propagate(H_LIST, STRUCTURES, DT),
        expm(-0.02j * Y) @ _propagate(H_LIST, STRUCTURES, DT),
    )
    FT = 0.99
    margin = wc.worst_case_fs_margin(STRUCTURES[1], DT, F0, FT)
    assert margin.r == pytest.approx(
        (np.arccos(FT) - np.arccos(F0)) / margin.speed, rel=1e-14
    )
    Uf = expm(-0.02j * Y) @ _propagate(H_LIST, STRUCTURES, DT)
    rng = np.random.default_rng(3)
    for _ in range(30):
        signs = rng.choice([-1.0, 1.0], size=(2, 5))
        U = _propagate(
            H_LIST,
            STRUCTURES,
            DT,
            lambda k, i, signs=signs: [0.0, margin.r * signs[k, i]],
            n=5,
        )
        assert wc.worst_case_amplitude(U, Uf) >= FT - 1e-12


def test_ray_coefficients_reference_and_soundness():
    d = np.array([0.7, -0.4])
    c = wc.worst_case_ray_coefficients(H_LIST, STRUCTURES, DT, d, q=4)
    assert (c.path, c.a, c.b, c.correction) == pytest.approx(
        (
            0.8208877417070264,
            0.7952495998786804,
            0.09524613815959887,
            0.009638197304701928,
        ),
        rel=1e-10,
    )
    cq = wc.worst_case_ray_coefficients(Q_LIST, Q_STRUCTURES, Q_DT, d, q=4)
    assert (cq.path, cq.a, cq.b, cq.correction) == pytest.approx(QUTRIT_RAY, rel=1e-10)
    for H_list, structures, dt, coeffs in (
        (H_LIST, STRUCTURES, DT, c),
        (Q_LIST, Q_STRUCTURES, Q_DT, cq),
    ):
        U0 = _propagate(H_list, structures, dt)
        for r in (0.05, 0.2, 0.6, 1.5):
            U = _propagate(H_list, structures, dt, lambda k, i, r=r: r * d)
            bound = min(coeffs.path * r, coeffs.a * r + coeffs.b * r * r)
            assert wc.worst_case_angle(U, U0) <= bound + 1e-12
    finer = wc.worst_case_ray_coefficients(H_LIST, STRUCTURES, DT, d, q=64)
    assert finer.a == pytest.approx(c.a) and finer.correction < c.correction


#: Qutrit ray coefficients (path, a, b, correction) for d = (0.7, -0.4), q = 4.
QUTRIT_RAY = (
    1.0035275517228563,
    0.9380137180018122,
    0.1195560705271198,
    0.014195803640033592,
)


def test_conditional_idle_ray_and_box():
    structures = [[IDLE_A, IDLE_E], [IDLE_E, IDLE_B]]
    nominal = [IDLE_E, IDLE_E]
    x, z = 0.3, -0.5
    c = wc.worst_case_ray_coefficients(nominal, structures, 1.0, [x, z], q=3)
    assert c.a == pytest.approx(np.hypot(x, z), rel=1e-14)
    assert c.b == pytest.approx(abs(x * z), rel=1e-14)
    assert c.path == pytest.approx(abs(x) + abs(z), rel=1e-14) and c.correction == 0
    c = wc.worst_case_ray_coefficients(nominal, structures, 1.0, [1, 1], q=3)
    budget = np.arccos(0.999)
    assert c.radius(budget) == pytest.approx(IDLE_RADIUS, rel=1e-12)
    assert np.sqrt(2) * IDLE_RADIUS + IDLE_RADIUS**2 == pytest.approx(budget, rel=1e-12)
    # The exact worst-case crossing of the ray is arccos(sqrt(0.999)).
    assert IDLE_CROSSING == pytest.approx(np.arccos(np.sqrt(0.999)), rel=1e-14)
    U = _propagate(nominal, structures, [1.0, 1.0], lambda k, i: [IDLE_CROSSING] * 2)
    assert wc.worst_case_amplitude(U, np.eye(4)) == pytest.approx(0.999, abs=1e-14)
    assert IDLE_RADIUS < IDLE_CROSSING
    box = wc.worst_case_box(nominal, structures, 1.0, [1, 1], q=2)
    assert (box.A_sep, box.A_gram, box.B, box.path) == pytest.approx(
        (2.0, np.sqrt(2.0), 1.0, 2.0), rel=1e-14
    )
    assert box.radius(budget) == pytest.approx(IDLE_RADIUS, rel=1e-12)


def test_box_reference_and_soundness():
    m = np.array([0.3, 0.2])
    box = wc.worst_case_box(H_LIST, STRUCTURES, DT, m, q=4)
    assert (box.A_sep, box.A_gram, box.B, box.path) == pytest.approx(
        (
            0.5141640786499875,
            0.39859670571591277,
            0.10406308566491894,
            0.368721494224996,
        ),
        rel=1e-10,
    )
    assert box.A == min(box.A_sep, box.A_gram)
    qbox = wc.worst_case_box(Q_LIST, Q_STRUCTURES, Q_DT, m, q=4)
    assert (qbox.A_sep, qbox.A_gram, qbox.B, qbox.path) == pytest.approx(
        QUTRIT_BOX, rel=1e-10
    )
    rng = np.random.default_rng(7)
    for H_list, structures, dt, b in (
        (H_LIST, STRUCTURES, DT, box),
        (Q_LIST, Q_STRUCTURES, Q_DT, qbox),
    ):
        U0 = _propagate(H_list, structures, dt)
        for _ in range(30):
            signs = rng.choice([-1.0, 1.0], size=(2, 8, 2))
            U = _propagate(
                H_list, structures, dt, lambda k, i, signs=signs: signs[k, i] * m, n=8
            )
            assert wc.worst_case_angle(U, U0) <= b.bound() + 1e-12
        assert b.radius(0.5) >= 0.5 / b.path
        assert b.path == pytest.approx(
            wc.worst_case_gauge(structures, dt).C_box(m), rel=1e-12
        )
    with pytest.raises(ValueError):
        wc.worst_case_box(H_LIST, STRUCTURES, DT, [0.3, -0.2])


#: Qutrit box values (A_sep, A_gram, B, path) for m = (0.3, 0.2), q = 4.
QUTRIT_BOX = (
    0.6414213562373096,
    0.44965553196006086,
    0.09001668934230986,
    0.451155281280883,
)


def test_radius_fn_drives_a_sound_continuation():
    d = np.array([0.7, -0.4])
    U0 = _propagate(H_LIST, STRUCTURES, DT)
    Uf = expm(-0.02j * Y) @ U0

    def build(mu):
        return [
            H + mu[0] * s0 + mu[1] * s1
            for H, s0, s1 in zip(H_LIST, *STRUCTURES, strict=True)
        ]

    def amplitude(s):
        return wc.worst_case_amplitude(_propagate(build(s * d), STRUCTURES, DT), Uf)

    FT = 0.99
    radius = wc.worst_case_radius_fn(build, STRUCTURES, DT, [0, 0], d, FT, q=4)
    path = wc.worst_case_gauge(STRUCTURES, DT).C(d)
    F0 = amplitude(0.0)
    assert radius(F0, 0.0) >= (np.arccos(FT) - np.arccos(F0)) / path
    result = iterative_margin(
        amplitude, 1.0, FT, omega=(-5.0, 5.0), safe_radius_at_fn=radius
    )
    assert result.M > 0
    for s in np.linspace(-result.M_minus, result.M_plus, 41):
        assert amplitude(s) >= FT - 1e-12


def test_conditional_idle_continuation_brackets_the_crossing():
    structures = [[IDLE_A, IDLE_E], [IDLE_E, IDLE_B]]
    d = np.array([1.0, 1.0])

    def build(mu):
        return [mu[0] * IDLE_A, mu[1] * IDLE_B]

    def amplitude(s):
        return wc.worst_case_amplitude(
            _propagate(build(s * d), structures, [1.0, 1.0]), np.eye(4)
        )

    radius = wc.worst_case_radius_fn(build, structures, 1.0, [0, 0], d, 0.999, q=3)
    assert radius(1.0, 0.0) == pytest.approx(IDLE_RADIUS, rel=1e-12)
    result = iterative_margin(amplitude, 1.0, 0.999, safe_radius_at_fn=radius)
    assert IDLE_RADIUS <= result.M_plus <= IDLE_CROSSING


#: Budget at F_T = 0.99 for idle dephasing at rate 0.05 over T = 1. The
#: solver-free diamond bounds of the two engines agreed to 1e-15 when
#: recorded. The 1e-6 tolerance leaves room for the iterative solver.
DEPHASING_BUDGET = 0.09348606881131417


def _dephasing_error(gamma, T=1.0):
    """Half diamond distance of idle dephasing at rate ``gamma`` from the
    identity.
    """
    return 0.5 * (1.0 - np.exp(-2.0 * gamma * T))


def test_unitary_channel_error_is_the_worst_case_amplitude():
    rng = np.random.default_rng(5)
    for N in (2, 3):
        A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        U = expm(-0.3j * (A + A.conj().T) / 2)
        F = wc.worst_case_amplitude(U, np.eye(N))
        e = wc.worst_case_channel_error(lb.unitary_superop(U), np.eye(N))
        assert np.sqrt(1 - F * F) - 1e-12 <= e
        if N == 2:
            assert e <= np.sqrt(1 - F * F) + 1e-6
        else:
            # The solver-free bound is conservative here; the SDP is tight.
            assert e <= 1.5 * np.sqrt(1 - F * F)
            pytest.importorskip("cvxpy")
            e_sdp = wc.worst_case_channel_error(
                lb.unitary_superop(U), np.eye(N), lambda D: lb.diamond_norm(D).raw
            )
            assert e_sdp == pytest.approx(np.sqrt(1 - F * F), abs=1e-6)
    assert wc.worst_case_channel_error(lb.unitary_superop(I2), I2) == 0.0


def test_lindblad_dephasing_budget_and_gauge():
    gamma0, FT = 0.05, 0.99
    DZ = lb.dissipator(Z)
    G0 = lb.generator(np.zeros((2, 2)), [Z], [gamma0])
    S0 = lb.channel([G0, G0], 0.5)
    e0 = wc.worst_case_channel_error(S0, I2)
    assert e0 == pytest.approx(_dephasing_error(gamma0), abs=1e-9)
    assert e0 >= _dephasing_error(gamma0) - 1e-15
    with pytest.deprecated_call():
        budget = wc.worst_case_channel_budget(S0, I2, FT)
    assert budget == pytest.approx(DEPHASING_BUDGET, abs=1e-6)
    unit = wc.worst_case_diamond_gauge([[DZ, DZ]], 0.5, x=[1.0])
    assert unit == pytest.approx(1.0, abs=1e-9) and unit >= 1.0 - 1e-15
    assert wc.worst_case_diamond_gauge([[DZ, DZ]], 0.5, m=[0.1]) == pytest.approx(
        0.1 * unit, rel=1e-12
    )
    for x in (-0.04, 0.02, 0.1, budget / unit):
        e_true = _dephasing_error(gamma0 + x)
        assert e_true <= e0 + abs(x) * unit + 1e-15
    assert _dephasing_error(gamma0 + budget / unit) <= np.sqrt(1 - FT**2)
    with pytest.raises(ValueError):
        wc.worst_case_diamond_gauge([[DZ, DZ]], 0.5)
    with pytest.raises(ValueError), pytest.deprecated_call():
        wc.worst_case_channel_budget(S0, I2, 0.0)


def test_lindblad_driven_box_against_the_sdp():
    pytest.importorskip("cvxpy")
    gammas = (0.02, 0.01)
    H0 = 0.8 * X
    T = 1.0
    Uf = expm(-1j * T * H0)
    DZ, HZ = lb.dissipator(Z), lb.hamiltonian_superop(Z)
    G0 = lb.generator(H0, [Z, LOWER], list(gammas))
    S0 = lb.channel([G0, G0], T / 2)
    FT = 0.99
    with pytest.deprecated_call():
        budget = wc.worst_case_channel_budget(S0, Uf, FT)
    e0 = np.sqrt(1 - FT**2) - budget
    m = np.array([0.02, 0.05])
    gauge = wc.worst_case_diamond_gauge([[DZ, DZ], [HZ, HZ]], T / 2, m=m)
    assert (budget, gauge) == pytest.approx(DRIVEN, abs=1e-6)
    rng = np.random.default_rng(9)
    for _ in range(6):
        delta = rng.choice([-1.0, 1.0], size=(2, 2)) * m
        G = [
            lb.generator(
                H0 + delta[k, 1] * Z, [Z, LOWER], [gammas[0] + delta[k, 0], gammas[1]]
            )
            for k in range(2)
        ]
        S = lb.channel(G, T / 2)
        e_sdp = 0.5 * lb.diamond_norm(S - lb.unitary_superop(Uf)).raw
        assert e_sdp <= e0 + gauge + 1e-7


#: Driven example: (budget at F_T = 0.99, box diamond gauge for m = (0.02, 0.05)).
DRIVEN = (0.11622999110988418, 0.05385164807510764)


def test_open_margin_on_the_half_diamond_distance():
    gamma0, FT = 0.05, 0.99
    eT = np.sqrt(1 - FT**2)
    with pytest.deprecated_call():
        result = wc.worst_case_open_margin(
            lambda g: _dephasing_error(g), 1.0, eT, mu0=gamma0
        )
    crossing = -0.5 * np.log(1 - 2 * eT)
    assert result.M_plus <= crossing - gamma0 + 1e-12
    assert result.M_plus >= crossing - gamma0 - 1e-5
    assert result.M_minus == pytest.approx(gamma0)
    with pytest.raises(ValueError), pytest.deprecated_call():
        wc.worst_case_open_margin(lambda g: 0.0, 1.0, 1.5)


# ---------------------------------------------------------------------------
# Worst-case channel fidelity F_wcch, threshold F_T^2
# ---------------------------------------------------------------------------

#: Driven qubit H0 = 0.8 X over T = 1, Uf = exp(-0.03i Y) U0, rates
#: (Z: 0.02, sigma_-: 0.01). Tuple: F_wc(U0)^2, continuation lower bound
#: with the solver-free diamond bound, floating witness, value at
#: CHANNEL_PSI.
CHANNEL_DRIVEN = (
    0.9991002699676022,
    0.9742629012808274,
    0.9743015509135298,
    0.9870168651902319,
)
CHANNEL_PSI = np.array([[1, 0.5j], [0.3, -0.2]])
#: Dephasing ray on the driven qubit at F_T = 0.99, L = 1: (one-step radius,
#: continued margin, floating witness crossing).
CHANNEL_RAY = (0.01900026996760218, 0.019312224422017188, 0.019339394543520984)
#: F_wc^2 of exp(-i (X + 0.3 Z)) and of exp(-i Q_LIST[0]) against I.
CHANNEL_UNITARY = (0.2527476123902955, 0.6907747847119566)


def _driven_channel():
    H0 = 0.8 * X
    U0 = expm(-1j * H0)
    Uf = expm(-0.03j * Y) @ U0
    G0 = lb.generator(H0, [Z, LOWER], [0.02, 0.01])
    return H0, U0, Uf, lb.channel([G0, G0], 0.5)


def _explicit_value(S, Uf, psi):
    """sum_ab (Uf x_a)' Phi(x_a x_b') (Uf x_b) with the ancilla written
    out.
    """
    N = Uf.shape[0]
    psi = psi / np.linalg.norm(psi)
    value = 0.0
    for a in range(psi.shape[1]):
        for b in range(psi.shape[1]):
            rho = np.outer(psi[:, a], psi[:, b].conj()).reshape(-1, order="F")
            out = (S @ rho).reshape(N, N, order="F")
            value += (Uf @ psi[:, a]).conj() @ out @ (Uf @ psi[:, b])
    return value


def test_channel_fidelity_of_unitary_channels():
    for U, N, ref in (
        (expm(-1j * (X + 0.3 * Z)), 2, CHANNEL_UNITARY[0]),
        (expm(-1j * Q_LIST[0]), 3, CHANNEL_UNITARY[1]),
    ):
        F = wc.worst_case_channel_fidelity(U, np.eye(N))
        assert F == pytest.approx(ref, rel=1e-12)
        assert F == pytest.approx(wc.worst_case_amplitude(U, np.eye(N)) ** 2)
        # The witness search reaches F_wc^2: no ancilla lowers it.
        w = wc.worst_case_channel_witness(lb.unitary_superop(U), np.eye(N))
        assert w.value == pytest.approx(F, abs=1e-9) and w.value >= F - 1e-12
        assert w.psi.shape == (N, N)
        assert np.linalg.norm(w.psi) == pytest.approx(1.0)


def test_channel_value_and_witness_reference():
    _, U0, Uf, S0 = _driven_channel()
    F0 = wc.worst_case_channel_fidelity(U0, Uf)
    lower = wc.worst_case_channel_lower(S0, U0, Uf)
    w = wc.worst_case_channel_witness(S0, Uf)
    value = wc.worst_case_channel_value(S0, Uf, CHANNEL_PSI)
    assert F0 == pytest.approx(CHANNEL_DRIVEN[0], rel=1e-12)
    assert lower == pytest.approx(CHANNEL_DRIVEN[1], abs=1e-6)
    assert w.value == pytest.approx(CHANNEL_DRIVEN[2], abs=1e-8)
    assert value == pytest.approx(CHANNEL_DRIVEN[3], rel=1e-12)
    assert value == pytest.approx(np.real(_explicit_value(S0, Uf, CHANNEL_PSI)))
    assert lower <= w.value <= value
    assert w.value == pytest.approx(
        wc.worst_case_channel_value(S0, Uf, w.psi), rel=1e-12
    )
    # No sampled input, with or without an ancilla, falls below the lower bound.
    rng = np.random.default_rng(3)
    for k in (1, 2):
        for _ in range(200):
            psi = rng.normal(size=(2, k)) + 1j * rng.normal(size=(2, k))
            assert wc.worst_case_channel_value(S0, Uf, psi) >= lower - 1e-12
    with pytest.raises(ValueError):
        wc.worst_case_channel_value(S0, Uf, np.zeros(2))
    with pytest.raises(ValueError):
        wc.worst_case_channel_witness(S0, Uf, ancilla=0)
    with pytest.raises(ValueError):
        wc.worst_case_channel_lower(S0, np.eye(3), Uf)
    # The cvxpy diamond norm can only tighten the lower bound towards the witness.
    pytest.importorskip("cvxpy")
    tight = wc.worst_case_channel_lower(
        S0, U0, Uf, lambda D: lb.diamond_norm(D).value_certified
    )
    assert lower - 1e-9 <= tight <= w.value + 1e-7


def test_channel_dephasing_closed_form():
    # Idle dephasing at rate g over T = 1: F_wcch = (1 + exp(-2 g)) / 2,
    # attained at an equal superposition, and the lower bound is exact.
    for g in (0.05, 0.3):
        S = lb.channel([lb.generator(np.zeros((2, 2)), [Z], [g])], 1.0)
        exact = 0.5 * (1.0 + np.exp(-2.0 * g))
        assert wc.worst_case_channel_witness(S, I2).value == pytest.approx(
            exact, abs=1e-12
        )
        assert wc.worst_case_channel_lower(S, I2, I2) == pytest.approx(exact, abs=1e-9)
        assert wc.worst_case_channel_lower(S, I2, I2) <= exact + 1e-15


def test_channel_rate_radius_and_continuation():
    H0, U0, Uf, _ = _driven_channel()
    FT = 0.99
    L = lb.rate_lipschitz(2.0, 1.0)  # ||D[Z]||_dia = 2, t_f = 1

    def build(g):
        return lb.channel([lb.generator(H0, [Z], [g])] * 2, 0.5)

    F0 = wc.worst_case_channel_fidelity(U0, Uf)
    r0 = wc.worst_case_rate_radius(F0, L, FT)
    assert r0 == pytest.approx(CHANNEL_RAY[0], rel=1e-12)
    assert wc.worst_case_rate_radius(0.5, L, FT) == 0.0
    radius = wc.worst_case_channel_radius_fn(build, U0, Uf, L, FT)
    assert radius(F0, 0.0) == pytest.approx(r0, rel=1e-12)
    res = iterative_margin(
        radius.lower, L, FT**2, omega=(0.0, np.inf), safe_radius_at_fn=radius
    )
    assert res.M_plus == pytest.approx(CHANNEL_RAY[1], abs=1e-6)
    assert r0 <= res.M_plus <= CHANNEL_RAY[2]
    for g in np.linspace(0.0, res.M_plus, 9):
        assert wc.worst_case_channel_witness(build(g), Uf).value >= FT**2
    assert (
        wc.worst_case_channel_witness(build(1.001 * CHANNEL_RAY[2]), Uf).value < FT**2
    )
    # A floating estimate as the fidelity cannot enlarge a radius.
    assert radius(1.0, 0.01) == pytest.approx(radius(radius.lower(0.01), 0.01))
    with pytest.raises(ValueError):
        wc.worst_case_rate_radius(F0, 0.0, FT)
    with pytest.raises(ValueError):
        wc.worst_case_channel_radius_fn(build, U0, Uf, L, 0.0)

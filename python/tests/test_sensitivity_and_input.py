# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sensitivity-aware Choi bounds, the input-specific Lindblad gauge and
preparation chains.

Reference values are shared with matlab/tests/test_sensitivity_and_input.m.
The soundness tests compare each bound with exact propagation.
"""

from fractions import Fraction

import numpy as np
import pytest
from scipy.linalg import expm

from qrobustness import iterative_margin
from qrobustness import lindblad as lb
from qrobustness import multiparam as mp
from qrobustness import openstates as os_
from qrobustness import states as st
from qrobustness import timevarying as tv
from qrobustness.lengthspace import (
    chord_ray_coefficients,
    static_chord_coefficients,
)

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
LOWER = np.array([[0, 1], [0, 0]], dtype=complex)
H_LIST = [X + 0.3 * Z, 0.5 * Y - Z]
STRUCTURES = [[Z, Z], [X, 0.5 * X + Y]]
DT = [0.4, 0.6]


def _angle(H_list, structures, dt, delta_fn, n=1):
    """Choi angle between the nominal and a perturbed propagator."""
    U0 = np.eye(2, dtype=complex)
    U = np.eye(2, dtype=complex)
    for k, H in enumerate(H_list):
        U0 = expm(-1j * dt[k] * H) @ U0
        for i in range(n):
            delta = delta_fn(k, i)
            Hk = H + sum(dj * s[k] for dj, s in zip(delta, structures, strict=True))
            U = expm(-1j * dt[k] / n * Hk) @ U
    return float(np.arccos(min(1.0, abs(np.trace(U0.conj().T @ U)) / 2)))


def test_ray_coefficients_reduce_to_the_commuting_case():
    P1 = np.diag([0.0, 1.0])
    A, B, E = np.kron(P1, X), np.kron(P1, Z), np.zeros((4, 4))
    c = chord_ray_coefficients([E, E], [[A, E], [E, B]], 1.0, [1, 1], q=3)
    assert (c.path, c.a, c.b) == pytest.approx(
        static_chord_coefficients([A, B], [1, 1])
    )
    assert c.correction == 0


def test_ray_coefficients_reference_and_soundness():
    d = np.array([0.7, -0.4])
    c = chord_ray_coefficients(H_LIST, STRUCTURES, DT, d, q=4)
    assert (c.path, c.a, c.b, c.correction) == pytest.approx(
        (
            0.8208877417070264,
            0.79524959987868,
            0.0992384102000342,
            0.013630469345137277,
        ),
        rel=1e-10,
    )
    for r in (0.05, 0.2, 0.6, 1.5):
        angle = _angle(H_LIST, STRUCTURES, DT, lambda k, i, r=r: r * d)
        assert angle <= min(c.path * r, c.a * r + c.b * r * r) + 1e-12
    finer = chord_ray_coefficients(H_LIST, STRUCTURES, DT, d, q=64)
    assert finer.a == pytest.approx(c.a) and finer.correction < c.correction
    budget = 0.3
    assert c.radius(budget) >= budget / c.path


def test_chord_box_reference_and_soundness():
    m = np.array([0.3, 0.2])
    box = tv.chord_box(H_LIST, STRUCTURES, DT, m, q=4, grid_n=12)
    assert (box.A_dual, box.A_gram, box.B, box.path, box.rho) == pytest.approx(
        (
            0.43818514524802354,
            0.39859670571591277,
            0.10406308566491894,
            0.3687214942249961,
            0.11812565299238524,
        ),
        rel=1e-10,
    )
    assert box.n_grid == 864 and box.A == min(box.A_dual, box.A_gram)
    rng = np.random.default_rng(7)
    for _ in range(40):
        signs = rng.choice([-1.0, 1.0], size=(2, 8, 2))
        angle = _angle(
            H_LIST, STRUCTURES, DT, lambda k, i, signs=signs: signs[k, i] * m, n=8
        )
        assert angle <= box.A + box.B + 1e-12
        assert angle <= box.path + 1e-12
    assert box.radius(0.5) >= 0.5 / box.path


def test_chord_box_conditional_idle_is_exact_in_the_gram_form():
    P1 = np.diag([0.0, 1.0])
    A, B, E = np.kron(P1, X), np.kron(P1, Z), np.zeros((4, 4))
    box = tv.chord_box([E, E], [[A, E], [E, B]], 1.0, [1, 1], q=2)
    assert box.A_gram == pytest.approx(1.0)
    assert box.B == pytest.approx(1 / np.sqrt(2))
    assert box.A_dual == np.inf and box.n_grid == 0
    assert box.radius(np.arccos(0.999)) == pytest.approx(0.0433936017929295, rel=1e-9)


def test_chord_is_invariant_under_rescaling_the_time_unit():
    budget = 0.1
    for scale in (1.0, 1e-170, 1e170):
        nominal = [np.zeros((2, 2))]
        structures = [[scale * Z]]
        dt = 1 / scale
        ray = chord_ray_coefficients(nominal, structures, dt, [1], q=1)
        box = tv.chord_box(nominal, structures, dt, [1], q=1, grid_n=1)
        assert (ray.path, ray.a, ray.b, ray.radius(budget)) == pytest.approx(
            (1, 1, 0, budget)
        )
        assert (box.path, box.bound(), box.radius(budget)) == pytest.approx(
            (1, 1, budget)
        )


@pytest.mark.parametrize("phase", [1e-170, 1e170])
def test_chord_box_gram_survives_out_of_range_squared_phases(phase):
    box = tv.chord_box([np.zeros((2, 2))], [[phase * Z]], 1, [1], q=1, grid_n=1)
    assert box.A_gram / phase == pytest.approx(1.0)
    assert box.bound() / phase == pytest.approx(1.0)
    assert box.radius(0.1) * phase == pytest.approx(0.1)


def test_chord_box_uses_path_when_quadratic_coefficient_underflows():
    phase = 1e-170
    box = tv.chord_box(
        [np.zeros((2, 2))], [[phase * X], [phase * Z]], 1, [1, 1], q=1, grid_n=1
    )
    assert np.isinf(box.B)
    assert box.bound() == box.path
    assert box.radius(0.1) == 0.1 / box.path


def test_chord_box_scales_widths_before_forming_commutators():
    nominal = [np.zeros((2, 2))]
    unit = tv.chord_box(nominal, [[X], [Z]], 1, [1, 1], q=1, grid_n=1)
    scaled = tv.chord_box(
        nominal, [[1e-170 * X], [1e-170 * Z]], 1, [1e170, 1e170], q=1, grid_n=1
    )
    assert unit.B > 0
    assert (scaled.A, scaled.B, scaled.path) == pytest.approx(
        (unit.A, unit.B, unit.path)
    )


def test_iterative_margin_passes_the_centre_to_a_position_aware_radius():
    seen = []

    def radius(F, mu):
        seen.append(mu)
        return (F - 0.5) / 2.0

    result = iterative_margin(
        lambda mu: 1.0 - mu * mu, 2.0, 0.5, safe_radius_at_fn=radius
    )
    assert result.M == pytest.approx(np.sqrt(0.5), rel=1e-5)
    assert any(mu != 0.0 for mu in seen)


def test_directional_margin_recomputes_the_chord_radius():
    def build(mu):
        return [
            H + mu[0] * s0 + mu[1] * s1
            for H, s0, s1 in zip(H_LIST, *STRUCTURES, strict=True)
        ]

    def fidelity(mu):
        U = np.eye(2, dtype=complex)
        for k, H in enumerate(build(mu)):
            U = expm(-1j * DT[k] * H) @ U
        U0 = np.eye(2, dtype=complex)
        for k, H in enumerate(H_LIST):
            U0 = expm(-1j * DT[k] * H) @ U0
        return float(abs(np.trace(U0.conj().T @ U)) / 2)

    d = np.array([0.7, -0.4])
    radius = mp.chord_radius_fn(build, STRUCTURES, DT, [0, 0], d, 0.99, q=4)
    path = chord_ray_coefficients(H_LIST, STRUCTURES, DT, d, q=4).path
    assert radius(1.0, 0.0) >= np.arccos(0.99) / path
    result = mp.directional_margin(
        fidelity,
        [1.0, 1.0],
        0.99,
        d,
        build_H_list=build,
        Hhat_lists=STRUCTURES,
        dt=DT,
        chord_q=4,
        omega=(-5.0, 5.0),
    )
    for s in np.linspace(-result.M_minus, result.M_plus, 41):
        assert fidelity(s * d) >= 0.99 - 1e-12


def test_input_gauge_reference_values():
    G0 = [lb.generator(H, [LOWER, Z], [0.1, 0.05]) for H in H_LIST]
    Ks = [[lb.dissipator(Z)] * 2, [lb.hamiltonian_superop(X)] * 2]
    static = lb.input_gauge(G0, Ks, DT, x=[0.2, 0.3], q=4, nominal_amplification=1)
    box = lb.input_gauge(G0, Ks, DT, m=[0.2, 0.3], q=4, nominal_amplification=1)
    rho = np.array([[0.75, 0.25], [0.25, 0.25]])
    state = lb.input_gauge(
        G0, Ks, DT, x=[0.2, 0.3], q=4, rho0=rho, nominal_amplification=1
    )
    assert (static.value, box.value, state.value, static.correction) == pytest.approx(
        (
            0.49210599675483635,
            0.4948742220036976,
            0.2667792029841758,
            0.10266342736600464,
        ),
        rel=1e-10,
    )


def test_input_gauge_bounds_the_fidelity_change_and_the_diamond_gauge():
    G0 = [lb.generator(H, [LOWER, Z], [0.1, 0.05]) for H in H_LIST]
    Ks = [[lb.dissipator(Z)] * 2, [lb.hamiltonian_superop(X)] * 2]
    S0 = expm(DT[1] * G0[1]) @ expm(DT[0] * G0[0])
    for x in ([0.2, 0.0], [0.05, 0.3], [0.3, -0.2]):
        G = [g + x[0] * Ks[0][k] + x[1] * Ks[1][k] for k, g in enumerate(G0)]
        S = expm(DT[1] * G[1]) @ expm(DT[0] * G[0])
        change = abs(
            lb.process_fidelity(S, np.eye(2)) - lb.process_fidelity(S0, np.eye(2))
        )
        gauge = lb.input_gauge(G0, Ks, DT, x=x, q=64, nominal_amplification=1).value
        diamond = 0.5 * sum(
            dk * (2 * abs(x[0]) + 2 * abs(x[1])) for dk in DT
        )  # ||D[Z]||_diamond = 2 and ||-i[X, .]||_diamond = 2
        assert change <= gauge <= diamond


def test_input_gauge_special_cases():
    H = np.diag([1, -1, 0, 0]).astype(complex)
    gauge = lb.input_gauge(
        [np.zeros((16, 16), complex)], [[lb.hamiltonian_superop(H)]], 1.0, x=[1.0]
    )
    assert gauge.value == pytest.approx(np.linalg.norm(H) / 2)
    pointer = np.diag([1.0, 0.0])
    zero = lb.input_gauge(
        [np.zeros((4, 4), complex)], [[lb.dissipator(Z)]], 1.0, x=[1.0], rho0=pointer
    )
    assert zero.value < 1e-12
    with pytest.raises(ValueError):
        lb.input_gauge([np.zeros((4, 4))], [[lb.dissipator(Z)]], 1.0)


def test_signed_nominal_input_remainder_accounts_for_forward_growth():
    D = lb.dissipator(Z)
    G = [-3 * D, 4 * D]
    alpha = lb.time_local_factor(3)
    exact = np.exp(6) * -np.expm1(-8) / 8
    for cap in (None, alpha):
        gauge = lb.input_gauge(
            G,
            [[0 * D, D]],
            1,
            x=[1],
            q=1,
            amplification=alpha,
            nominal_amplification=cap,
        )
        assert gauge.value >= alpha * exact


def test_input_gauge_keeps_the_diamond_fallback():
    H = lb.hamiltonian_superop(10 * Z)
    D = lb.dissipator(Z)

    def exact_dnorm(generator):
        return 2 if np.array_equal(generator, D) else 20

    result = lb.input_gauge(
        [H],
        [[D]],
        1,
        x=[1],
        rho0=np.diag([1, 0]),
        q=1,
        nominal_amplification=1,
        dnorm=exact_dnorm,
    )
    assert result.value == pytest.approx(1)
    assert result.correction == 0
    stationary = lb.input_gauge([H], [[D]], 1, x=[1], rho0=np.diag([1, 0]), q=1)
    assert stationary.value == 0


def test_input_radius_fn_drives_a_rate_margin():
    def build(mu):
        return [lb.generator(H, [Z], [max(mu[0], 0.0)]) for H in H_LIST]

    U0 = np.eye(2, dtype=complex)
    for k, H in enumerate(H_LIST):
        U0 = expm(-1j * DT[k] * H) @ U0

    def process(s):
        G = build([s])
        S = expm(DT[1] * G[1]) @ expm(DT[0] * G[0])
        return lb.process_fidelity(S, U0)

    radius = lb.input_radius_fn(
        build, [[lb.dissipator(Z)] * 2], DT, [0.0], [1.0], 0.99, q=32
    )
    result = iterative_margin(
        process, 1.0, 0.99, omega=(0.0, 10.0), safe_radius_at_fn=radius
    )
    assert process(result.M_plus) >= 0.99 - 1e-12
    # At a unitary nominal the Choi input sees the full diamond norm of
    # D[Z], so the radius approaches the diamond radius from below as the
    # quadrature is refined.
    diamond_radius = 0.01 / (0.5 * sum(DT) * 2)
    assert 0.98 * diamond_radius <= radius(process(0.0), 0.0) <= diamond_radius


def test_time_local_helpers():
    assert lb.integrated_negativity(
        [[0.1, -0.2, 0.0], [-0.05, 0.0, 0.0]], [1, 2, 1]
    ) == pytest.approx(0.45)
    assert lb.time_local_factor(0.5) == pytest.approx(np.e)
    weighted = lb.integrated_negativity([[-1], [0.5]], 1, jump_norms=[2, 3])
    assert lb.time_local_factor(weighted) == pytest.approx(np.exp(8))
    with pytest.raises(ValueError):
        lb.integrated_negativity([[-1], [0.5]], 1, jump_norms=[2])
    G = [lb.dissipator(Z)]
    assert os_.open_speed(G, 1.0, amplification=2.0) == pytest.approx(
        2 * os_.open_speed(G, 1.0)
    )
    with pytest.raises(ValueError):
        lb.time_local_factor(-1.0)
    assert lb.time_local_mean_factor(0.2, 0.5) == pytest.approx(
        (np.exp(1.0) - np.exp(0.4)) / 0.6
    )
    assert lb.time_local_mean_factor(0.3, 0.3) == pytest.approx(np.exp(0.6))
    assert lb.time_local_mean_factor(0.2, 0.5) <= lb.time_local_factor(0.5)


SIGNED_GENERATORS = {
    "lindblad": lb.generator(0.7 * X, [Z, LOWER], [0.4, 0.3]),
    "reversed dephasing": -lb.dissipator(Z),
    "reversed decay": -lb.dissipator(LOWER),
    "mixed": lb.generator(0.7 * X, [Z, X, LOWER], [-0.5, 0.4, 0.2]),
    "non-Hermitian jumps": lb.dissipator(X + 0.5j * Y)
    - 0.6 * lb.dissipator(X - 0.2j * Z),
}


@pytest.mark.parametrize("name", SIGNED_GENERATORS)
def test_amplification_rate_is_the_one_sided_derivative(name):
    pytest.importorskip("cvxpy")
    L, h = SIGNED_GENERATORS[name], 1e-3
    rate = lb.amplification_rate(L)
    derivative = (lb.diamond_norm(np.eye(4) + h * L).raw - 1) / h
    assert rate.value >= rate.raw - 1e-6
    assert rate.value == pytest.approx(derivative, abs=5e-3)
    assert np.linalg.eigvalsh(rate.X)[0] >= 0


def _exact(A):
    """The real form of a stored complex matrix, as fractions."""
    A = np.asarray(A, dtype=complex)
    return np.vectorize(Fraction, otypes=[object])(
        np.block([[A.real, -A.imag], [A.imag, A.real]])
    )


def _positive_definite(A):
    """Exact elimination: a symmetric matrix is positive iff all pivots are."""
    A = A.copy()
    for k in range(len(A)):
        if A[k, k] <= 0:
            return False
        for i in range(k + 1, len(A)):
            A[i, k:] = A[i, k:] - A[i, k] / A[k, k] * A[k, k:]
    return True


@pytest.mark.parametrize("name", SIGNED_GENERATORS)
def test_amplification_rate_certificate_holds_in_exact_arithmetic(name):
    pytest.importorskip("cvxpy")
    L = SIGNED_GENERATORS[name]
    rate = lb.amplification_rate(L)
    J = _exact(lb.choi_matrix(L))
    J = (J + J.T) / 2
    C = _exact(rate.X)
    basis = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, -1]])
    B = _exact(basis)
    assert _positive_definite(C)
    assert _positive_definite(B.T @ (J + C) @ B)
    reduced = _exact(rate.X[:2, :2]) + _exact(rate.X[2:, 2:])
    half = Fraction(rate.value) / 2
    assert _positive_definite(half * _exact(np.eye(2)) - reduced)
    # The test can fail: a value one part in 10^4 smaller is not proved.
    if rate.value > 1e-3:
        less = half * (1 - Fraction(1, 10**4))
        assert not _positive_definite(less * _exact(np.eye(2)) - reduced)


def test_amplification_rate_does_not_depend_on_the_jumps():
    """D[n1] + D[n2] = D[X] + D[Z], so subtracting D[X]/2 stays Lindblad."""
    pytest.importorskip("cvxpy")
    n1, n2 = (X + Z) / np.sqrt(2), (X - Z) / np.sqrt(2)
    L = lb.dissipator(n1) + lb.dissipator(n2) - 0.5 * lb.dissipator(X)
    assert lb.integrated_negativity([[1], [1], [-0.5]], 1.0) == pytest.approx(0.5)
    assert 0 <= lb.integrated_amplification([L], 1.0) < 1e-6


def test_integrated_amplification_bounds_the_propagator():
    """A jump that changes in time and has norm above one."""
    pytest.importorskip("cvxpy")
    rng = np.random.default_rng(5)
    G, S, dt = [], np.eye(4, dtype=complex), [0.2, 0.3, 0.1]
    jumps = 0.0
    for h in dt:
        V = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        G.append(lb.generator(X, [V, Z], [-0.3, 0.2]))
        jumps += 0.3 * np.linalg.norm(V, 2) ** 2 * h
        S = expm(h * G[-1]) @ S
    Gamma = lb.integrated_amplification(G, dt)
    assert Gamma <= jumps + 1e-6
    assert lb.diamond_norm(S).raw <= lb.time_local_factor(Gamma) + 1e-6
    # For reversed dephasing the exponential is attained.
    reverse = -0.5 * lb.dissipator(Z)
    Gamma = lb.integrated_amplification([reverse], 1.0)
    assert Gamma == pytest.approx(lb.integrated_negativity([[-0.5]], 1.0), abs=1e-6)
    assert lb.diamond_norm(expm(reverse)).raw == pytest.approx(
        lb.time_local_factor(Gamma), rel=1e-5
    )


def test_amplification_rate_refuses_other_maps():
    pytest.importorskip("cvxpy")
    with pytest.raises(ValueError):
        lb.amplification_rate(np.eye(4))
    with pytest.raises(ValueError):
        lb.amplification_rate(1j * lb.dissipator(Z))
    with pytest.raises(ValueError):
        lb.amplification_rate(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        lb.integrated_amplification([lb.dissipator(Z)], -1.0)
    assert lb.amplification_rate(np.zeros((4, 4))).value == 0


def test_preparation_chain_bounds_the_angle():
    chain = [-(Z + h * X) for h in np.linspace(0, 0.5, 6)]
    total, links = st.preparation_chain_angle(chain)
    assert total == pytest.approx(0.23207650510869737, rel=1e-10)
    assert len(links) == 5
    first = np.linalg.eigh(chain[0])[1][:, 0]
    last = np.linalg.eigh(chain[-1])[1][:, 0]
    assert st.fs_angle(first, last) <= total
    angle, _ = st.eigen_link_angle(first, np.zeros((2, 2)))
    assert angle == pytest.approx(np.pi / 2)

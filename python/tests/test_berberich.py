# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Checks of the margins implied by Berberich et al. (arXiv:2509.08481 Thm 2.1)."""

from pathlib import Path

import numpy as np
import pytest

from qrobustness import (
    dH_structure,
    load_controllers,
    load_problem,
    perturbed_hamiltonians,
)
from qrobustness import berberich
from qrobustness.core import gate_fidelity, propagator

ROOT = Path(__file__).resolve().parents[2]
CTRL = ROOT / "data/controllers/problem9_tf15_K32_quasi-newton"

SZ = np.diag([1.0, -1.0]).astype(complex)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)

FT = 0.999
FT_HAND = 0.99


def test_single_gate_commuting_analytic():
    """Single interval, perturbation commuting with the drift. The depth
    term vanishes (tau = 1) and the bound reduces to the exact rotation
    angle, so the implied margin matches the analytic crossing."""
    dt = 1.0
    H_list = [0.3 * SZ]
    dH_list = [SZ]  # commutes: perturbed gate exp(-i(0.3+m)Z)
    mb = berberich.margin(H_list, dH_list, dt, FT, uncertainty="independent")
    # tau=1: a = 0, b = dt*||Z|| = 1, m = sin(arccos FT) exactly.
    assert mb.m == pytest.approx(np.sin(np.arccos(FT)), rel=1e-12)
    # That certified perturbation does keep F >= FT: F = cos(m*t)
    # for that commuting rotation (trace fidelity of exp(-imZ)).
    U0 = propagator(H_list, dt)
    U = propagator([H_list[0] + mb.m * dH_list[0]], dt)
    assert gate_fidelity(U, U0) >= FT - 1e-12


def test_classes_and_safety_on_ensemble():
    """Both uncertainty classes stay positive and ordered on real data, and
    a constant perturbation at the systematic margin still meets FT. The
    constant class may credit coherent averaging, so its gamma must lie
    below the independent one."""
    problem = load_problem(CTRL / "problem9.mat")
    c = load_controllers(CTRL / "controllers.csv", 1e-4)[0]
    dt = c["tf"] / c["tau"]
    for tag in ("H0", "H1", "H2"):
        H_list = perturbed_hamiltonians(
            problem["H0"], problem["H1"], problem["H2"], c["u1"], c["u2"], tag, 0.0
        )
        dH = dH_structure(
            problem["H0"], problem["H1"], problem["H2"], c["u1"], c["u2"], tag
        )
        mb_i = berberich.margin(
            H_list, dH, dt, FT, nominal_error=c["error"], uncertainty="independent"
        )
        mb_s = berberich.margin(
            H_list, dH, dt, FT, nominal_error=c["error"], uncertainty="systematic"
        )
        assert mb_i.m > 0 and mb_s.m > 0
        assert mb_s.magnus_ok
        # The constant class credits coherent averaging: gamma_sys < gamma_ind.
        assert mb_s.gamma < mb_i.gamma
        # Safety spot-check: a constant perturbation at the systematic
        # margin keeps the achieved gate inside the certified deviation
        # from the nominal product. F >= FT after absorption implies
        # F(U0, U(m)) >= cos(arcsin(s_T)). Check the threshold against
        # the target.
        U = propagator(
            [
                np.asarray(H_list[k]) + mb_s.m * np.asarray(dH[k])
                for k in range(c["tau"])
            ],
            dt,
        )
        assert gate_fidelity(U, problem["Uf"]) >= FT - 1e-12


def test_two_interval_hand_formula_both_classes():
    """Two intervals, norms 1 and 2: both classes match the closed form.

    independent uses the mean spectral norm. systematic uses the supplied
    Kosut rate w_avg and does not recompute it.
    """
    from qrobustness.kosut import UncertaintyRates

    dt = 0.5
    H = [0.2 * SZ, 0.4 * SZ]
    dH = [SZ, 2.0 * SZ]
    w = np.array([1.0, 2.0])
    tau = 2
    w_max = 2.0
    budget = np.arccos(FT_HAND)
    s_T = np.sin(budget)
    a_depth = tau * (tau - 1) / 2.0 * (dt * w_max) ** 2
    b_i = tau * dt * float(np.mean(w))
    m_i = 2.0 * s_T / (b_i + np.sqrt(b_i * b_i + 4.0 * a_depth * s_T))
    rates = UncertaintyRates(w_unc=2.0, w_avg=0.3, w_dev=0.1, T=tau * dt)
    a_s = a_depth + dt**2 * float(np.sum(w**2)) / 2.0
    b_s = rates.T * rates.w_avg
    m_s = 2.0 * s_T / (b_s + np.sqrt(b_s * b_s + 4.0 * a_s * s_T))

    got_i = berberich.margin(H, dH, dt, FT_HAND, uncertainty="independent")
    got_s = berberich.margin(H, dH, dt, FT_HAND, uncertainty="systematic", rates=rates)
    assert got_i.m == pytest.approx(m_i, rel=1e-12)
    assert got_s.m == pytest.approx(m_s, rel=1e-12)
    assert got_s.b == pytest.approx(b_s, rel=1e-12)
    assert got_i.magnus_ok == (got_i.m * dt * got_i.w_max < np.pi)
    assert got_s.magnus_ok


def test_nominal_error_out_of_range_is_rejected():
    """An error outside [0, 1] is rejected. It is not turned into a NaN
    margin.
    """
    with pytest.raises(ValueError, match="nominal_error"):
        berberich.margin([0.3 * SZ], [SZ], 1.0, FT, nominal_error=1.5)


def test_vacuous_when_budget_exhausted():
    """Nominal error past the threshold leaves no budget. The bound has to
    report itself vacuous and return zero, not a small positive margin.
    """
    mb = berberich.margin([0.3 * SZ], [SX], 1.0, FT, nominal_error=0.01)
    assert mb.vacuous and mb.m == 0.0


def test_systematic_margin_refuses_a_failed_magnus_condition(monkeypatch):
    monkeypatch.setattr("qrobustness.berberich.np.pi", 1e-30)
    H = [np.eye(2, dtype=complex)]
    dH = [np.eye(2, dtype=complex)]
    with pytest.raises(ValueError, match="Magnus"):
        berberich.margin(H, dH, 0.1, 0.99, uncertainty="systematic")
    # The trajectory form reads each interval through the same logarithm.
    with pytest.raises(ValueError, match="Magnus"):
        berberich.margin(H, dH, 0.1, 0.99, uncertainty="independent")


def test_centred_shared_reference_and_consistency():
    """Centred margins (reference values shared with test_berberich.m) and the
    guard against mixing centred and raw rates."""
    from qrobustness import kosut

    eye = np.eye(2, dtype=complex)
    Z1, Z2 = np.kron(SZ, eye), np.kron(eye, SZ)
    X1, X2 = np.kron(SX, eye), np.kron(eye, SX)
    drift = np.pi * Z1 @ Z2 + np.pi * (Z1 - Z2) / 10
    H = [drift + np.sin(1.7 * k) * X1 + np.cos(2.3 * k + 0.5) * X2 for k in range(1, 6)]
    ind = berberich.margin(H, [drift] * 5, 0.3, FT, centred=True)
    sys_ = berberich.margin(
        H, [drift] * 5, 0.3, FT, uncertainty="systematic", centred=True
    )
    assert ind.w_max == pytest.approx(1.1 * np.pi, rel=1e-12)
    assert ind.m == pytest.approx(0.008476295194874113, rel=1e-10)
    assert sys_.m == pytest.approx(0.008775329899594, rel=1e-8)
    raw = berberich.margin(H, [drift] * 5, 0.3, FT)
    assert ind.m > raw.m
    with pytest.raises(ValueError):
        berberich.margin(
            H,
            [drift] * 5,
            0.3,
            FT,
            uncertainty="systematic",
            rates=kosut.uncertainty_rates(H, [drift] * 5, 0.3),
            centred=True,
        )


def test_best_shift_margin_shared_reference():
    """Shared with test_berberich.m: the searched systematic shift beats both
    the raw and the centred structure. Independent is the centring.
    """
    eye = np.eye(2, dtype=complex)
    Z1, Z2 = np.kron(SZ, eye), np.kron(eye, SZ)
    X1, X2 = np.kron(SX, eye), np.kron(eye, SX)
    drift = np.pi * Z1 @ Z2 + np.pi * (Z1 - Z2) / 10
    H = [drift + np.sin(1.7 * k) * X1 + np.cos(2.3 * k + 0.5) * X2 for k in range(1, 6)]
    D = [drift] * 5
    sys_ = berberich.best_shift_margin(H, D, 0.3, FT, uncertainty="systematic")
    ind = berberich.best_shift_margin(H, D, 0.3, FT)
    assert sys_.m == pytest.approx(0.00907294331881366, rel=1e-9)
    assert sys_.shift == pytest.approx(-0.1943427259002963, abs=1e-8)
    assert ind.m == pytest.approx(0.008476295194874113, rel=1e-10)
    for c in (False, True):
        ref = berberich.margin(H, D, 0.3, FT, uncertainty="systematic", centred=c)
        assert sys_.m >= ref.m


# ---------------------------------------------------------------------------
# The full circuit bound, Eq. (11) of arXiv:2509.08481v2
# ---------------------------------------------------------------------------

BETA = float(np.arccos(FT))


def _shared_model():
    """The five-interval CNOT-type model shared with test_berberich.m."""
    eye = np.eye(2, dtype=complex)
    Z1, Z2 = np.kron(SZ, eye), np.kron(eye, SZ)
    X1, X2 = np.kron(SX, eye), np.kron(eye, SX)
    drift = np.pi * Z1 @ Z2 + np.pi * (Z1 - Z2) / 10
    H = [drift + np.sin(1.7 * k) * X1 + np.cos(2.3 * k + 0.5) * X2 for k in range(1, 6)]
    C1 = [np.cos(2.3 * k + 0.5) * X2 for k in range(1, 6)]
    return H, [drift] * 5, C1


def _conditional_idle():
    P1 = np.diag([0.0, 1.0]).astype(complex)
    return np.kron(P1, SX), np.kron(P1, SZ)


def _root(f, lo=0.0, hi=1.0):
    from scipy.optimize import brentq

    return brentq(f, lo, hi, xtol=1e-17, rtol=1e-15)


def test_circuit_conditional_idle_matches_the_analytic_radius():
    """Two halves as gates: the trace form certifies sqrt2 a + a^2 <= sin beta
    (0.030938 at F_T = 0.999). The spectral form is
    sqrt2 a + 2 asin(a^2/2) <= beta, just below the sensitivity-aware
    sqrt2 a + a^2 <= beta. The trajectory relaxation is exact here
    (constant generators, orthogonal).
    """
    A, B = _conditional_idle()
    zero = np.zeros((4, 4), dtype=complex)
    a_tr = _root(lambda a: np.sqrt(2) * a + a * a - np.sin(BETA))
    a_sp = _root(lambda a: np.sqrt(2) * a + 2 * np.arcsin(a * a / 2) - BETA)
    a_ch = _root(lambda a: np.sqrt(2) * a + a * a - BETA)
    assert a_tr == pytest.approx(0.030938053367706, rel=1e-12)
    assert 0 < a_ch - a_sp < 1e-10
    tr = berberich.circuit_static_margin([zero, zero], [A, B], 1.0, BETA, "trace")
    sp = berberich.circuit_static_margin([zero, zero], [A, B], 1.0, BETA, "spectral")
    assert tr.m == pytest.approx(a_tr, rel=1e-11)
    assert sp.m == pytest.approx(a_sp, rel=1e-11)
    tv = berberich.circuit_trajectory_coefficients([zero, zero], [A, B], 1.0)
    assert berberich.circuit_trajectory_margin(tv, BETA, "trace") == pytest.approx(
        a_tr, rel=1e-11
    )
    assert tv.margin(BETA, "spectral") == pytest.approx(a_sp, rel=1e-11)
    # The phase box maximum of C + s is at a corner.
    xs = np.linspace(-a_tr, a_tr, 21)
    worst = max(sum(berberich.circuit_terms([x * A, z * B])) for x in xs for z in xs)
    assert worst == pytest.approx(np.sqrt(2) * a_tr + a_tr**2, rel=1e-12)


@pytest.mark.parametrize("N", [2, 3, 5])
def test_circuit_exact_idle_and_identity_shift(N):
    """diag(1, -1, 0, ...) idle: m T <= sin beta for any number of gates.

    An identity component of the structure does not change the margin.
    """
    D = np.zeros((N, N), dtype=complex)
    D[0, 0], D[1, 1] = 1.0, -1.0
    T, tau = 2.0, 4
    zero = [np.zeros((N, N))] * tau
    r = berberich.circuit_static_margin(zero, [D] * tau, T / tau, BETA)
    assert r.m * T == pytest.approx(np.sin(BETA), rel=1e-11)
    shifted = berberich.circuit_static_margin(
        zero, [D + 0.7 * np.eye(N)] * tau, T / tau, BETA
    )
    assert shifted.m == pytest.approx(r.m, rel=1e-11)


def test_circuit_shared_reference_values():
    """Shared with test_berberich.m."""
    H, D5, C1 = _shared_model()
    G, phase = berberich.interval_error_generators(H, D5, 0.3, 0.01)
    C, s = berberich.circuit_terms(G)
    assert C == pytest.approx(0.0006327789993425287, rel=1e-9)
    assert s == pytest.approx(0.04797631966005246, rel=1e-11)
    assert phase == pytest.approx(0.011281907967742973, rel=1e-9)
    ref = {
        ("D5", "trace"): (0.009207442266275366, 0.009208360210715017),
        ("D5", "spectral"): (0.009210476075650686, 0.009211394614494672),
        ("C1", "trace"): (0.06450655023902535, 0.06444134581009636),
        ("C1", "spectral"): (0.06452762357621039, 0.06446237692632556),
    }
    tv_ref = {
        "D5": (0.008476295194874112, 0.008479073747739228, 6.085568900783369),
        "C1": (0.041105037230233114, 0.04111851853219203, 1.2277469227560767),
    }
    for name, dH in (("D5", D5), ("C1", C1)):
        for form in ("trace", "spectral"):
            r = berberich.circuit_static_margin(H, dH, 0.3, BETA, form)
            plus, minus = ref[(name, form)]
            assert r.m_plus == pytest.approx(plus, rel=1e-10)
            assert r.m_minus == pytest.approx(minus, rel=1e-10)
            assert r.m == min(r.m_plus, r.m_minus)
        tv = berberich.circuit_trajectory_coefficients(H, dH, 0.3)
        m_tr, m_sp, a_gram = tv_ref[name]
        assert tv.margin(BETA, "trace") == pytest.approx(m_tr, rel=1e-10)
        assert tv.margin(BETA, "spectral") == pytest.approx(m_sp, rel=1e-10)
        assert tv.a_gram == pytest.approx(a_gram, rel=1e-10)
    # The trajectory relaxation is never weaker than the interval-wise form.
    old = berberich.best_shift_margin(H, D5, 0.3, FT).m
    assert tv_ref["D5"][0] >= old * (1 - 1e-12)


def test_circuit_window_gram_matches_worst_case_box():
    """The whole-pulse window bound is the A of worstcase.worst_case_box."""
    from qrobustness import worstcase

    H, D5, C1 = _shared_model()
    for dH in (D5, C1):
        tv = berberich.circuit_trajectory_coefficients(H, dH, 0.3)
        box = worstcase.worst_case_box(H, [dH], 0.3, [1.0])
        assert tv.a_suffix[0] == pytest.approx(box.A, rel=1e-12)
        assert np.all(np.diff(tv.a_suffix) <= 1e-12)


@pytest.mark.parametrize("x", [0.004, 0.03, 0.12, -0.25])
def test_circuit_bounds_hold_exactly(x):
    """At constant offsets, including ones far past the margin, the
    theorem trace bound and spectral (worst-case) form hold for the exact
    propagators. A failure is a wrong bound, not a tolerance."""
    from qrobustness.worstcase import worst_case_amplitude

    H, D5, C1 = _shared_model()
    for dH in (D5, C1):
        G, _ = berberich.interval_error_generators(H, dH, 0.3, x)
        C, s = berberich.circuit_terms(G)
        U0 = propagator(H, 0.3)
        U = propagator([h + x * d for h, d in zip(H, dH, strict=True)], 0.3)
        F = abs(np.trace(U0.conj().T @ U) / 4) ** 2
        assert F >= 1 - (C + s) ** 2 - 1e-12
        angle = berberich.circuit_angle(C, s, "spectral")
        if angle < np.pi / 2:
            assert worst_case_amplitude(U, U0) >= np.cos(angle) - 1e-12


def test_circuit_trajectory_bounds_hold_for_switching_trajectories():
    """Random sign-switching trajectories with |delta| <= m, sampled on 16
    slices per interval: exact (C, s) of the interval generators stay below
    the relaxation at m. Each generator is within its stated remainder of
    the first-order term."""
    from scipy.linalg import expm, logm

    rng = np.random.default_rng(20261218)
    H, D5, C1 = _shared_model()
    dt, sub = 0.3, 16
    h = dt / sub
    for dH in (D5, C1):
        tv = berberich.circuit_trajectory_coefficients(H, dH, dt)
        for m in (0.01, 0.06):
            phi = m * dt * tv.w
            kappa = phi / np.sin(phi)
            C_b, s_b = tv.terms(m)
            for _ in range(4):
                V = np.eye(4, dtype=complex)
                Gs = []
                for k, (Hk, Ak) in enumerate(zip(H, dH, strict=True)):
                    delta = m * rng.choice([-1.0, 1.0], size=sub)
                    U, A1 = np.eye(4, dtype=complex), np.zeros((4, 4), complex)
                    for i, d in enumerate(delta):
                        U = expm(-1j * h * (Hk + d * Ak)) @ U
                        # Exact slice integral of d e^{iHt} A e^{-iHt}.
                        lam, Q = np.linalg.eigh(Hk)
                        om = lam[:, None] - lam[None, :]
                        t1, t2 = i * h, (i + 1) * h
                        with np.errstate(invalid="ignore", divide="ignore"):
                            ph = np.where(
                                om == 0,
                                t2 - t1,
                                (np.exp(1j * om * t2) - np.exp(1j * om * t1))
                                / (1j * om),
                            )
                        A1 += d * Q @ ((Q.conj().T @ Ak @ Q) * ph) @ Q.conj().T
                    E = expm(1j * dt * Hk) @ U
                    Gk = 1j * logm(E)
                    Gk = 0.5 * (Gk + Gk.conj().T)
                    D = Gk - A1
                    w = np.linalg.eigvalsh(0.5 * (D + D.conj().T))
                    rem = 0.5 * (w[-1] - w[0])
                    assert rem <= kappa[k] * m * m * tv.rho[k] + 1e-12
                    Gs.append(V.conj().T @ Gk @ V)
                    V = expm(-1j * dt * Hk) @ V
                C, s = berberich.circuit_terms(Gs)
                assert C <= C_b + 1e-12
                assert s <= s_b + 1e-12

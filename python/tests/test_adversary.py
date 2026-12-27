# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Adversarial trajectory witnesses (qrobustness.adversary).

Reference values are shared with matlab/tests/test_adversary.m. Both
engines take the same deterministic search decisions and agree to rounding."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from qrobustness import adversary as adv
from qrobustness.timevarying import tv_fidelity_and_gradient
from qrobustness.worstcase import worst_case_amplitude

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)
I2 = np.eye(2)
U1 = [0.9, -0.4, 1.1, 0.3, -0.8, 0.5]
U2 = [0.2, 0.7, -0.6, 1.0, 0.4, -0.3]
DT = 0.25
DELTA = np.array([0.02, -0.01, 0.03, 0.0, -0.02, 0.01])


def _fixture():
    """Two qubits, six intervals; the target is the nominal gate with a
    0.01 X2 kick on the first interval, so F0 < 1."""
    H0 = 0.7 * np.kron(Z, Z)
    X1, X2 = np.kron(X, I2), np.kron(I2, X)
    H = [H0 + a * X1 + b * X2 for a, b in zip(U1, U2, strict=True)]
    S = [a * X1 for a in U1]
    Uf = np.eye(4, dtype=complex)
    for k, h in enumerate(H):
        Uf = expm(-1j * DT * (h + (0.01 if k == 0 else 0.0) * X2)) @ Uf
    return H, S, Uf


REF_VALUE = {"avg": 0.9998622763761147, "wc": 0.9998320406371047}
REF_GRAD = {
    "avg": [
        -0.002838775970009649,
        0.0015302238140702776,
        -0.004477291898799259,
        -0.0011612955156547256,
        0.00260453136242227,
        -0.0011452053002084398,
    ],
    "wc": [
        -0.003336587354151866,
        0.0017556113606200646,
        -0.005000375667057327,
        -0.0012583937047842167,
        0.0026799690387147132,
        -0.0010950103289851369,
    ],
}
REF_DIRECTIONS = [
    ("gradient", [-1, 1, 1, -1, 1, -1]),
    ("const+", [1, 1, 1, 1, 1, 1]),
    ("const-", [-1, -1, -1, -1, -1, -1]),
    ("gram1+", [1, -1, 1, 1, -1, 1]),
    ("gram1-", [-1, 1, -1, -1, 1, -1]),
    ("gram2+", [1, -1, 1, -1, 1, -1]),
    ("gram2-", [-1, 1, -1, 1, -1, 1]),
    ("square1", [1, 1, 1, -1, -1, -1]),
    ("square2", [1, 1, -1, -1, 1, 1]),
    ("square3", [1, -1, -1, 1, -1, -1]),
]
#: (m_adv, m_ray, m_const, start, levels, evaluations) at F_T = 0.999.
REF_WITNESS = {
    "avg": (
        0.053073028702257885,
        0.053073028702257885,
        0.12729462965712002,
        "ray:gram1-",
        8,
        1416,
    ),
    "wc": (
        0.05071022232527861,
        0.05071022232527861,
        0.12054349408440651,
        "ray:warm",
        8,
        1473,
    ),
}


def rel(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


@pytest.mark.parametrize("case", adv.CASES)
def test_value_and_gradient_reference(case):
    H, S, Uf = _fixture()
    F, g, psi = adv.trajectory_value_and_gradient(H, S, DELTA, DT, Uf, case)
    assert rel(F, REF_VALUE[case])
    assert np.allclose(g, REF_GRAD[case], rtol=0, atol=1e-11)
    assert (psi is None) == (case == "avg")
    F2, _ = adv.trajectory_value(H, S, DELTA, DT, Uf, case)
    assert F2 == F


@pytest.mark.parametrize("case", adv.CASES)
def test_gradient_matches_central_differences(case):
    H, S, Uf = _fixture()
    _, g, _ = adv.trajectory_value_and_gradient(H, S, DELTA, DT, Uf, case)
    h = 1e-6
    fd = [
        (
            adv.trajectory_value(H, S, DELTA + h * e, DT, Uf, case)[0]
            - adv.trajectory_value(H, S, DELTA - h * e, DT, Uf, case)[0]
        )
        / (2 * h)
        for e in np.eye(len(H))
    ]
    assert np.allclose(g, fd, rtol=0, atol=1e-8)


def test_average_case_agrees_with_timevarying():
    H, S, Uf = _fixture()
    F, g, _ = adv.trajectory_value_and_gradient(H, S, DELTA, DT, Uf, "avg")
    F2, g2 = tv_fidelity_and_gradient(H, S, DELTA, DT, Uf)
    assert abs(F - F2) <= 1e-14 and np.allclose(g, g2, rtol=0, atol=1e-14)


def test_arc_state_attains_the_worst_case_amplitude():
    H, S, Uf = _fixture()
    _, _, Pref = adv._segments(H, S, DELTA, DT)
    F, psi = adv.arc_state(Uf.conj().T @ Pref[-1])
    assert abs(np.linalg.norm(psi) - 1) <= 1e-14
    assert abs(F - worst_case_amplitude(Pref[-1], Uf)) <= 1e-12
    # 0 in the numerical range: eigenvalues spread over more than a half circle.
    assert adv.arc_state(np.diag(np.exp(1j * np.array([0.0, 2.0, 4.0]))))[0] == 0.0


def test_gram_and_directions_reference():
    H, S, Uf = _fixture()
    G = adv.sensitivity_gram(H, S, DT)
    assert np.allclose(G, G.T) and np.min(np.linalg.eigvalsh(G)) >= -1e-14
    assert rel(np.trace(G), 0.1955098411415019)
    assert rel(G[0, 1], -0.02094613641344077) and rel(G[2, 5], 0.018151586931450057)
    _, g0, _ = adv.trajectory_value_and_gradient(H, S, np.zeros(6), DT, Uf, "avg")
    dirs = adv.witness_directions(g0, G, 2, 3)
    assert [(lab, s.astype(int).tolist()) for lab, s in dirs] == REF_DIRECTIONS


def test_square_waves_have_j_sign_changes():
    for tau in (8, 20, 96):  # j < tau, else the waves alias
        dirs = adv.witness_directions(np.ones(tau), np.eye(tau), 0, 6)
        for j, (_, s) in enumerate(dirs[3:], start=1):
            assert int(np.sum(s[1:] != s[:-1])) == j


def test_descend_box_stays_in_the_box_and_descends():
    H, S, Uf = _fixture()

    def fun(x):
        return adv.trajectory_value_and_gradient(H, S, x, DT, Uf, "avg")

    F0 = fun(np.zeros(6))[0]
    F, x, _, it, ev = adv.descend_box(fun, np.full(6, 0.5), 0.03, 0.0, maxiter=50)
    assert (
        np.max(np.abs(x)) <= 0.03 and F <= fun(np.clip(np.full(6, 0.5), -0.03, 0.03))[0]
    )
    assert F < F0 and it >= 1 and ev >= it + 1


def test_witness_reference_and_soundness():
    H, S, Uf = _fixture()
    warm = None
    for case in adv.CASES:
        w = adv.trajectory_witness(H, S, DT, Uf, 0.999, case, warm=warm)
        m_adv, m_ray, m_const, start, levels, evals = REF_WITNESS[case]
        assert w.found and rel(w.m_adv, m_adv) and rel(w.m_ray, m_ray)
        assert rel(w.m_const, m_const) and w.start == start
        assert w.levels == levels and w.evaluations == evals
        # The witness is what it claims: in the box and below the threshold.
        assert np.max(np.abs(w.delta)) == w.m_adv
        F, psi = adv.trajectory_value(H, S, w.delta, DT, Uf, case)
        assert F == w.F_adv < 0.999
        if case == "wc":
            _, _, Pref = adv._segments(H, S, w.delta, DT)
            W = Uf.conj().T @ Pref[-1]
            assert abs(abs(np.vdot(psi, W @ psi)) - F) <= 1e-14
        warm = w.delta
    # The worst case is at most the average case (F_wc <= F).
    assert REF_WITNESS["wc"][0] <= REF_WITNESS["avg"][0]


def test_nominal_violation_and_no_witness():
    H, S, Uf = _fixture()
    w = adv.trajectory_witness(H, S, DT, Uf, 0.9999999, "avg")
    assert w.found and w.m_adv == 0.0 and w.start == "nominal"
    # A structure that commutes with everything cannot lower |Tr|: no witness.
    w = adv.trajectory_witness(
        H, [np.eye(4, dtype=complex)] * 6, DT, Uf, 0.999, "avg", m_cap=0.5
    )
    assert not w.found and np.isnan(w.m_adv) and w.delta is None


def test_unknown_case_is_rejected():
    H, S, Uf = _fixture()
    with pytest.raises(ValueError):
        adv.trajectory_value(H, S, DELTA, DT, Uf, "best")

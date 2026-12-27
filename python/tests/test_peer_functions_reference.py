# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Library functions whose MATLAB/Octave peers were added last, against
shared values.

``matlab/tests/test_peer_functions.m`` asserts the same values. They cover
``kosut.gram_model`` and ``dual_model``, and the ``lindblad`` helpers
``frechet_derivative``, ``choi_roundtrip_exact``, the coherence times,
``open_structure_constants`` and ``make_open_fidelity_fn``. They also
cover ``multiparam.make_multiparam_fidelity_fn``, ``SafeUnion.add`` and
``contains``, ``JointGauge.contains``, ``AngularGauge.contains`` and
``berberich.CircuitTrajectory.certifies``. The remaining peers are
``optimize.pack_controls``, ``unpack_controls`` and the alias
``timevarying.tv_bracket``. Values combine LAPACK results (eigh, expm),
which differ in the last bits, and are held to 1e-12 relative (1e-14
absolute for entries of order 1e-2). ``open_structure_constants`` is held
to its solver-free value. Peers have no SDP solver and use the verified
solver-free diamond norm (``diamond_norm_free`` here). Its subgradient
descent follows a different eigenbasis in each engine (1e-7 relative, as
in open-system table parity)."""

from __future__ import annotations

import numpy as np
import pytest

from qrobustness import berberich as bb
from qrobustness import kosut
from qrobustness import lindblad as lb
from qrobustness import multiparam as mp
from qrobustness import optimize as op
from qrobustness import timevarying as tv
from qrobustness.core import propagator

#: Relative rounding of values built from eigh and expm.
RTOL = 1e-12

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1.0, -1.0]).astype(complex)
SM = np.array([[0, 1], [0, 0]], complex)
I2 = np.eye(2)
U = np.array([0.3, -0.7, 1.2, 0.5])
DT = 0.3


def _qubit():
    """Four intervals of a driven qubit, structures with a trace part."""
    H = [1.1 * X + u * Z for u in U]
    dH = [u * X + 0.1 * I2 + 0.4 * Z for u in U]
    return H, dH


def test_gram_model():
    """The Gram data and its value at two shifts, qubit and qutrit."""
    H, dH = _qubit()
    g = kosut.gram_model(H, dH, DT)
    assert (g.q, g.N) == (8, 2)
    assert g.h == pytest.approx(0.0375, rel=1e-15)
    assert g.s_b == pytest.approx(944.800617010959, rel=RTOL)
    assert g.corr == pytest.approx(0.034466879211289075, rel=RTOL)
    assert g.value(0.0) == pytest.approx(0.787965182743786, rel=RTOL)
    assert g.value(0.37) == pytest.approx(0.9579651827437862, rel=RTOL)
    assert kosut.trajectory_gram_bound(H, dH, DT) == g.value(0.0)
    A = np.array([[1, 0.2, 0], [0.2, -0.5, 0.3j], [0, -0.3j, 0.1]], complex)
    B = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], complex)
    C = np.diag([0.5, 0.2, -0.4]).astype(complex)
    g3 = kosut.gram_model([A + u * B for u in U], [C + u * B for u in U], DT, 4)
    assert g3.N == 3
    assert g3.s_b == pytest.approx(453.06805822912463, rel=RTOL)
    assert g3.value(0.0) == pytest.approx(1.2165299646766157, rel=RTOL)
    assert g3.value(-0.2) == pytest.approx(1.3951431370438985, rel=RTOL)


def test_dual_model():
    """The qubit dual-grid data and its value at two shifts."""
    H, dH = _qubit()
    d = kosut.dual_model(H, dH, DT)
    assert d.lo == pytest.approx(0.679055615442562, rel=RTOL)
    assert d.cos_rho == pytest.approx(0.9997558295653994, rel=1e-15)
    assert d.value(0.0) == pytest.approx(0.7792214612419435, rel=RTOL)
    assert d.value(0.37) == pytest.approx(0.9492214612419435, rel=RTOL)
    assert kosut.trajectory_dual_bound(H, dH, DT) == (d.lo, d.value(0.0))


def test_frechet_and_choi():
    """Block-expm Frechet derivative of a damped qubit; exact Choi round trip."""
    G = lb.generator(0.5 * Z + 0.2 * X, [SM], [0.3])
    D = lb.frechet_derivative(G, lb.dissipator(Z), 0.7)
    assert np.linalg.norm(D) == pytest.approx(1.7763541329012789, rel=RTOL)
    assert D[0, 3].real == pytest.approx(-0.006783602143033485, abs=1e-14)
    assert D[1, 2].real == pytest.approx(-0.015177536281963137, abs=1e-14)
    assert abs(D[0, 3].imag) < 1e-15 and abs(D[1, 2].imag) < 1e-15
    # Against a central difference of the channel itself.
    h = 1e-6
    E = lb.dissipator(Z)
    fd = (lb.channel([G + h * E], 0.7) - lb.channel([G - h * E], 0.7)) / (2 * h)
    assert np.max(np.abs(fd - D)) < 1e-8
    assert lb.choi_roundtrip_exact(lb.channel([G], 0.7))


def test_coherence_times():
    """T_1, T_phi, T_2 and their inverse, with the edge cases."""
    assert lb.relaxation_time(0.25) == 4.0
    assert lb.relaxation_time(0.0) == np.inf
    assert lb.dephasing_time(0.25) == 2.0
    assert lb.dephasing_time(0.0) == np.inf
    assert lb.coherence_time(0.1, 0.2) == pytest.approx(10.0 / 3.0, rel=1e-15)
    assert lb.coherence_time(0.0) == np.inf
    assert lb.rates_from_times(4.0, 6.0) == pytest.approx(
        (0.02083333333333333, 0.25), rel=1e-15
    )
    assert lb.rates_from_times(np.inf, np.inf) == (0.0, 0.0)
    assert lb.rates_from_times(4.0, 8.0) == (0.0, 0.25)
    for bad in (
        lambda: lb.relaxation_time(-1.0),
        lambda: lb.dephasing_time(-1.0),
        lambda: lb.coherence_time(0.1, -0.1),
        lambda: lb.rates_from_times(0.0, 1.0),
        lambda: lb.rates_from_times(1.0, 2.5),
    ):
        with pytest.raises(ValueError):
            bad()


def test_open_structure_constants_solver_free_value():
    """L_j from the solver-free bound (the peers' value) and from the SDP."""
    Gd, Ga = lb.dissipator(Z), lb.dissipator(SM)
    free = [0.5 * (0.2 + 0.3) * lb.diamond_norm_free(G).value for G in (Gd, Ga)]
    assert free[0] == pytest.approx(0.5000000000349275, rel=1e-7)
    assert free[1] == pytest.approx(0.5000000000479854, rel=1e-7)
    pytest.importorskip("cvxpy")
    L, diags = lb.open_structure_constants([[Gd, Gd], [Ga, Ga]], [0.2, 0.3])
    # Both are verified upper bounds on 0.5 (0.2 + 0.3) ||G||_diamond = 0.5.
    assert len(diags) == 2 and len(diags[0]) == 2
    assert np.all(L >= 0.5) and np.all(L <= 0.5 + 1e-6)


def test_make_open_fidelity_fn():
    """F^pro of a damped and dephased three-interval qubit."""
    Hs = [0.5 * Z + 0.2 * X + 0.3 * k * X for k in range(3)]

    def build(mu):
        return [lb.generator(h, [SM, Z], [mu[0], mu[1]]) for h in Hs]

    fn = lb.make_open_fidelity_fn(build, 0.4, np.eye(2))
    assert fn([0.1, 0.05]) == pytest.approx(0.4130789031417833, rel=RTOL)
    fn = lb.make_open_fidelity_fn(build, 0.4, propagator(Hs, 0.4))
    assert fn(np.array([0.1, 0.05])) == pytest.approx(0.8892883197785043, rel=RTOL)
    assert fn([0.0, 0.0]) == pytest.approx(1.0, abs=1e-14)


def test_make_multiparam_fidelity_fn():
    """Relative-amplitude perturbations of all and of two structures."""
    u1 = np.array([0.4, -0.3, 0.8, 0.1, -0.6])
    u2 = np.array([-0.2, 0.5, 0.3, -0.7, 0.9])
    H0, H1, H2 = 0.5 * Z, X, Y
    Uf = propagator([H0 + a * H1 + b * H2 for a, b in zip(u1, u2, strict=True)], 0.25)
    fn = mp.make_multiparam_fidelity_fn(H0, H1, H2, u1, u2, Uf, 0.25)
    assert fn([0.01, -0.02, 0.03]) == pytest.approx(0.9999693877432794, rel=RTOL)
    assert fn([0.0, 0.0, 0.0]) == pytest.approx(1.0, abs=1e-14)
    fn = mp.make_multiparam_fidelity_fn(
        H0, H1, H2, u1, u2, Uf, 0.25, structures=("H2", "H0")
    )
    assert fn([0.05, -0.04]) == pytest.approx(0.9996930671755402, rel=RTOL)


def test_pack_controls():
    """Interleaving, column-major, and its inverse."""
    x = op.pack_controls([1, 2, 3], [4, 5, 6])
    assert list(x) == [1, 4, 2, 5, 3, 6]
    u1, u2 = op.unpack_controls(np.arange(6.0), 3)
    assert list(u1) == [0, 2, 4] and list(u2) == [1, 3, 5]
    with pytest.raises(ValueError):
        op.pack_controls([1, 2], [1])


def test_tv_bracket_is_the_adversarial_upper_bound():
    """The alias returns what adversarial_upper_bound returns."""
    H = [1.1 * X + u * Z for u in U[:3]]
    dH = [Z] * 3
    Uf = propagator(H, DT)
    kw = {"seed": 3, "n_starts": 2, "maxiter": 30}
    a = tv.tv_bracket(H, dH, DT, Uf, 0.999, 0.01, 0.5, **kw)
    b = tv.adversarial_upper_bound(H, dH, DT, Uf, 0.999, 0.01, 0.5, **kw)
    assert (a.m_adv, a.F_at_adv, a.n_evals) == (b.m_adv, b.F_at_adv, b.n_evals)


def test_gauge_and_union_membership():
    """Membership just inside and outside the certified boundaries."""
    H = [1.1 * X + u * Z for u in U]
    lists = [[Z] * 4, [u * X for u in U]]
    d = np.array([0.6, 0.8])
    g = mp.joint_gauge(lists, DT)
    r = g.boundary_radius(d, 5e-4, 0.999, 2)
    assert r == pytest.approx(0.011227577639955997, rel=RTOL)
    assert g.contains(0.99 * r * d, 5e-4, 0.999, 2)
    assert not g.contains(1.01 * r * d, 5e-4, 0.999, 2)
    a = mp.angular_gauge(lists, DT)
    r = a.boundary_radius(d, 0.9999, 0.999)
    assert r == pytest.approx(0.030704369424754557, rel=RTOL)
    assert a.contains(0.99 * r * d, 0.9999, 0.999)
    assert not a.contains(1.01 * r * d, 0.9999, 0.999)
    tr = bb.circuit_trajectory_coefficients(H, lists[1], DT)
    m = tr.margin(0.04, "spectral")
    assert m == pytest.approx(0.04977396577447493, rel=RTOL)
    assert tr.certifies(0.99 * m, 0.04, "spectral")
    assert not tr.certifies(1.01 * m, 0.04, "spectral")
    S = mp.SafeUnion(L=np.array([0.5, 0.2]))
    S.add(np.zeros(2), 0.9995, 0.999, "a")
    S.add(np.array([0.01, 0.0]), 0.9999, 0.999, "b")
    assert S.contains([0.0005, 0]) and S.contains([0.011, 0])
    assert not S.contains([0.002, 0])
    assert S.provenance == ["a", "b"]

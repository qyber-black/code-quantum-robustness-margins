# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""GRAPE synthesis and seeded sphere directions against shared references.

``matlab/tests/test_synthesis.m`` asserts the same numbers for the
MATLAB/Octave peers (``qrobustness.synthesis``, ``qrobustness.lbfgsb``,
``qrobustness.multiparam.sphere_directions``). Seeded starts agree bit for
bit; L-BFGS-B iterates agree to rounding, so the controls are compared to
1e-8 and iteration counts exactly. A long robust run is not used: rounding
steers its path. In Python alone a 1e-15 start change moves the result, so
only a short run is a reference."""

from __future__ import annotations

import struct

import numpy as np

from qrobustness import multiparam as mp
from qrobustness.synthesis import (
    fidelity_and_control_gradient,
    grape,
    grape_robust,
)

Z = np.diag([1.0, -1.0]).astype(complex)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Y = np.array([[0.0, -1j], [1j, 0.0]])
H0 = 0.3 * Z
U_TEST = np.array([[0.4, -0.2, 0.7, 0.1], [0.3, 0.5, -0.6, 0.2]])
SAMPLES = [[0.0, 0.0, 0.0], [0.05, 0.05, -0.05], [-0.05, -0.05, 0.05]]

F_TEST = 0.21620458045344124
G_TEST = [
    0.23608024754501034,
    0.23642648719247877,
    0.2380734424585531,
    0.2362944092584069,
    -0.05953841137908757,
    -0.025157250862976446,
    0.016967063879161443,
    0.05837519434933963,
]
#: grape(H0, [X, Y], X, tf=1, tau=4, seed=3): 9 iterations.
GRAPE_U = [
    0.8217014999133048,
    -4.168121317289125,
    -1.312527373986248,
    -1.6384612073002145,
    -0.4043512071046509,
    0.7244769373412424,
    -0.5228607645690058,
    -0.17927956508880813,
]
#: grape_robust(..., seed=3, SAMPLES, maxiter=8).
ROBUST_U = [
    0.8246111305136536,
    -4.165145747219372,
    -1.3096208535129186,
    -1.6352902800986537,
    -0.39973291337874617,
    0.720557439929015,
    -0.516977797736754,
    -0.18174573122147827,
]
#: sphere_directions(3, 4, seed=0), row after row, as IEEE 754 bits.
SPHERE_HEX = [
    "3fc82b28cc0614fb",
    "bfc964daaff66e89",
    "3feec6c49f430aa8",
    "3fc481e5cf2be54f",
    "bfea2e1cb6fe1672",
    "3fe1ac275dd8773b",
    "3fe7ba691f3ba2d2",
    "3fe13bc7291266f8",
    "bfd99c67e97f87a5",
    "bfecb1c8f8c69ab1",
    "bfdc443aceb6d104",
    "3f9dfcba59e4335a",
]


def test_fidelity_and_control_gradient_reference():
    """Fidelity and gradient at fixed controls (no optimiser involved)."""
    F, g = fidelity_and_control_gradient(H0, [X, Y], U_TEST, 0.25, X)
    assert abs(F - F_TEST) <= 1e-14
    np.testing.assert_allclose(g.ravel(), G_TEST, rtol=0, atol=1e-14)


def test_grape_reference():
    """Seeded start and L-BFGS-B path give the recorded controller."""
    r = grape(H0, [X, Y], X, 1.0, 4, seed=3)
    assert r.n_iter == 9 and r.converged
    assert abs(r.error) <= 1e-14
    np.testing.assert_allclose(r.u.ravel(), GRAPE_U, rtol=0, atol=1e-8)


def test_grape_robust_reference():
    """A short robust run, before rounding can steer the path."""
    r = grape_robust(H0, [X, Y], X, 1.0, 4, seed=3, sample_deltas=SAMPLES, maxiter=8)
    assert r.n_iter == 8
    np.testing.assert_allclose(r.u.ravel(), ROBUST_U, rtol=0, atol=1e-8)


def test_sphere_directions_reference():
    """The seeded directions, bit for bit."""
    d = mp.sphere_directions(3, 4, seed=0)
    assert [struct.pack(">d", float(v)).hex() for v in d.ravel()] == SPHERE_HEX

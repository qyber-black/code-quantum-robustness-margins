# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""qrobustness.verify certificate checks against the MATLAB/Octave peer.

``matlab/tests/test_verify.m`` asserts the same values. Probes are seeded,
and the peer draws them from NumPy's stream (``qrobustness.nprandom``), so
probe counts, arg-min indices and random trajectories agree exactly.
Slacks combine LAPACK results (expm, eigh, QR), which differ in the last
bits, and are held to 1e-12. The slope check uses a central difference
with step h = 5e-6, dividing that rounding by h (1e-9). The trajectory
certificate is held to 1e-10: its adversarial minimum is an L-BFGS-B
stopping point."""

from __future__ import annotations

import numpy as np
import pytest

from qrobustness import verify as v
from qrobustness.core import gate_fidelity, propagator

#: Rounding of slacks built from LAPACK results.
TOL = 1e-12


def _tiny():
    """A one-qubit, six-interval problem with two structures."""
    X = np.array([[0, 1], [1, 0]], complex)
    Z = np.diag([1.0, -1.0]).astype(complex)
    tau, dt = 6, 0.25
    u = np.linspace(-1.0, 1.3, tau)
    H = [np.pi / 2 * X + u[k] * Z for k in range(tau)]
    Uf = propagator(H, dt)
    dH1 = [Z] * tau
    dH2 = [u[k] * X for k in range(tau)]
    L = np.array([0.3, 0.5])

    def fn(mu):
        return gate_fidelity(
            propagator(
                [H[k] + mu[0] * dH1[k] + mu[1] * dH2[k] for k in range(tau)], dt
            ),
            Uf,
        )

    return H, dH1, dH2, dt, Uf, L, fn


def test_metric_triangle_and_absorption():
    """Haar triples and absorption probes from the shared seeds."""
    r = v.check_metric_triangle(2, 20, seed=3)
    assert (r.n_checks, r.argmin) == (20, 12)
    assert r.min_slack == pytest.approx(0.17471723656291194, abs=TOL)
    r = v.check_metric_triangle(4, 10, seed=5)
    assert (r.n_checks, r.argmin) == (10, 5)
    assert r.min_slack == pytest.approx(1.0476278677160709, abs=TOL)
    r = v.check_absorption(0.999, 2, 20, seed=2)
    assert (r.n_checks, r.argmin) == (20, 11)
    assert r.min_slack == pytest.approx(1.694168751489311e-4, abs=TOL)
    r = v.check_absorption(0.99, 4, 10, seed=7)
    assert (r.n_checks, r.argmin) == (10, 1)
    assert r.min_slack == pytest.approx(0.005845884972911275, abs=TOL)


def test_rand_traj_stream():
    """Uniform, sign and sparse trajectories, bit for bit."""
    rng = np.random.default_rng(11)
    got = [v._rand_traj(rng, 8, 0.5) for _ in range(6)]
    assert got[0][1] == 0.10149835762335746
    assert got[1][7] == 0.17036058410248378
    assert list(got[2]) == [0.5] * 7 + [-0.5]
    assert got[3][2] == -0.1467251449395519
    assert list(got[4]) == [0, 0, 0, -0.5, 0, -0.5, 0, 0]
    assert list(got[5]) == [0, 0, -0.5, 0, 0, 0, -0.5, 0]


def test_checks_on_a_tiny_problem():
    """Polytope, pairs, slope, angle, grid and trajectory checks."""
    H, dH1, dH2, dt, Uf, L, fn = _tiny()
    r = v.check_polytope(fn, L, 1.0, 0.99, n=12, seed=4)
    assert r.n_checks == 12
    assert r.min_slack == pytest.approx(0.009861752512923538, abs=TOL)
    r = v.check_lipschitz_pairs(H, [dH1, dH2], dt, Uf, L, 0.9, 0.05, n=10, seed=6)
    assert (r.n_checks, r.argmin) == (10, 1)
    assert r.min_slack == pytest.approx(0.0337948617813818, abs=TOL)
    r = v.check_tv_slope(H, [dH1, dH2], dt, Uf, L, 0.9, 0.05, n=5, n_homotopy=3, seed=8)
    assert (r.n_checks, r.argmin) == (15, (2, 2))
    assert r.min_slack == pytest.approx(0.6119918051602178, abs=1e-9)
    assert r.details["max_fraction_of_bound"] == pytest.approx(
        0.04396037416032339, abs=1e-9
    )
    r = v.check_fs_angle(H, dH1, dt, 0.05, 0.7, n=10, refine=3, seed=9)
    assert (r.n_checks, r.argmin) == (10, 0)
    assert r.min_slack == pytest.approx(0.007545480468928108, abs=TOL)
    r = v.check_constant_margin(lambda m: fn(np.array([m, 0.0])), 0.1, 0.99, n=11)
    assert (r.n_checks, r.argmin) == (11, 0.1)
    assert r.min_slack == pytest.approx(0.008699654330346251, abs=TOL)
    r = v.check_trajectory_certificate(
        H,
        dH1,
        dt,
        Uf,
        0.99,
        0.05,
        refinements=(1, 2),
        n_starts=3,
        maxiter=50,
        n_random=5,
        seed=12,
    )
    assert (r.n_checks, r.argmin) == (12, "adversary_x2")
    assert r.min_slack == pytest.approx(0.008581136384649746, abs=1e-10)
    assert 0 < r.tol < 1e-12

# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reference cases and negative controls of certify_circuit_bound.py."""

import sys
import unittest
from fractions import Fraction as Q
from math import acos, asin, sin, sqrt
from pathlib import Path

import numpy as np
from flint import acb_mat, arb, ctx
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import certify_circuit_bound as ccb  # noqa: E402
import certify_new_methods as cnm  # noqa: E402
import xqrm_certify as xc  # noqa: E402
from qrobustness import berberich  # noqa: E402
from xqrm_enclosures import angular_budget, ball  # noqa: E402

THRESHOLD = Q(999, 1000)
BETA = acos(0.999)


def _np_idle():
    p1 = np.diag([0.0, 1.0])
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    sz = np.diag([1.0, -1.0])
    return np.kron(p1, sx).astype(complex), np.kron(p1, sz).astype(complex)


def _shared_model():
    sz = np.diag([1.0, -1.0]).astype(complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    eye = np.eye(2)
    z1, z2 = np.kron(sz, eye), np.kron(eye, sz)
    x1, x2 = np.kron(sx, eye), np.kron(eye, sx)
    drift = np.pi * z1 @ z2 + np.pi * (z1 - z2) / 10
    hams = [
        drift + np.sin(1.7 * k) * x1 + np.cos(2.3 * k + 0.5) * x2 for k in range(1, 6)
    ]
    return hams, [np.cos(2.3 * k + 0.5) * x2 for k in range(1, 6)]


def _exact(m):
    return xc.exact_matrix(np.asarray(m))


def _prefix(hams, dt):
    n = hams[0].nrows()
    u = xc.identity(n)
    out = []
    for h in hams:
        out.append(u)
        u = xc.unitary([h], [dt]) * u
    return out


class CircuitBoundTests(unittest.TestCase):
    def setUp(self):
        self._prec = ctx.prec
        ctx.prec = 192
        a, b = _np_idle()
        self.idle_hams = [acb_mat(4, 4), acb_mat(4, 4)]
        self.idle_structs = [_exact(a), _exact(b)]
        beta_lo = xc.lower(angular_budget(Q(1), THRESHOLD))
        beta_hi = xc.upper(angular_budget(Q(1), THRESHOLD))
        self.trace = ccb.Criterion("trace", beta_lo, beta_hi)
        self.spectral = ccb.Criterion("spectral", beta_lo, beta_hi)
        self.a_tr = brentq(lambda x: sqrt(2) * x + x * x - sin(BETA), 0, 1, xtol=1e-17)
        self.a_sp = brentq(
            lambda x: sqrt(2) * x + 2 * asin(x * x / 2) - BETA, 0, 1, xtol=1e-17
        )

    def tearDown(self):
        ctx.prec = self._prec

    def idle(self):
        prefix = [xc.identity(4), xc.identity(4)]
        return ccb.StaticCircuit(self.idle_hams, self.idle_structs, 1, prefix)

    def test_conditional_idle_terms(self):
        # G_1 = x A, G_2 = x B: C = x^2, s = sqrt(2) x.
        x = Q(3, 100)
        c_lo, c_hi, s_lo, s_hi = self.idle().terms(x)
        self.assertTrue(c_lo <= x * x <= c_hi)
        self.assertTrue(xc.lower(ball(2).sqrt() * ball(x)) <= s_hi)
        self.assertTrue(s_lo <= xc.upper(ball(2).sqrt() * ball(x)))
        # Ostrowski's scaling in a floating eigenbasis: about 1e-15 relative.
        self.assertLess(c_hi - c_lo, x * x * Q(1, 10**13))
        self.assertLess(s_hi - s_lo, x * Q(1, 10**13))

    def test_conditional_idle_cover(self):
        # Certified prefix lies below the analytic radius and within cover
        # resolution of it; the enclosed failure lies above it.
        for crit, exact in ((self.trace, self.a_tr), (self.spectral, self.a_sp)):
            circ = self.idle()
            ref = Q(exact) * (1 + Q(1, 1 << 16))
            out = ccb.cover_ray(circ, 1, ref, {"f": crit}, {"f": exact})
            end, upper, status = out["f"]
            self.assertEqual(status, "stopped")
            self.assertLessEqual(float(end), exact * (1 + 1e-15))
            self.assertGreater(float(end), exact * (1 - 1e-7))
            self.assertIsNotNone(upper)
            self.assertGreaterEqual(float(upper), exact * (1 - 1e-15))

    def test_criterion_negative_controls(self):
        target = sin(BETA)
        self.assertTrue(self.trace.safe(Q(0), Q(target) * (1 - Q(1, 10**9))))
        self.assertFalse(self.trace.safe(Q(0), Q(target) * (1 + Q(1, 10**9))))
        self.assertTrue(self.trace.unsafe(Q(0), Q(target) * (1 + Q(1, 10**9))))
        self.assertFalse(self.spectral.safe(Q(0), Q(BETA) * (1 + Q(1, 10**9))))
        self.assertFalse(self.spectral.safe(Q(3), Q(0)))

    def test_shared_model_encloses_floating_terms(self):
        hams_f, structs_f = _shared_model()
        hams = [_exact(h) for h in hams_f]
        structs = [_exact(s) for s in structs_f]
        dt = Q(3, 10)
        circ = ccb.StaticCircuit(hams, structs, dt, _prefix(hams, dt))
        for x in (Q(1, 100), Q(-7, 100)):
            c_lo, c_hi, s_lo, s_hi = circ.terms(x)
            G, _ = berberich.interval_error_generators(hams_f, structs_f, 0.3, float(x))
            c, s = berberich.circuit_terms(G)
            self.assertTrue(
                float(c_lo) <= c * (1 + 1e-9) and c <= float(c_hi) * (1 + 1e-9)
            )
            self.assertTrue(
                float(s_lo) <= s * (1 + 1e-12) and s <= float(s_hi) * (1 + 1e-12)
            )
        # Lipschitz bounds hold between two offsets of the same ray.
        a, b = Q(1, 100), Q(2, 100)
        l_c, l_s = circ.lipschitz(b)
        ta, tb = circ.terms(a), circ.terms(b)
        self.assertLessEqual(
            abs(tb[3] - ta[3]), l_s * (b - a) + (ta[3] - ta[2]) + (tb[3] - tb[2])
        )
        self.assertLessEqual(
            abs(tb[1] - ta[1]), l_c * (b - a) + (ta[1] - ta[0]) + (tb[1] - tb[0])
        )

    def test_trajectory_matches_floating(self):
        # The enclosed relaxation certifies no more than the floating one
        # and agrees with it to the bisection resolution.
        hams_f, structs_f = _shared_model()
        hams = [_exact(h) for h in hams_f]
        structs = [_exact(s) for s in structs_f]
        dt = Q(3, 10)
        ps = cnm.pieces(hams, structs, dt, 8)
        data = ccb.trajectory_data(hams, structs, dt, ps)
        tv = berberich.circuit_trajectory_coefficients(hams_f, structs_f, 0.3)
        self.assertAlmostEqual(float(data["a_gram"]) / tv.a_gram, 1.0, places=12)
        m_f = tv.margin(BETA, "trace")
        m_e = ccb.trajectory_margin(data, self.trace, m_f)
        self.assertLessEqual(float(m_e), m_f * (1 + 1e-12))
        self.assertGreater(float(m_e), m_f * (1 - 1e-9))
        # Past the floating margin the relaxation does not certify.
        t = ccb.trajectory_terms(data, Q(m_f) * (1 + Q(1, 10**6)))
        self.assertFalse(self.trace.safe(*t))

    def test_eig_bounds_enclose(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
        a = a + a.conj().T
        k = _exact(a)
        w = np.linalg.eigvalsh(a)
        lo, hi = ccb.eig_bounds(k)
        self.assertTrue(float(lo) <= w[0] + 1e-13 and w[-1] <= float(hi) + 1e-13)
        self.assertLess(float(hi) - w[-1], 1e-12)
        h_lo, h_hi = ccb.half_spread_interval(k)
        hs = (w[-1] - w[0]) / 2
        self.assertTrue(float(h_lo) <= hs * (1 + 1e-13))
        self.assertTrue(hs <= float(h_hi) * (1 + 1e-13))
        self.assertLess(float(h_hi - h_lo), hs * 1e-12)

    def test_dyadic_rounds_outward(self):
        def dyadic(x):
            return x.denominator & (x.denominator - 1) == 0

        for x in (Q(1, 3), Q(-1, 3), Q(10**90, 7), Q(-(10**90), 7), Q(1, 3 * 2**400)):
            up, down = ccb._dyadic(x, up=True), ccb._dyadic(x, up=False)
            self.assertTrue(dyadic(up) and dyadic(down))
            self.assertTrue(down < x < up)
            self.assertLessEqual(up - down, abs(x) / 2 ** (ccb.ROUND_BITS - 2))
        for x in (Q(0), Q(3, 8), Q(-5)):
            self.assertEqual(ccb._dyadic(x, up=True), x)

    def test_eig_bounds_are_dyadic(self):
        # Odd denominators made exact sums of pair bounds grow without bound.
        rng = np.random.default_rng(11)
        a = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
        lo, hi = ccb.eig_bounds(_exact(a + a.conj().T))
        for x in (lo, hi):
            self.assertEqual(x.denominator & (x.denominator - 1), 0)

    def test_sqrt_hi_raises_on_nan(self):
        with self.assertRaises(ArithmeticError):
            ccb._sqrt_hi(arb("nan"))


if __name__ == "__main__":
    unittest.main()

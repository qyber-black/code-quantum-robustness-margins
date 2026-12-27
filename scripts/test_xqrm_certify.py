# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reference cases and negative controls of the enclosed margins."""

from fractions import Fraction as Q
import sys
import unittest
from pathlib import Path

import numpy as np
from flint import acb, acb_mat, arb, ctx
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/src"))

import xqrm_certify as xc  # noqa: E402
from qrobustness.worstcase import worst_case_amplitude  # noqa: E402
from xqrm_enclosures import ball  # noqa: E402

X = acb_mat([[0, 1], [1, 0]])
Z = acb_mat([[1, 0], [0, -1]])
THRESHOLD = Q(999, 1000)


def block_diag(a, b):
    n, m = a.nrows(), b.nrows()
    out = acb_mat(n + m, n + m)
    for i in range(n):
        for j in range(n):
            out[i, j] = a[i, j]
    for i in range(m):
        for j in range(m):
            out[n + i, n + j] = b[i, j]
    return out


def rotation(generator, angle):
    return (acb(0, -1) * ball(angle) * generator).exp()


def contains(interval, value):
    """The rational interval meets the ball that encloses the exact value.

    Both enclose the same real, so they must intersect. Strict containment
    can fail by an ulp of outward rounding on either side.
    """
    lo, hi = interval
    return lo <= xc.upper(value) and xc.lower(value) <= hi


class WorstCaseTests(unittest.TestCase):
    def setUp(self):
        self._prec = ctx.prec
        ctx.prec = xc.PRECISION

    def tearDown(self):
        ctx.prec = self._prec

    def test_conditional_idle(self):
        # I (+) exp(-i z Z) exp(-i x X): eigenvalues 1, 1, exp(+-i phi) with
        # cos(phi) = cos(x) cos(z), so F_wc = cos(x) cos(z).
        x, z = Q(1, 10), Q(1, 5)
        block = rotation(Z, z) * rotation(X, x)
        w = block_diag(xc.identity(2), block)
        target = xc.Target(xc.identity(4))
        wc = xc.worst_case_interval(target, w)
        exact = ball(x).cos() * ball(z).cos()
        self.assertTrue(contains((wc.lower, wc.upper), exact))
        # Floating Schur vectors leave Gershgorin radii near 1e-16.
        self.assertLess(wc.upper - wc.lower, Q(1, 10**15))
        avg = xc.amplitude_interval(target, w)
        self.assertTrue(contains(avg, (2 + 2 * exact) / 4))
        self.assertGreater(avg[0], wc.upper)

    def test_known_eigenvalues_and_rotated_target(self):
        angles = [Q(-3, 10), Q(1, 7), Q(2, 5), Q(-1, 20)]
        d = acb_mat(4, 4)
        for i, a in enumerate(angles):
            d[i, i] = acb(0, ball(a)).exp()
        # A rational unitary-up-to-rounding basis change: a Householder
        # reflection with a rational vector is exactly unitary.
        v = xc.rational_matrix([[1], [2], [Q(1, 3)], [-1]])
        vv = (xc.adjoint(v) * v)[0, 0]
        house = xc.identity(4) - 2 * (v * xc.adjoint(v)) / vv
        w = house * d * house
        target = xc.Target(xc.identity(4))
        wc = xc.worst_case_interval(target, w)
        spread = max(angles) - min(angles)
        exact = (ball(spread) / 2).cos()
        self.assertTrue(contains((wc.lower, wc.upper), exact))
        # A target rotated by a global phase leaves F_wc unchanged.
        phase = acb(0, ball(Q(5, 2))).exp()
        rotated = xc.worst_case_interval(xc.Target(phase * xc.identity(4)), w)
        self.assertTrue(contains((rotated.lower, rotated.upper), exact))

    def test_spectrum_beyond_half_circle_gives_zero(self):
        d = acb_mat(3, 3)
        for i, a in enumerate((Q(0), Q(2)), start=0):
            d[i, i] = acb(0, ball(a)).exp()
        d[2, 2] = acb(0, ball(Q(-2))).exp()
        wc = xc.worst_case_interval(xc.Target(xc.identity(3)), d)
        self.assertEqual(wc.lower, 0)

    def test_against_brute_force_and_float(self):
        rng = np.random.default_rng(7)
        for n in (2, 3, 4):
            a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            h = xc.exact_matrix(0.15 * (a + a.conj().T))
            u = (acb(0, -1) * h).exp()
            target = xc.Target(xc.identity(n))
            wc = xc.worst_case_interval(target, u)
            uf = xc.midpoint(u)
            ref = worst_case_amplitude(uf, np.eye(n))
            self.assertLessEqual(float(wc.lower), ref + 1e-12)
            self.assertGreaterEqual(float(wc.upper), ref - 1e-12)
            psi = rng.normal(size=(20000, n)) + 1j * rng.normal(size=(20000, n))
            psi /= np.linalg.norm(psi, axis=1, keepdims=True)
            sampled = np.abs(np.einsum("ki,ij,kj->k", psi.conj(), uf, psi)).min()
            self.assertLessEqual(float(wc.lower), sampled + 1e-12)

    def test_nonunitary_stored_target_is_widened(self):
        exact = acb_mat([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
        stored = exact + ball(Q(1, 10**12)) * acb_mat(
            [[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        )
        target = xc.Target(stored)
        self.assertGreater(target.eps, 0)
        u = exact * (acb(0, -1) * ball(Q(1, 50)) * xc.kron(X, xc.identity(2))).exp()
        # Model target is polar factor Y of the stored matrix, within about
        # 1e-12 of CNOT, so both fidelities lie within that of cos(1/50).
        value = float(ball(Q(1, 50)).cos())
        for lo, hi in (
            (lambda w: (w.lower, w.upper))(xc.worst_case_interval(target, u)),
            xc.amplitude_interval(target, u),
        ):
            self.assertLess(float(lo), value + 1e-11)
            self.assertGreater(float(hi), value - 1e-11)
            self.assertGreater(hi - lo, Q(1, 10**13))


class SpeedAndRadiusTests(unittest.TestCase):
    def setUp(self):
        self._prec = ctx.prec
        ctx.prec = xc.PRECISION

    def tearDown(self):
        ctx.prec = self._prec

    def test_half_spread_and_frobenius(self):
        rng = np.random.default_rng(3)
        a = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
        hf = a + a.conj().T
        h = xc.exact_matrix(hf)
        w = np.linalg.eigvalsh(hf)
        lo, hi = xc.half_spread_interval(h)
        self.assertLessEqual(float(lo), 0.5 * (w[-1] - w[0]) + 1e-12)
        self.assertGreaterEqual(float(hi), 0.5 * (w[-1] - w[0]) - 1e-12)
        self.assertLess(hi - lo, Q(1, 10**10))
        lo, hi = xc.half_spread_interval(
            arb.pi() * xc.rational_matrix([[1, 0], [0, Q(-6, 5)]])
        )
        self.assertTrue(contains((lo, hi), arb.pi() * ball(Q(11, 10))))
        flo, fhi = xc.frobenius_interval(xc.kron(X, xc.identity(2)))
        self.assertTrue(flo <= 2 <= fhi)

    def test_frobenius_zero_matrix_lower_end_is_zero(self):
        zero = xc.rational_matrix([[0, 0], [0, 0]])
        flo, fhi = xc.frobenius_interval(zero)
        self.assertEqual(flo, 0)
        self.assertEqual(fhi, 0)

    def test_frobenius_ball_straddling_zero_lower_end_is_zero(self):
        # A computed zero, such as the traceless part of a multiple of the
        # identity, is a ball around 0. Its abs keeps a negative lower end.
        m = acb_mat([[acb(arb(0, "1e-30")), 0], [0, acb(arb(0, "1e-30"))]])
        flo, fhi = xc.frobenius_interval(m)
        self.assertEqual(flo, 0)
        self.assertGreater(fhi, 0)

    def test_one_step_radii_closed_form(self):
        # Commuting qubit pulse: r_FS is exact and equals (2/pi) arccos F_T.
        speed = xc.upper(arb.pi() / 2)
        speed_lo = xc.lower(arb.pi() / 2)
        (r0lo, r0hi), (rlo, rhi) = xc.one_step_radii(
            (Q(1), Q(1)), (speed_lo, speed), THRESHOLD
        )
        exact = 2 * ball(THRESHOLD).acos() / arb.pi()
        self.assertTrue(contains((rlo, rhi), exact))
        self.assertLess(r0hi, rlo)

    def test_one_step_radii_when_lower_fidelity_misses_threshold(self):
        speed = xc.upper(arb.pi() / 2)
        speed_lo = xc.lower(arb.pi() / 2)
        (r0lo, r0hi), (rlo, rhi) = xc.one_step_radii(
            (THRESHOLD, Q(1)), (speed_lo, speed), THRESHOLD
        )
        self.assertEqual(r0lo, 0)
        self.assertEqual(rlo, 0)
        self.assertIsNotNone(r0hi)
        self.assertIsNotNone(rhi)
        self.assertGreater(r0hi, 0)
        self.assertGreater(rhi, 0)

    def test_precision_rule_keeps_long_products_narrow(self):
        # 160 products of 4 x 4 balls lose a 128-bit enclosure (wrapping).
        # The rule's precision keeps it narrow.
        self.assertEqual(xc.precision_for(4, 20), 128)
        h = xc.exact_matrix(np.diag([1.0, -0.8, -1.2, 1.0])) + xc.kron(
            X, xc.identity(2)
        )
        widths = {}
        for bits in (128, xc.precision_for(4, 160)):
            with ctx.workprec(bits):
                u = xc.unitary([h] * 160, [Q(1, 5)] * 160)
                lo, hi = xc.amplitude_interval(xc.Target(xc.identity(4)), u)
                widths[bits] = hi - lo
        self.assertLess(widths[xc.precision_for(4, 160)], Q(1, 10**20))

    def test_decimal_rounding_is_directed(self):
        for q in (Q(1, 3), Q(-2, 7), Q(10**20, 3), Q(1, 10**30 + 7)):
            self.assertLessEqual(Q(xc.decimal_down(q, 12)), q)
            self.assertGreaterEqual(Q(xc.decimal_up(q, 12)), q)
        self.assertEqual(xc.decimal_down(Q(1, 1000), 5), "1.0000e-03")


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self._prec = ctx.prec
        ctx.prec = xc.PRECISION
        pi = arb.pi()
        h = (pi / 2) * X
        target = xc.Target(acb_mat([[0, -1j], [-1j, 0]]))
        self.dts = [Q(1, 8)] * 8
        self.structs = [h] * 8
        self.ray = xc.StaticRay(target, [h] * 8, self.structs, self.dts)
        self.exact = 2 * ball(THRESHOLD).acos() / pi

    def tearDown(self):
        ctx.prec = self._prec

    def test_commuting_pulse_margin_both_kinds(self):
        speeds = xc.path_speeds(self.structs, self.dts)
        result = xc.ray_margins(self.ray, speeds, THRESHOLD, cap=Q(4))
        for kind in ("avg", "wc"):
            for sign in (1, -1):
                r = result[kind][sign]
                self.assertEqual(r.status, "bracketed")
                self.assertLessEqual(r.lower, xc.lower(self.exact))
                self.assertGreater(r.upper, xc.upper(self.exact))
                self.assertLess(r.upper - r.lower, Q(1, 10**8))
                # The reported witness is enclosed below the threshold.
                fn = self.ray.average if kind == "avg" else self.ray.worst
                self.assertLess(fn(sign * r.upper)[1], THRESHOLD)

    def test_witness_not_below_threshold_is_rejected(self):
        # Just inside the analytic crossing F > F_T: no enclosure can certify
        # it unsafe. Just outside it is unsafe and must be accepted.
        inside = xc.floor_grid(xc.lower(self.exact)) - Q(1, 2**40)
        outside = xc.ceil_grid(xc.upper(self.exact)) + Q(1, 2**40)
        for fn in (self.ray.average, self.ray.worst):
            self.assertGreaterEqual(fn(inside)[1], THRESHOLD)
            self.assertLess(fn(outside)[1], THRESHOLD)

    def test_lying_enclosure_cannot_shrink_the_bracket_below_truth(self):
        # Negative control: evaluator whose upper ends never drop below F_T
        # yields no witness; the prefix still stops below the truth.
        speed = xc.path_speeds(self.structs, self.dts)["avg"]

        def optimistic(s):
            lo, hi = self.ray.average(s)
            return lo, max(hi, THRESHOLD)  # never certifies an unsafe point

        r = xc.continue_ray(
            optimistic,
            lambda lo: xc.angular_radius(lo, THRESHOLD, speed),
            THRESHOLD,
            cap=Q(1, 10),
        )
        self.assertIsNone(r.upper)
        self.assertLessEqual(r.lower, xc.lower(self.exact))

    def test_unsafe_origin(self):
        r = xc.continue_ray(
            lambda s: (Q(1, 2), Q(1, 2)),
            lambda lo: xc.angular_radius(lo, THRESHOLD, Q(1)),
            THRESHOLD,
            cap=Q(1),
        )
        self.assertEqual((r.lower, r.status), (0, "unsafe_origin"))


class LiouvilleTests(unittest.TestCase):
    def test_dephasing_process_fidelity(self):
        with ctx.workprec(xc.PRECISION):
            gamma = Q(1, 1000)
            zero = xc.hamiltonian_superop(acb_mat(2, 2))
            gen = zero + ball(gamma) * xc.dissipator(Z)
            s = xc.liouville([gen, gen], [Q(1, 2), Q(1, 2)])
            value = xc.process_interval(xc.Target(xc.identity(2)), s)
            exact = (1 + (-2 * ball(gamma)).exp()) / 2
            self.assertTrue(contains(value, exact))

    def test_hamiltonian_superop_matches_unitary(self):
        with ctx.workprec(xc.PRECISION):
            h = xc.exact_matrix(np.array([[0.3, 0.1 - 0.2j], [0.1 + 0.2j, -0.4]]))
            s = xc.liouville([xc.hamiltonian_superop(h)], [Q(1)])
            u = xc.unitary([h], [Q(1)])
            ref = expm(-1j * xc.midpoint(h))
            self.assertLess(np.max(np.abs(xc.midpoint(u) - ref)), 1e-14)
            sf = xc.kron(u.conjugate(), u)
            self.assertLess(np.max(np.abs(xc.midpoint(s) - xc.midpoint(sf))), 1e-14)
            value = xc.process_interval(xc.Target(u), s)
            self.assertGreater(value[0], 1 - Q(1, 10**30))


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reference cases and negative controls of xqrm_certify_tables."""

import sys
import unittest
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from flint import acb_mat, arb
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/src"))

import xqrm_certify as xc  # noqa: E402
import xqrm_certify_tables as xt  # noqa: E402
from qrobustness import berberich, kosut  # noqa: E402
from qrobustness import lindblad as lb  # noqa: E402
from qrobustness import worstcase as wcl  # noqa: E402
from qrobustness.lengthspace import PathGauge, interval_grams  # noqa: E402

RNG = np.random.default_rng(20261218)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)


def hermitian(n, rng=RNG):
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return a + a.conj().T


def inside(value, pair, rel=0):
    """value in [lo, hi], widened by ``rel`` for floating references."""
    lo, hi = pair
    q = Q(float(value))
    slack = Q(rel) * abs(q)
    return lo - slack <= q and (hi is None or q <= hi + slack)


class HermitianNorm(unittest.TestCase):
    def test_random(self):
        for n in (2, 4, 8):
            a = hermitian(n)
            lo, hi = xt.hermitian_norm_interval(xc.exact_matrix(a))
            ref = np.linalg.norm(a, 2)
            self.assertLessEqual(float(lo), ref * (1 + 1e-12))
            self.assertGreaterEqual(float(hi), ref * (1 - 1e-12))
            self.assertLess(float(hi - lo), 1e-10 * ref)

    def test_diagonal_exact(self):
        lo, hi = xt.hermitian_norm_interval(xc.rational_matrix([[3, 0], [0, -5]]))
        self.assertEqual((lo, hi), (5, 5))

    def test_min_eigenvalue_lower(self):
        a = hermitian(6)
        lam = np.linalg.eigvalsh(a)[0]
        low = xt.min_eigenvalue_lower(xc.exact_matrix(a))
        self.assertLessEqual(float(low), min(lam, 0.0) + 1e-12)
        # A PSD matrix gives 0 up to the eigenbasis error.
        p = a @ a + np.eye(6)
        self.assertGreaterEqual(float(xt.min_eigenvalue_lower(xc.exact_matrix(p))), 0)


class KosutMeasures(unittest.TestCase):
    def test_time_average(self):
        h, a = hermitian(4), hermitian(4)
        g = xt.time_average(xc.exact_matrix(h), xc.exact_matrix(a), Q(1, 5))
        lam, v = np.linalg.eigh(h)
        ref = kosut._time_average_htil(lam, v, a, 0.2)
        self.assertLess(np.abs(xc.midpoint(g) - ref).max(), 1e-13)

    def _problem(self):
        tau, dt = 6, Q(1, 4)
        hs = [np.pi / 2 * X + 0.3 * k * Z for k in range(tau)]
        ds = [(0.5 + 0.1 * k) * Z for k in range(tau)]
        return hs, ds, tau, dt

    def test_rates_and_margins_contain_float(self):
        hs, ds, tau, dt = self._problem()
        hm = [xc.exact_matrix(h) for h in hs]
        dm = [xc.exact_matrix(d) for d in ds]
        rates = xt.kosut_rates(hm, dm, dt, rel_tol=Q(1, 10**6), centred=True)
        fr = kosut.uncertainty_rates(hs, ds, float(dt), n_dev_max=1 << 15, centred=True)
        self.assertTrue(inside(fr.w_unc, rates["w_unc"]))
        self.assertTrue(inside(fr.w_avg, rates["w_avg"]))
        self.assertTrue(inside(fr.w_avg_traj, rates["w_avg_traj"], rel=1e-12))
        self.assertTrue(inside(fr.w_avg_traj_tri, rates["w_mean"]))
        self.assertTrue(inside(fr.w_avg_traj_gram, rates["w_avg_traj_gram"], 1e-12))
        self.assertTrue(inside(fr.w_avg_traj_dual, rates["w_avg_traj_dual"], 1e-12))
        # The sampled float supremum cannot exceed the certified upper end.
        self.assertLessEqual(Q(fr.w_dev), rates["w_dev"][1])
        self.assertGreaterEqual(Q(fr.w_dev) * (1 + Q(1, 10**9)), rates["w_dev"][0])
        # Exact nominal fidelity 1: no absorption, as kosut.margin(eps0 = 0).
        for cls in ("constant", "trajectory"):
            pair = xt.kosut_margin_interval(rates, (Q(1), Q(1)), xt.THRESHOLD, cls)
            ref = kosut.margin(fr, 0.999, uncertainty=cls)
            self.assertLess(abs(float(pair[0]) / ref - 1), 1e-5)
            self.assertLessEqual(pair[0], pair[1])
        # Berberich, both classes.
        for cls in ("independent", "systematic"):
            m_lo, m_hi, ok = xt.berberich_margin_interval(
                rates, (Q(1), Q(1)), xt.THRESHOLD, tau, dt, cls
            )
            ref = berberich.margin(
                hs, ds, float(dt), 0.999, uncertainty=cls, rates=fr, centred=True
            )
            self.assertTrue(ok)
            self.assertLess(abs(float(m_lo) / ref.m - 1), 1e-5)

    def test_centred_structure_and_trajectory_bounds(self):
        # A shifted structure: the enclosed w_unc is the half-spread. The
        # Gram and dual bounds contain their floating values.
        hs, ds, tau, dt = self._problem()
        ds = [d + 0.7 * np.eye(2) for d in ds]
        rates = xt.kosut_rates(
            [xc.exact_matrix(h) for h in hs],
            [xc.exact_matrix(d) for d in ds],
            dt,
            rel_tol=Q(1, 10),
            centred=True,
        )
        fr = kosut.uncertainty_rates(hs, ds, float(dt), centred=True)
        self.assertTrue(inside(0.5 + 0.1 * (tau - 1), rates["w_unc"], 1e-14))
        self.assertTrue(inside(fr.w_avg_traj_gram, rates["w_avg_traj_gram"], 1e-12))
        self.assertTrue(inside(fr.w_avg_traj_dual, rates["w_avg_traj_dual"], 1e-12))
        # Negative control: sign trajectories stay below every upper bound.
        n_sub = 32
        best = 0.0
        prefix = [np.eye(2, dtype=complex)]
        for h in hs:
            prefix.append(expm(-1j * float(dt) * h) @ prefix[-1])
        samples = []
        for k in range(tau):
            for i in range(n_sub):
                s = (i + 0.5) * float(dt) / n_sub
                u = expm(-1j * s * hs[k]) @ prefix[k]
                samples.append(u.conj().T @ (ds[k] - 0.7 * np.eye(2)) @ u)
        for _ in range(200):
            signs = RNG.choice([-1.0, 1.0], len(samples))
            x = sum(c * m for c, m in zip(signs, samples, strict=True))
            best = max(best, np.linalg.norm(x / len(samples), 2))
        for key in ("w_mean", "w_avg_traj_gram", "w_avg_traj_dual"):
            self.assertLessEqual(best, float(rates[key][1]))
        self.assertLessEqual(float(rates["w_avg_traj_dual_grid"]), fr.w_avg_traj_dual)

    def test_constant_shift_enclosures(self):
        # The measures at a constant shift contain the floating ones. The
        # one w_dev sweep holds for every shift.
        hs, ds, tau, dt = self._problem()
        ds = [d + 0.7 * np.eye(2) for d in ds]
        hm = [xc.exact_matrix(h) for h in hs]
        fam = xt.kosut_family(
            hm, [xc.exact_matrix(d) for d in ds], dt, rel_tol=Q(1, 10)
        )
        for d in (0.0, -0.375, 1.125):
            rates = xt.rates_at(fam, Q(d))
            fr = kosut.uncertainty_rates(hs, ds, float(dt), shift=d)
            self.assertTrue(inside(fr.w_unc, rates["w_unc"], 1e-14))
            self.assertTrue(inside(fr.w_avg, rates["w_avg"], 1e-12))
            self.assertTrue(inside(fr.w_avg_traj, rates["w_avg_traj"], 1e-12))
            self.assertLessEqual(Q(fr.w_dev), rates["w_dev"][1])

    def test_row_uses_the_best_shift(self):
        # kosut_row encloses the margins at the shift of kosut.shifted_rates.
        hs, ds, tau, dt = self._problem()
        ds = [d + 0.7 * np.eye(2) for d in ds]
        u0 = np.eye(2, dtype=complex)
        for h in hs:
            u0 = expm(-1j * float(dt) * h) @ u0
        target = xc.Target(xc.exact_matrix(u0))
        row, _, _ = xt.kosut_row(
            target,
            [xc.exact_matrix(h) for h in hs],
            [xc.exact_matrix(d) for d in ds],
            dt,
            rel_tol=Q(1, 10**6),
        )
        out = kosut.shifted_rates(hs, ds, float(dt), 0.999, n_dev_max=1 << 15)
        for cls, col, key in (
            ("constant", "KM", "klr_shift"),
            ("trajectory", "KMtv", "klr_shift_tv"),
        ):
            ref = kosut.margin(out[cls], 0.999, uncertainty=cls)
            pair = (Q(row[f"{col}_lo"]), Q(row[f"{col}_hi"]))
            self.assertTrue(inside(ref, pair, 1e-6), (cls, ref, pair))
            self.assertLess(abs(float(row[key]) - out[cls].shift), 1e-6)

    def test_abs_integral_against_quadrature(self):
        # Reference: Gauss-Legendre quadrature (mpmath) on pieces between
        # zeros, located by sign scan and bisection; no closed form.
        import mpmath as mp

        for a, b, g, w, dt in (
            (0.1, 0.3, 0.2, np.pi, Q(1, 8)),
            (0.0, -0.5, 0.0, np.pi, Q(1, 8)),
            (0.2, 0.1, -0.4, 3.0, Q(1)),
            (-0.05, -0.3, 1e-30, 7.0, Q(2)),
        ):
            enc = xt._abs_integral_arb(
                xt.ball(Q(a)), xt.ball(Q(b)), xt.ball(Q(g)), xt.ball(Q(w)), dt
            )
            with mp.workdps(30):

                def f(s, a=a, b=b, g=g, w=w):
                    return (
                        mp.mpf(a)
                        + mp.mpf(b) * mp.cos(w * s)
                        + mp.mpf(g) * mp.sin(w * s)
                    )

                grid = [mp.mpf(float(dt)) * i / 4000 for i in range(4001)]
                pts = [grid[0]]
                for s0, s1 in zip(grid[:-1], grid[1:], strict=True):
                    if f(s0) * f(s1) < 0:
                        pts.append(mp.findroot(f, (s0, s1), solver="bisect"))
                pts.append(grid[-1])
                ref = float(
                    sum(
                        abs(mp.quad(f, [p, r]))
                        for p, r in zip(pts[:-1], pts[1:], strict=True)
                    )
                )
            lo, hi = xc.lower(enc), xc.upper(enc)
            self.assertLessEqual(float(lo), ref * (1 + 1e-9))
            self.assertGreaterEqual(float(hi), ref * (1 - 1e-9))
            self.assertLess(float(hi - lo), 1e-20)

    def test_wdev_upper_bounds_a_dense_sample(self):
        # Negative control of the interpolation correction: dense floating
        # sample of sup ||Htil(t) - <Htil>|| must not exceed the upper end.
        hs, ds, tau, dt = self._problem()
        rates = xt.kosut_rates(
            [xc.exact_matrix(h) for h in hs],
            [xc.exact_matrix(d) for d in ds],
            dt,
            rel_tol=Q(1, 10),
        )
        havg = np.zeros((2, 2), dtype=complex)
        prefix = [np.eye(2, dtype=complex)]
        for h in hs:
            prefix.append(expm(-1j * float(dt) * h) @ prefix[-1])
        for k in range(tau):
            lam, v = np.linalg.eigh(hs[k])
            m = kosut._time_average_htil(lam, v, ds[k], float(dt))
            havg += prefix[k].conj().T @ m @ prefix[k]
        havg /= tau * float(dt)
        best = 0.0
        for k in range(tau):
            for s in np.linspace(0, float(dt), 2001):
                e = expm(1j * s * hs[k])
                g = prefix[k].conj().T @ e @ ds[k] @ e.conj().T @ prefix[k] - havg
                best = max(best, np.linalg.norm(g, 2))
        self.assertLessEqual(best, float(rates["w_dev"][1]) * (1 + 1e-12))

    def test_margin_monotone(self):
        rates = {
            "w_unc": (Q(1), Q(1)),
            "w_avg": (Q(1, 2), Q(1, 2)),
            "w_dev": (Q(3, 2), Q(3, 2)),
            "T": Q(2),
        }
        a = xt.kosut_margin_interval(rates, (Q(1), Q(1)), xt.THRESHOLD)
        b = xt.kosut_margin_interval(rates, (Q(9999, 10000),) * 2, xt.THRESHOLD)
        self.assertGreater(a[0], b[1])
        # Nominal angle beyond the budget: nothing certified.
        c = xt.kosut_margin_interval(rates, (Q(99, 100),) * 2, xt.THRESHOLD)
        self.assertEqual(c, (0, 0))


class GroundState(unittest.TestCase):
    def test_tfim_two_sites(self):
        h0, dh = xt.tfim_model(2, Q(1))
        g = xt.ground_enclosure(h0)
        gap = np.sqrt(5) - 1  # H0 = -ZZ - X1 - X2: -sqrt5, -1, 1, sqrt5
        self.assertLess(g["lam1_lo"] - g["lam0"][1], gap)
        self.assertLess(gap, g["lam1_hi"] - g["lam0"][0])
        self.assertLess(g["theta"], 1e-12)

    def test_tfim_parity_sector(self):
        # Shared with python/tests/test_states.py: L = 3, h0 = 1/4.
        h0, dh = xt.tfim_model(3, Q(1, 4))
        even, odd = (xt.parity_sector(3, p, (h0, dh)) for p in (1, -1))
        ge, go = xt.ground_enclosure(even[0]), xt.ground_enclosure(odd[0])
        self.assertLess(ge["lam0"][1], go["lam0"][0])  # ground state even
        gap = 1.8722396629060094
        self.assertLess(ge["lam1_lo"] - ge["lam0"][1], gap)
        self.assertLess(gap, ge["lam1_hi"] - ge["lam0"][0])
        s_lo, s_hi = xc.half_spread_interval(even[1])
        self.assertTrue(s_lo <= Q(1, 2) <= s_hi)  # sum X on the even sector: 3, -1
        with self.assertRaises(ArithmeticError):
            xt.parity_sector(3, 1, (xt.cs.local("Z", 0, 3),))

    def test_degenerate_ground_state_rejected(self):
        with self.assertRaises(ArithmeticError):
            xt.ground_enclosure(xc.rational_matrix([[0, 0, 0], [0, 0, 0], [0, 0, 1]]))

    def test_angle(self):
        u = acb_mat([[1], [0]])
        v = acb_mat([[1], [1]])
        lo, hi = xt.fs_angle_interval(u, v)
        self.assertTrue(lo <= Q(np.pi / 4) * (1 + Q(1, 10**15)))
        self.assertTrue(hi >= Q(np.pi / 4) * (1 - Q(1, 10**15)))


class Diamond(unittest.TestCase):
    def test_unitary_difference(self):
        w = expm(-1j * 0.3 * hermitian(2))
        d = np.kron(w.conj(), w) - np.eye(4)
        j = xt.choi(xc.exact_matrix(d))
        up = xt.diamond_upper(j, 2)[0]
        ang = np.angle(np.linalg.eigvals(w))
        span = abs(ang[0] - ang[1])
        span = min(span, 2 * np.pi - span)
        exact = 2 * np.sin(span / 2)
        self.assertGreaterEqual(float(up), exact * (1 - 1e-12))
        self.assertLess(float(up), exact * (1 + 1e-6))
        self.assertLessEqual(float(xt.trace_norm_lower(j)) / 2, exact * (1 + 1e-12))

    def test_against_solver_free(self):
        h, v = hermitian(2), RNG.normal(size=(2, 2)) + 0j
        s = expm(lb.hamiltonian_superop(h) + 0.3 * lb.dissipator(v))
        d = s - np.kron(expm(-1j * h).conj(), expm(-1j * h))
        self.assertTrue(
            np.array_equal(xc.midpoint(xt.choi(xc.exact_matrix(d))), lb.choi_matrix(d))
        )
        up = xt.diamond_upper(xt.choi(xc.exact_matrix(d)), 2)[0]
        free = lb.diamond_norm_free(d).value_certified
        self.assertLess(abs(float(up) / free - 1), 1e-5)

    def test_unitary_closed_form(self):
        lo, hi = xt.unitary_half_diamond((Q(3, 5), Q(3, 5)))
        self.assertTrue(lo <= Q(4, 5) <= hi)


class WorstChannel(unittest.TestCase):
    """F_wcch against F_T^2: enclosed witness value, rate row, negative control."""

    def test_value_upper_against_float(self):
        h, v = hermitian(2), RNG.normal(size=(2, 2)) + 0j
        s = expm(lb.hamiltonian_superop(h) + 0.3 * lb.dissipator(v))
        uf = expm(-0.2j * hermitian(2))
        psi = RNG.normal(size=(2, 2)) + 1j * RNG.normal(size=(2, 2))
        ref = wcl.worst_case_channel_value(s, uf, psi)
        up = xt.channel_value_upper(
            xc.exact_matrix(s), xc.Target(xc.exact_matrix(uf)), psi
        )
        self.assertGreaterEqual(float(up), ref * (1 - 1e-12))
        self.assertLess(float(up), ref * (1 + 1e-9))

    def _dephasing_row(self, hams):
        target = xc.Target(xc.rational_matrix([[1, 0], [0, 1]]))
        structure = xc.dissipator(xc.exact_matrix(Z))
        # L = t_f ||D[Z]||_dia / 2 = 1.
        return xt.worst_rate_row(target, hams, structure, [Q(1, 2), Q(1, 2)], Q(1))

    def test_idle_dephasing_brackets_the_crossing(self):
        # F_wcch(g) = (1 + exp(-2 g)) / 2: crossing at -log(2 F_T^2 - 1) / 2.
        zero = acb_mat(2, 2)
        row = self._dephasing_row([zero, zero])
        crossing = -0.5 * np.log(2 * 0.999**2 - 1)
        self.assertEqual(row["Mwc_status"], "bracketed")
        self.assertLessEqual(float(row["Mwc_lo"]), crossing)
        self.assertGreaterEqual(float(row["Mwc_hi"]), crossing)
        self.assertLess(float(row["Mwc_hi"]) / float(row["Mwc_lo"]) - 1, 1e-5)
        self.assertAlmostEqual(float(row["r0wc_lo"]), 1 - 0.999**2, delta=1e-15)
        self.assertLess(float(row["witness_F_hi"]), 0.999**2)

    def test_unsafe_nominal_has_no_certificate(self):
        # F_wc = cos(0.1) < F_T: no worst-case certificate, witness at 0.
        h = xc.exact_matrix(0.1 * X)
        row = self._dephasing_row([h, h])
        self.assertEqual(row["Mwc_status"], "unsafe_origin")
        self.assertEqual(float(row["Mwc_lo"]), 0.0)
        self.assertEqual(float(row["Mwc_hi"]), 0.0)
        self.assertEqual(float(row["r0wc_lo"]), 0.0)


class Gauges(unittest.TestCase):
    def test_gauge_against_float(self):
        n, tau = 4, 5
        mats = [np.real(hermitian(n)) for _ in range(2)]
        coeffs = [[Q(float(x)) for x in RNG.normal(size=tau)] for _ in range(2)]
        hbar = [xt._traceless_rational(m, n) for m in mats]
        grams = [[xt._gram(a, b) for b in hbar] for a in hbar]
        data = xt.GaugeData(coeffs, grams, Q(1, 3))
        lists = [[float(c) * m for c in cs] for cs, m in zip(coeffs, mats, strict=True)]
        pg = PathGauge(grams=interval_grams(lists, make_traceless=True), dt=1 / 3)
        d = [Q(1), Q(-2)]
        # Floating references: roundoff only.
        self.assertTrue(inside(pg.C(np.array([1.0, -2.0])), data.gauge(d), 1e-13))
        self.assertTrue(inside(pg.alpha_cs(), data.alpha_cs(), 1e-13))
        self.assertTrue(inside(pg.C_box(np.ones(2)), data.box([Q(1), Q(1)]), 1e-13))


class IntegratedSigma(unittest.TestCase):
    def test_static_state(self):
        # H = 0: the state does not move, so int sigma = T sigma_0 exactly.
        b = hermitian(2)
        psi = np.array([1, 0], dtype=complex)
        sigma = np.linalg.norm(b @ psi - (psi.conj() @ b @ psi) * psi)
        zero = acb_mat(2, 2)
        lo, hi = xt.integrated_sigma(
            [zero] * 3, [xc.exact_matrix(b)] * 3, Q(1, 2), acb_mat([[1], [0]])
        )
        self.assertTrue(lo <= Q(1.5 * sigma) * (1 + Q(1, 10**12)))
        self.assertTrue(hi >= Q(1.5 * sigma) * (1 - Q(1, 10**12)))

    def test_rotating_state(self):
        # H = X/2, B = Z, psi_0 = |0>: <Z> = cos t, sigma_t = |sin t|.
        h = xc.exact_matrix(X / 2)
        b = xc.exact_matrix(Z)
        lo, hi = xt.integrated_sigma([h] * 2, [b] * 2, Q(1), acb_mat([[1], [0]]))
        exact = 1 - np.cos(2.0)
        self.assertLessEqual(float(lo), exact)
        self.assertGreaterEqual(float(hi), exact)
        self.assertLess(float(hi - lo), 1e-3)

    def test_sqrt_nonneg_tiny_ball(self):
        # sqrt of [-1e-700, 1e-700] is [0, 1e-350], below the smallest
        # double: a radius built in floating point underflows to 0.
        tiny = arb(0, "1e-700")
        root = xt._sqrt_nonneg(tiny)
        self.assertTrue(root.is_finite())
        self.assertLessEqual(xc.lower(root), 0)
        self.assertGreaterEqual(xc.upper(root), xc.upper(arb("1e-350")))


if __name__ == "__main__":
    unittest.main()

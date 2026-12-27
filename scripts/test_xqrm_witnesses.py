# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reference cases for the enclosed witnesses and new-method coefficients.

Run with python-flint: it checks certify_new_methods.py (Van Loan piece
integrals, Hermitian eigenvalue, spectral and trace-norm bounds, chord
ray coefficients against the floating library), worst-case bounds of
verify_xqrm_replay.py, and ensemble trajectory-witness enclosure
(certify_witnesses.py enclose-trajectories), with negative controls.
"""

from fractions import Fraction as Q
import sys
import unittest
from pathlib import Path

import numpy as np
from flint import acb_mat, ctx
from scipy.integrate import quad_vec
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/src")]

import certify_new_methods as nm  # noqa: E402
import verify_xqrm_replay as vr  # noqa: E402
import xqrm_certify as xc  # noqa: E402
from qrobustness.lengthspace import chord_ray_coefficients  # noqa: E402
from qrobustness.worstcase import worst_case_amplitude  # noqa: E402
from qrobustness.worstcase import worst_case_ray_coefficients  # noqa: E402

RNG = np.random.default_rng(7)


def hermitian(n, scale=1.0):
    a = RNG.normal(size=(n, n)) + 1j * RNG.normal(size=(n, n))
    return scale * 0.5 * (a + a.conj().T)


class Norms(unittest.TestCase):
    def setUp(self):
        ctx.prec = 128

    def test_hermitian_bounds_contain_spectrum(self):
        for n in (2, 4, 8):
            h = hermitian(n)
            lo, hi = nm.herm_bounds(xc.exact_matrix(h))
            w = np.linalg.eigvalsh(h)
            self.assertLessEqual(float(lo), w[0] + 1e-15)
            self.assertGreaterEqual(float(hi), w[-1] - 1e-15)
            self.assertLess(float(hi) - w[-1], 1e-12)
            self.assertLess(w[0] - float(lo), 1e-12)

    def test_spectral_and_half_spread(self):
        h = hermitian(4)
        w = np.linalg.eigvalsh(h)
        m = xc.exact_matrix(h)
        self.assertGreaterEqual(float(nm.spec_hi(m)), np.max(np.abs(w)))
        self.assertGreaterEqual(float(nm.half_spread_hi(m)), (w[-1] - w[0]) / 2)
        self.assertLess(float(nm.half_spread_hi(m)) - (w[-1] - w[0]) / 2, 1e-12)

    def test_trace_norm_upper(self):
        y = hermitian(16)
        exact = np.sum(np.abs(np.linalg.eigvalsh(y)))
        bound = float(nm.trace_norm_hi(xc.exact_matrix(y)))
        self.assertGreaterEqual(bound, exact * (1 - 1e-15))
        self.assertLess(bound - exact, 1e-10 * exact)

    def test_trace_norm_rejects_too_small(self):
        # Negative control: a bound below the trace norm would fail here.
        y = np.diag([1.0, -2.0, 3.0, -4.0]).astype(complex)
        self.assertGreaterEqual(nm.trace_norm_hi(xc.exact_matrix(y)), Q(10))

    def test_zero_matrix(self):
        self.assertEqual(nm.herm_bounds(acb_mat(3, 3)), (Q(0), Q(0)))


class PieceIntegrals(unittest.TestCase):
    def setUp(self):
        ctx.prec = 128

    def test_van_loan_matches_quadrature(self):
        h, b = hermitian(4), hermitian(4)
        b -= np.trace(b) / 4 * np.eye(4)
        tau = 0.3
        ref, _ = quad_vec(
            lambda s: expm(1j * h * s) @ b @ expm(-1j * h * s), 0, tau, epsabs=1e-13
        )
        enc = nm._block_integral(xc.exact_matrix(h), xc.exact_matrix(b), Q(tau))
        self.assertLess(np.max(np.abs(xc.midpoint(enc) - ref)), 1e-11)

    def test_commuting_structure_is_static(self):
        # [H, B] = 0: the integral is tau B exactly up to rounding.
        h = np.diag([1.0, 2.0, -1.0, 0.5]).astype(complex)
        b = np.diag([1.0, -1.0, 0.5, -0.5]).astype(complex)
        enc = nm._block_integral(xc.exact_matrix(h), xc.exact_matrix(b), Q(1, 4))
        self.assertLess(np.max(np.abs(xc.midpoint(enc) - 0.25 * b)), 1e-30)


class ChordRay(unittest.TestCase):
    def test_coefficients_match_floating_library(self):
        ctx.prec = 192
        h0, x1, x2, _ = nm.cnot_model()
        c = nm.read_cnot_controllers()[0]
        hams = [
            h0 + nm.ball(a) * x1 + nm.ball(b) * x2
            for a, b in zip(c["u"][0], c["u"][1], strict=True)
        ]
        structs = [nm.ball(a) * x1 for a in c["u"][0]]
        ps = nm.pieces(hams, structs, nm.DT, nm.Q)
        path, a, b, _ = nm.ray_coefficients(ps, 4, worst=False)
        path_wc, a_wc, b_wc, _ = nm.ray_coefficients(ps, 4, worst=True)
        hf = [xc.midpoint(m) for m in hams]
        sf = [xc.midpoint(m) for m in structs]
        fl = chord_ray_coefficients(hf, [sf], 0.2, [1.0], 8)
        fw = worst_case_ray_coefficients(hf, [sf], 0.2, [1.0], 8)
        for enc, ref in ((path, fl.path), (a, fl.a), (b, fl.b)):
            self.assertLess(abs(float(enc) / ref - 1), 1e-9)
        for enc, ref in ((path_wc, fw.path), (a_wc, fw.a), (b_wc, fw.b)):
            self.assertLess(abs(float(enc) / ref - 1), 1e-9)

    def test_quadratic_radius(self):
        # a r + b r^2 = B at r = 1 for a = b = 1, B = 2.
        r = nm.quadratic_radius_lo(Q(1), Q(1), Q(2))
        self.assertLessEqual(r, 1)
        self.assertGreater(r, 1 - Q(1, 10**30))


class WorstCaseWitness(unittest.TestCase):
    def test_bounds_bracket_floating_value(self):
        ctx.prec = 128
        # A unitary close to the CNOT target: CNOT times exp(-i K).
        k = hermitian(4, 0.05)
        target = xc.midpoint(vr.TARGET)
        u = target @ expm(-1j * k)
        lo, hi, state = vr.worst_case_bounds(xc.exact_matrix(u))
        ref = worst_case_amplitude(u, target)
        self.assertLessEqual(float(lo), ref + 1e-15)
        self.assertGreaterEqual(float(hi), ref - 1e-15)
        self.assertLess(float(hi - lo), 1e-12)
        psi = np.array([complex(float(a), float(b)) for a, b in state])
        w = target.conj().T @ u
        self.assertAlmostEqual(
            abs(np.vdot(psi, w @ psi)) / np.vdot(psi, psi).real, ref, places=12
        )

    def test_threshold_negative_control(self):
        # The identity has F_wc = 1, so no witness may be accepted.
        ctx.prec = 128
        lo, hi, _ = vr.worst_case_bounds(vr.TARGET)
        self.assertEqual(hi, 1)
        self.assertGreater(lo, Q(999, 1000))


class TrajectoryWitnesses(unittest.TestCase):
    """certify_witnesses.py enclose-trajectories on a fresh CNOT search."""

    def setUp(self):
        ctx.prec = 128

    def _row(self, case, delta, psi=None, F=0.5):
        row = {
            "ensemble": "cnot",
            "controller": "1",
            "structure": "X1",
            "case": case,
            "found": "1",
            "m_adv": repr(float(np.max(np.abs(delta)))),
            "F_adv": repr(F),
        }
        traj = {
            "delta": [float(x) for x in delta],
            "psi_re": None if psi is None else [float(x) for x in np.real(psi)],
            "psi_im": None if psi is None else [float(x) for x in np.imag(psi)],
        }
        return row, traj, 1

    def test_witnesses_are_confirmed_and_controls_are_not(self):
        import certify_witnesses as cw
        import run_adversarial_witnesses as rw
        from qrobustness import adversary

        _, _, model = rw.ensemble("cnot")
        hams, structs, dt, uf = model(0, "X1")
        warm = None
        for case in adversary.CASES:
            w = adversary.trajectory_witness(
                hams, structs, dt, uf, 0.999, case, warm=warm
            )
            warm = w.delta
            out = cw.enclose_trajectory(self._row(case, w.delta, w.psi, w.F_adv))
            self.assertEqual(out["violated"], 1)
            self.assertGreaterEqual(float(out["amp_hi"]), w.m_adv)
            self.assertLessEqual(float(out["F_lo"]), w.F_adv + 1e-13)
            self.assertGreaterEqual(float(out["F_hi"]), w.F_adv - 1e-13)
            self.assertLessEqual(float(out["Fwc_hi"]), float(out["F_hi"]) + 1e-15)
            # Negative control: half the witness is safe.
            out = cw.enclose_trajectory(self._row(case, 0.5 * w.delta, w.psi))
            self.assertEqual(out["violated"], 0)
        # A row without a witness stays empty.
        row, traj, q = self._row("avg", np.zeros(20))
        row["found"] = "0"
        out = cw.enclose_trajectory((row, traj, q))
        self.assertEqual((out["violated"], out["amp_hi"]), (0, ""))


if __name__ == "__main__":
    unittest.main()

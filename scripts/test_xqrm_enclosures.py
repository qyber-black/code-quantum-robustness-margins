# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Negative controls and analytic reference cases on the verified path."""

from fractions import Fraction as Q
from pathlib import Path
import json
import unittest

from flint import acb_mat, arb, ctx

import numpy as np

from gen_not_pulse_comparison import qubit_trajectory_cap
from verify_xqrm_replay import check_pair, checked_witness, static_prefix
from xqrm_enclosures import (
    GaugeCheck,
    assembly_corrected_diamond_bound,
    ball,
    coherent_checks,
    constant_interaction_box_check,
    lindblad_checks,
    static_chord_check,
)

X = acb_mat([[0, 1], [1, 0]])
Z = acb_mat([[1, 0], [0, -1]])
IDENTITY = acb_mat([[1, 0], [0, 1]])
ROOT = Path(__file__).resolve().parents[1]


class EnclosureTests(unittest.TestCase):
    def test_joint_cancellation_and_signed_vertices(self):
        with ctx.workprec(128):
            checks = coherent_checks(
                [[X, X]], [1], [1, -1], [1, 1], 1, Q(99, 100), trajectory=[[1, -1]]
            )
        self.assertEqual(checks["static_angular"].gauge_upper, 0)
        self.assertTrue(checks["trajectory_integrated_angular"].certified)
        self.assertTrue(checks["static_joint_lipschitz"].certified)
        self.assertFalse(checks["static_separable_lipschitz"].certified)
        self.assertGreaterEqual(checks["trajectory_box_angular"].gauge_upper, 2)
        self.assertFalse(checks["trajectory_box_angular"].certified)

    def test_constant_interaction_box_covers_both_orders_and_same_window_pairs(self):
        zero = acb_mat(2, 2)
        threshold = Q(999, 1000)
        with ctx.workprec(128):
            separated = constant_interaction_box_check(
                [[X, zero], [zero, Z]], [1, 1], [Q(3, 100)] * 2, 1, threshold
            )
            same_window = constant_interaction_box_check(
                [[X, Z]], [1], [Q(3, 100)] * 2, 1, threshold
            )
            outside = constant_interaction_box_check(
                [[X, zero], [zero, Z]], [1, 1], [Q(4, 100)] * 2, 1, threshold
            )
        self.assertTrue(separated.certified)
        self.assertTrue(same_window.certified)
        self.assertFalse(outside.certified)
        # In either model the linear Gram cost is sqrt(2)*m. Two triangular
        # same-window terms integrate to the one ordered cross-window term.
        self.assertAlmostEqual(
            float(separated.gauge_upper), float(same_window.gauge_upper)
        )

    def test_static_chord_uses_cancellation_but_rejects_a_failed_budget(self):
        with ctx.workprec(128):
            accepted = static_chord_check([X, -X], [1, 1], 1, Q(999, 1000))
            rejected = static_chord_check([X, X], [1, 1], 1, Q(999, 1000))
        self.assertEqual(accepted.gauge_upper, 0)
        self.assertTrue(accepted.certified)
        self.assertFalse(rejected.certified)

    def test_static_chord_counts_variation_within_an_interval(self):
        # Echo whose generators vary inside each interval enclosure.
        # Without within-interval commutators the chord bound is about
        # 0.080; with them about 0.120, below the path bound 2.
        with ctx.workprec(128):
            wobble = arb(0, 0.01) * Z
            check = static_chord_check(
                [X + wobble, -1 * X + wobble], [1, 1], 1, Q(1, 2)
            )
        self.assertGreater(check.gauge_upper, Q(1, 10))
        self.assertLess(check.gauge_upper, 1)

    def test_irrelevant_identity_and_orthogonal_structure(self):
        with ctx.workprec(128):
            checks = coherent_checks(
                [[IDENTITY, Z]], [1], [3, Q(1, 50)], [3, Q(3, 100)], 1, Q(999, 1000)
            )
        self.assertTrue(checks["static_angular"].certified)
        self.assertGreaterEqual(checks["static_angular"].gauge_upper, Q(1, 50))
        self.assertGreaterEqual(checks["trajectory_box_angular"].gauge_upper, Q(3, 100))

    def test_joint_diamond_and_model_residual(self):
        represented = acb_mat(4, 4)
        model = acb_mat(
            [[ball(Q(1, 1000)), 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        )
        with ctx.workprec(128):
            bound = assembly_corrected_diamond_bound(0, model, represented, 2)
            checks = lindblad_checks(
                [[model, model]],
                [1],
                [1, -1],
                [1, 1],
                1,
                Q(999, 1000),
                2,
                trajectory=[[1, -1]],
            )
        self.assertGreaterEqual(bound, Q(1, 500))
        self.assertTrue(checks["static_joint_diamond"].certified)
        self.assertTrue(checks["trajectory_integrated_diamond"].certified)
        self.assertFalse(checks["trajectory_separable_diamond"].certified)

    def test_signed_enclosure_at_boundary(self):
        self.assertTrue(GaugeCheck(Q(1, 3), Q(1, 3)).certified)
        self.assertFalse(GaugeCheck(Q(1, 3) + Q(1, 10**50), Q(1, 3)).certified)
        with self.assertRaises(ValueError):
            coherent_checks([[X]], [1], [0], [0], Q(999, 1000), Q(999, 1000))

    def test_threshold_touch_and_gap(self):
        class TouchingFidelity:
            def fidelity(self, _):
                return Q(899, 1000), Q(9, 10)

            def radius(self, lower, threshold):
                return Q(1, 4) if lower > threshold else Q(0)

        model = TouchingFidelity()
        self.assertIsNone(checked_witness(model, [Q(1, 2)] * 20, Q(9, 10)))
        self.assertIsNone(static_prefix(model, Q(1, 2), Q(9, 10), 1, (Q(1), Q(1))))

    def test_opposite_profile_caps(self):
        with ctx.workprec(128):
            threshold = Q(999, 1000)
            target = (1 - ball(threshold) ** 2).sqrt()
            for planar, upper in ((False, 897), (True, 704)):
                cap = qubit_trajectory_cap(threshold, planar=planar)
                self.assertLess(cap, Q(upper, 10000))
                self.assertGreater(cap, Q(upper - 1, 10000))
                c = 2 / arb.pi() if planar else ball(Q(1, 2))
                self.assertTrue(c * ball(cap) - ball(cap**3 / 6) > target)

    def test_planar_margin_bracket(self):
        with ctx.workprec(128):
            beta = ball(Q(999, 1000)).acos()
            limit = arb.pi() * beta / 2
            cap = ball(qubit_trajectory_cap(planar=True))
            self.assertTrue(ball(Q(70254, 10**6)) < limit)
            self.assertTrue(limit < cap)
            self.assertTrue(cap < ball(Q(70322, 10**6)))
            # Positive root of 2m/pi + m^2/(pi*n) = beta, n=1 mod 4.
            previous = ball(0)
            for n in (1, 5, 41, 401, 4001):
                radius = arb.pi() * beta / (1 + (1 + arb.pi() * beta / n).sqrt())
                self.assertTrue(previous < radius)
                self.assertTrue(radius < limit)
                self.assertTrue((2 * radius + radius**2 / n).contains(arb.pi() * beta))
                previous = radius
            self.assertTrue(previous > ball(Q(70253, 10**6)))

    def test_no_qubit_generator_path_tolerates_the_trajectory_cap(self):
        with ctx.workprec(128):
            cap = float(qubit_trajectory_cap())
            with self.assertRaises(ArithmeticError):
                qubit_trajectory_cap(Q(9, 10))
        rng = np.random.default_rng(0)
        tests = rng.normal(size=(2000, 3))
        tests /= np.linalg.norm(tests, axis=1)[:, None]
        for pieces in (1, 2, 3, 6, 40, 200):
            for _ in range(5):
                # Interaction generators of unit length on equal pieces of [0, 1].
                g = rng.normal(size=(pieces, 3))
                g /= np.linalg.norm(g, axis=1)[:, None]
                f = tests[np.argmax(np.abs(tests @ g.T).mean(axis=1))]
                co, si = np.cos(cap / pieces), np.sin(cap / pieces)
                overlaps = []
                for polarity in (-1, 1):
                    w, v = 1.0, np.zeros(3)
                    for sign, axis in zip(np.sign(g @ f), g, strict=True):
                        a = polarity * si * sign * axis
                        w, v = co * w - a @ v, co * v + w * a + np.cross(a, v)
                    overlaps.append(abs(w))
                self.assertLess(min(overlaps), 0.999)

    def test_wrong_trajectory_cannot_prove_the_reversal(self):
        data = json.loads(
            (ROOT / "results/cnot-python/cnot_evidence_0.999.json").read_bytes()
        )
        pair = {r["kind"]: r for r in data["controllers"] if r["seed"] == 20260810}
        pair["robust"]["channels"]["X2"]["trajectory_witness"] = [0] * 20
        result = check_pair(pair["nominal"], pair["robust"], 1, Q(999, 1000))
        self.assertEqual(result["status"], "unresolved")


if __name__ == "__main__":
    unittest.main()

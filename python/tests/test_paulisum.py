# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pauli-sum Gram data and separable weights against hand values and matrices.

REF_* values are shared with matlab/tests/test_paulisum.m:
A = 2 XZ + II/2, B = XZ - 3 YY, C = (ZI + XI)/4 on two qubits. XZ and YY
commute, so the half-spread of B is the l1 bound 4. ZI and XI anticommute,
so the half-spread of C is sqrt(2)/4, the Choi speed, below the l1 bound 1/2.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from qrobustness import lengthspace as ls
from qrobustness import paulisum as ps
from qrobustness.states import half_spread

A = ps.pauli_sum(["XZ", "II", "XZ"], [1.0, 0.5, 1.0])
B = ps.pauli_sum(["XZ", "YY"], [1.0, -3.0])
C = ps.pauli_sum(["ZI", "XI"], [0.25, 0.25])
LISTS = [[A, ps.scaled(A, 2.0)], [B, B], [C, ps.scaled(C, 0.0)]]
DTS = [0.5, 0.25]

REF_Q1 = [[4.0, 2.0, 0.0], [2.0, 10.0, 0.0], [0.0, 0.0, 0.125]]
REF_Q2 = [[16.0, 4.0, 0.0], [4.0, 10.0, 0.0], [0.0, 0.0, 0.0]]
REF_CHOI = [2.0, 3.1622776601683795, 0.35355339059327373]
REF_BOUND = [2.0, 4.0, 0.5]
REF_EXACT = [True, False, False]
REF_W = [2.0, 2.3717082451262845, 0.17677669529663687]
REF_S = [2.0, 3.0, 0.25]
REF_COST = {"lookups": 13, "products": 10, "entries": 12, "terms": 8, "stored": 26}
REF_HALF_SPREAD = [2.0, 4.0, 0.35355339059327373]


def test_canonical_form():
    assert A == {"II": 0.5, "XZ": 2.0}
    assert list(C) == ["XI", "ZI"]
    assert ps.pauli_sum(["ZZ", "ZZ"], [1.0, -1.0]) == {}
    assert ps.traceless_part(A) == {"XZ": 2.0}
    assert ps.scaled(B, 0.0) == {}


def test_reference_values():
    Q = ps.interval_grams(LISTS)
    np.testing.assert_array_equal(Q[0], REF_Q1)
    np.testing.assert_array_equal(Q[1], REF_Q2)
    np.testing.assert_allclose(
        [ps.choi_speed(op) for op in (A, B, C)], REF_CHOI, rtol=1e-15
    )
    bounds = [ps.half_spread_bound(op) for op in (A, B, C)]
    assert [b for b, _ in bounds] == REF_BOUND
    assert [e for _, e in bounds] == REF_EXACT
    w, s, exact = ps.separable_weights(LISTS, DTS)
    np.testing.assert_allclose(w, REF_W, rtol=1e-15)
    np.testing.assert_array_equal(s, REF_S)
    assert exact.tolist() == REF_EXACT
    assert ps.gram_cost(LISTS) == REF_COST


def test_matrices_agree_with_the_dense_library():
    dense = [[ps.to_matrix(op, 2) for op in row] for row in LISTS]
    for Qp, Qd in zip(
        ps.interval_grams(LISTS), ls.interval_grams(dense, True, True), strict=True
    ):
        np.testing.assert_allclose(Qp, Qd, atol=1e-14)
    np.testing.assert_allclose(
        [half_spread(ps.to_matrix(op)) for op in (A, B, C)], REF_HALF_SPREAD, rtol=1e-14
    )


def test_pauli_matrices_match_kronecker_products():
    one = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }
    for letters in itertools.product("IXYZ", repeat=3):
        label = "".join(letters)
        M = np.kron(np.kron(one[letters[0]], one[letters[1]]), one[letters[2]])
        np.testing.assert_array_equal(ps.to_matrix({label: 1.0}), M)


def test_random_sums_agree_and_bound_the_half_spread():
    rng = np.random.default_rng(20261218)
    labels = ["".join(t) for t in itertools.product("IXYZ", repeat=3)]
    for _ in range(20):
        ops = [
            ps.pauli_sum(
                list(rng.choice(labels, size=4, replace=False)), rng.normal(size=4)
            )
            for _ in range(3)
        ]
        Qp = ps.gram(ops)
        Qd = ls.interval_grams([[ps.to_matrix(op, 3)] for op in ops], True, True)[0]
        np.testing.assert_allclose(Qp, Qd, atol=1e-13)
        for op in ops:
            exact = half_spread(ps.to_matrix(op, 3))
            bound, is_exact = ps.half_spread_bound(op)
            assert ps.choi_speed(op) <= exact * (1 + 1e-12) + 1e-14
            assert exact <= bound * (1 + 1e-12) + 1e-14
            if is_exact:
                assert exact == pytest.approx(bound, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize(
    ("call", "args"),
    [
        (ps.pauli_sum, (["XQ"], [1.0])),
        (ps.pauli_sum, (["X", "XX"], [1.0, 1.0])),
        (ps.pauli_sum, (["X"], [1.0, 2.0])),
        (ps.pauli_sum, (["X"], [1j])),
        (ps.pauli_sum, (["X"], [float("nan")])),
        (ps.gram, ([{"X": 1.0}, {"XX": 1.0}],)),
        (ps.interval_grams, ([[A], [A, A]],)),
        (ps.separable_weights, (LISTS, -1.0)),
        (ps.to_matrix, ({},)),
        (ps.to_matrix, ({"XX": 1.0}, 3)),
    ],
)
def test_invalid_input(call, args):
    with pytest.raises(ValueError):
        call(*args)

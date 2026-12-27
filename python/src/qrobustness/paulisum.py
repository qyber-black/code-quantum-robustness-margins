# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gram data and separable weights of Hermitian Pauli sums, without matrices.

A Pauli sum ``H = sum_a c_a P_a`` on n qubits is a dict from Pauli label
(string over ``IXYZ`` of length n, qubit 1 leftmost, most significant
tensor factor) to a real coefficient. Paulis are orthonormal,
``Tr(P_a P_b) / N = delta_ab``, ``N = 2^n``. Normalised traceless Gram
entries of Remark rem:choi:

    Q_ij = Re Tr(Hbar_i Hbar_j) / N = sum_{a != I...I} c_ia c_ja.

Choi speed ``||Hbar||_F / sqrt(N) = sqrt(sum_{a != I} c_a^2)``.
A single string ``c P`` has eigenvalues ``+-c``, half-spread ``|c|``.
For a sum, the triangle inequality gives upper bound
``sum_{a != I} |c_a|``, exact for at most one non-identity string.
Joint half-spread of a general sum needs extreme eigenvalues and is
not computed here.

No ``2^n``-dimensional matrix is formed except by :func:`to_matrix`,
which validates the other functions against dense library routines on
small n. :func:`gram_cost` counts the lookups and products of
:func:`gram`, so cost can be reported as operations rather than wall
time.

Peer of MATLAB ``qrobustness.paulisum``.
"""

from __future__ import annotations

from math import isfinite
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

Array = np.ndarray
PauliSum = Dict[str, float]

__all__ = [
    "pauli_sum",
    "scaled",
    "traceless_part",
    "choi_speed",
    "half_spread_bound",
    "gram",
    "interval_grams",
    "separable_weights",
    "gram_cost",
    "to_matrix",
]

_LETTERS = frozenset("IXYZ")


def _check_label(label: str, n: int | None) -> int:
    if not isinstance(label, str) or not label or not set(label) <= _LETTERS:
        raise ValueError(f"a Pauli label is a nonempty string over IXYZ, got {label!r}")
    if n is not None and len(label) != n:
        raise ValueError(f"label {label!r} does not have {n} qubits")
    return len(label)


def _qubits(op: Mapping[str, float]) -> int | None:
    """Number of qubits of a canonical Pauli sum (None if it is empty)."""
    for label in op:
        return len(label)
    return None


def _is_identity(label: str) -> bool:
    return label.count("I") == len(label)


def pauli_sum(labels: Sequence[str], coeffs: Sequence[float]) -> PauliSum:
    """Canonical Pauli sum from labels and real coefficients.

    Repeated labels added; zeros dropped; sorted by label. All labels
    must have the same length.

    Parameters
    ----------
    labels : sequence of str
        Pauli labels over ``IXYZ``, qubit 1 leftmost.
    coeffs : sequence of float
        Real, finite coefficients (Hermitian sums only).

    Returns
    -------
    dict
        Label -> coefficient, sorted by label, without zero entries.
    """
    labels = list(labels)
    coeffs = list(coeffs)
    if len(labels) != len(coeffs):
        raise ValueError("give one coefficient per label")
    out: Dict[str, float] = {}
    n = None
    for label, c in zip(labels, coeffs, strict=True):
        n = _check_label(label, n)
        if isinstance(c, complex) or not isfinite(float(c)):
            raise ValueError("coefficients must be real and finite")
        out[label] = out.get(label, 0.0) + float(c)
    return {k: out[k] for k in sorted(out) if out[k] != 0.0}


def scaled(op: Mapping[str, float], c: float) -> PauliSum:
    """``c * op`` (the empty sum when ``c == 0``)."""
    c = float(c)
    if not isfinite(c):
        raise ValueError("the scale must be finite")
    if c == 0.0:
        return {}
    return {k: c * v for k, v in op.items() if c * v != 0.0}


def traceless_part(op: Mapping[str, float]) -> PauliSum:
    """``Hbar = H - Tr(H) I / N``: drop the identity string."""
    return {k: v for k, v in op.items() if not _is_identity(k)}


def choi_speed(op: Mapping[str, float]) -> float:
    """Choi speed ``||Hbar||_F / sqrt(N) = sqrt(sum_{a != I} c_a^2)``."""
    return float(np.hypot.reduce([0.0, *traceless_part(op).values()]))


def half_spread_bound(op: Mapping[str, float]) -> Tuple[float, bool]:
    """Upper bound on the half-spread ``||H||_c`` and whether it is exact.

    Returns ``sum_{a != I} |c_a|`` (triangle inequality, ``||P_a||_c = 1``)
    and ``True`` when at most one non-identity string is present. There
    the bound equals ``||H||_c``. The Choi speed :func:`choi_speed` is a
    lower bound on ``||H||_c``.
    """
    bar = traceless_part(op)
    return float(sum(abs(v) for v in bar.values())), len(bar) <= 1


def gram(ops: Sequence[Mapping[str, float]]) -> Array:
    """Normalised traceless Gram matrix ``Q_ij = Re Tr(Hbar_i Hbar_j) / N``.

    Each entry iterates over the smaller of the two sums and looks its
    labels up in the larger, as :func:`gram_cost` counts.

    Parameters
    ----------
    ops : sequence of p Pauli sums on the same number of qubits

    Returns
    -------
    ndarray, shape (p, p)
    """
    bars = [traceless_part(op) for op in ops]
    sizes = {_qubits(b) for b in bars} - {None}
    if len(sizes) > 1:
        raise ValueError("all operators must act on the same number of qubits")
    p = len(bars)
    Q = np.zeros((p, p))
    for i in range(p):
        for j in range(i, p):
            a, b = (
                (bars[i], bars[j])
                if len(bars[i]) <= len(bars[j])
                else (bars[j], bars[i])
            )
            g = 0.0
            for label, c in a.items():
                other = b.get(label)
                if other is not None:
                    g += c * other
            Q[i, j] = Q[j, i] = g
    return Q


def _check_lists(op_lists) -> Tuple[int, int]:
    p = len(op_lists)
    if p == 0:
        raise ValueError("require at least one structure")
    tau = len(op_lists[0])
    if tau == 0 or any(len(row) != tau for row in op_lists):
        raise ValueError("require structures on every interval")
    return p, tau


def interval_grams(op_lists: Sequence[Sequence[Mapping[str, float]]]) -> List[Array]:
    """Per-interval Gram matrices ``Q^(k)`` from Pauli coefficients.

    Peer of ``lengthspace.interval_grams(..., make_traceless=True,
    normalise=True)`` on the matrices of the same sums. Feed the result
    to :class:`qrobustness.lengthspace.PathGauge` for the gauge
    ``Delta sum_k sqrt(x^T Q^(k) x)``.

    Parameters
    ----------
    op_lists : sequence of p lists of tau Pauli sums
        ``op_lists[j][k]`` is structure j on interval k.

    Returns
    -------
    list of tau ndarrays, shape (p, p)
    """
    p, tau = _check_lists(op_lists)
    return [gram([op_lists[j][k] for j in range(p)]) for k in range(tau)]


def separable_weights(
    op_lists: Sequence[Sequence[Mapping[str, float]]], dt
) -> Tuple[Array, Array, Array]:
    """Average-case and worst-case separable weights per structure.

    Returns ``(w, s, exact)``. ``w_j = sum_k Delta_k ||Hbar_j^(k)||_F /
    sqrt(N)`` exact. ``s_j = sum_k Delta_k`` times
    :func:`half_spread_bound` upper-bounds the separable half-spread
    weight, so a radius from it remains certified. ``exact_j`` true when
    every interval operator of structure j has at most one non-identity
    string; then ``s_j`` is the separable weight itself.

    Parameters
    ----------
    op_lists : sequence of p lists of tau Pauli sums
    dt : float or sequence of tau floats
        Interval durations, finite and nonnegative.
    """
    p, tau = _check_lists(op_lists)
    dts = np.broadcast_to(np.asarray(dt, dtype=float), (tau,))
    if not np.all(np.isfinite(dts)) or np.any(dts < 0):
        raise ValueError("durations must be finite and nonnegative")
    w = np.zeros(p)
    s = np.zeros(p)
    exact = np.ones(p, dtype=bool)
    for j in range(p):
        for k in range(tau):
            op = op_lists[j][k]
            w[j] += dts[k] * choi_speed(op)
            bound, ok = half_spread_bound(op)
            s[j] += dts[k] * bound
            exact[j] &= ok
    return w, s, exact


def gram_cost(op_lists: Sequence[Sequence[Mapping[str, float]]]) -> Dict[str, int]:
    """Counts of the work :func:`interval_grams` does and the numbers it stores.

    Returns a dict. ``lookups``: label lookups, the smaller sum's size
    per entry. ``products``: coefficient products, the common labels per
    entry. ``entries``: Gram entries computed, ``tau p (p + 1) / 2``.
    ``terms``: non-identity coefficients held over all structures and
    intervals. ``stored``: ``terms`` plus ``tau p^2`` Gram numbers.
    """
    p, tau = _check_lists(op_lists)
    lookups = products = terms = 0
    for k in range(tau):
        bars = [traceless_part(op_lists[j][k]) for j in range(p)]
        terms += sum(len(b) for b in bars)
        for i in range(p):
            for j in range(i, p):
                a, b = (
                    (bars[i], bars[j])
                    if len(bars[i]) <= len(bars[j])
                    else (bars[j], bars[i])
                )
                lookups += len(a)
                products += sum(1 for label in a if label in b)
    entries = tau * p * (p + 1) // 2
    return {
        "lookups": lookups,
        "products": products,
        "entries": entries,
        "terms": terms,
        "stored": terms + tau * p * p,
    }


def to_matrix(op: Mapping[str, float], n: int | None = None) -> Array:
    """Dense ``2^n x 2^n`` matrix of a Pauli sum (validation on small n only).

    Uses ``P |b> = i^{n_Y} (-1)^{popcount(b & z)} |b xor x>``. ``x`` is
    the bit mask of the X and Y factors. ``z`` is that of the Z and Y
    factors. Qubit 1 is the most significant bit.

    Parameters
    ----------
    op : Pauli sum
    n : int, optional
        Number of qubits; required for the empty sum.
    """
    m = _qubits(op)
    if n is None:
        if m is None:
            raise ValueError("give n for the empty Pauli sum")
        n = m
    elif m is not None and m != n:
        raise ValueError(f"operator acts on {m} qubits, not {n}")
    N = 1 << n
    cols = np.arange(N, dtype=np.int64)
    M = np.zeros((N, N), dtype=complex)
    for label, c in op.items():
        xmask = zmask = 0
        ny = 0
        for q, letter in enumerate(label):
            bit = 1 << (n - 1 - q)
            if letter in "XY":
                xmask |= bit
            if letter in "ZY":
                zmask |= bit
            ny += letter == "Y"
        parity = np.zeros(N, dtype=np.int64)
        masked = cols & zmask
        while np.any(masked):
            parity ^= masked & 1
            masked >>= 1
        M[cols ^ xmask, cols] += c * (1j**ny) * (1 - 2 * parity)
    return M

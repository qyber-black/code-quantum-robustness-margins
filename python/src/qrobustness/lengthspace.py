# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared components of the gauge-budget certificates.

Traceless per-interval Gram matrices; angle budget
arccos F_T - arccos F_0; quadratic path gauge :class:`PathGauge`
(``Delta sum_k sqrt(x^T G^(k) x)``) with box bound and certified
inradius. Interval-list refinement. Coefficients and radius of the
sensitivity-aware (chord) bound along a static ray for piecewise
constant interaction-picture generators.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, inf, isfinite, sqrt
from typing import List, Sequence, Tuple

import numpy as np
from scipy.linalg import norm as vector_norm

# Re-exported from core.
from .core import segment_eig, segment_propagator, traceless

Array = np.ndarray
HList = Sequence[Array]

__all__ = [
    "traceless",
    "interval_grams",
    "angle_budget",
    "margin_from",
    "refine",
    "PathGauge",
    "quadratic_radius",
    "static_chord_coefficients",
    "ChordCoefficients",
    "interaction_pieces",
    "chord_ray_coefficients",
]


def interval_grams(
    Hhat_lists: Sequence[HList],
    make_traceless: bool = False,
    normalise: bool = False,
) -> List[Array]:
    """Per-interval Gram matrices ``G^(k)_ij = Re Tr(A_i^(k)' A_j^(k))``.

    ``make_traceless``: P^(k) (C_joint). Both flags: Q^(k) = P^(k)/N
    (C^stat_FS and the trajectory gauge).

    Parameters
    ----------
    Hhat_lists : sequence of p lists of tau ndarrays, shape (N, N)
        Per-structure, per-interval structures.
    make_traceless :
        Use the traceless parts ``A = Hbar`` instead of ``A = Hhat``.
    normalise :
        Divide by the Hilbert-space dimension N.

    Returns
    -------
    list of tau ndarrays, shape (p, p)
    """
    p_structs = len(Hhat_lists)
    tau = len(Hhat_lists[0])
    N = np.asarray(Hhat_lists[0][0]).shape[0]
    grams: List[Array] = []
    for k in range(tau):
        A = [np.asarray(Hhat_lists[j][k]) for j in range(p_structs)]
        if make_traceless:
            A = [traceless(H) for H in A]
        G = np.empty((p_structs, p_structs))
        for i in range(p_structs):
            for j in range(i, p_structs):
                g = float(np.real(np.trace(A[i].conj().T @ A[j])))
                if normalise:
                    g /= N
                G[i, j] = G[j, i] = g
        grams.append(G)
    return grams


def angle_budget(F0: float, FT: float) -> float:
    """Angle budget ``arccos F_T - arccos F_0`` (``F0`` clipped at 1)."""
    return float(np.arccos(FT) - np.arccos(min(F0, 1.0)))


def margin_from(budget: float, speed: float) -> float:
    """``budget / speed``, or ``inf`` when ``speed <= 0``."""
    return budget / speed if speed > 0 else float("inf")


def refine(H_list: HList, Hhat_list: HList, q: int) -> Tuple[list, list]:
    """Split each control interval into ``q`` equal sub-intervals.

    Parameters
    ----------
    H_list, Hhat_list : lists of tau ndarrays, shape (N, N)
        Interval Hamiltonians and structures; must have equal length.
    q :
        Positive integer refinement factor.

    Returns
    -------
    H_ref, Hhat_ref : lists of q*tau ndarrays
        Each entry repeated ``q`` times; the caller divides ``dt`` by ``q``.
    """
    if not isinstance(q, (int, np.integer)) or q < 1:
        raise ValueError(f"q must be a positive integer, got {q!r}")
    if len(H_list) != len(Hhat_list):
        raise ValueError(
            f"lists must have equal length, got {len(H_list)} and {len(Hhat_list)}"
        )
    H_ref = [np.asarray(H) for H in H_list for _ in range(q)]
    Hhat_ref = [np.asarray(H) for H in Hhat_list for _ in range(q)]
    return H_ref, Hhat_ref


@dataclass
class PathGauge:
    """Quadratic path gauge ``C(x) = Delta sum_k sqrt(x^T G^(k) x)``, a seminorm.

    Attributes
    ----------
    grams : list of tau ndarrays, shape (p, p)
        Per-interval Gram matrices G^(k) (P^(k) or Q^(k)).
    dt : float
        Interval length Delta.
    """

    grams: List[Array]
    dt: float
    operators: Array | None = None
    normalise: bool = False

    def cost_upper(self, x) -> float:
        """Outward upper bound on the static cost for stored binary64 inputs.

        Requires a joint or angular gauge with the original Hermitian operators.
        Assumes IEEE nearest rounding and gradual underflow. A certificate also
        needs a lower bound on the budget in matching units.
        """
        a = self.operators
        if a is None:
            raise ValueError("original operators required for an enclosure")
        if np.iscomplexobj(x):
            raise ValueError("expected real displacements")
        x = np.asarray(x, dtype=float)
        if (
            x.shape != (len(a),)
            or not np.isfinite(x).all()
            or not np.isfinite(self.dt)
            or self.dt < 0
        ):
            raise ValueError("expected finite offsets and nonnegative finite duration")
        if not np.array_equal(a, a.conj().swapaxes(-2, -1)) or not np.isfinite(a).all():
            raise ValueError("expected finite Hermitian binary64 operators")
        if not self.dt or not x.any():
            return 0.0

        def up(v):
            return np.nextafter(v, np.inf)

        total = 0.0
        n = a.shape[-1]
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for row in a.swapaxes(0, 1):
                squares = 0.0
                for part in (row.real, row.imag):
                    lo = hi = np.zeros((n, n))
                    for weight, matrix in zip(x, part, strict=True):
                        term = weight * matrix
                        lo = -up(-lo + up(-term))
                        hi = up(hi + up(term))
                    # Any scalar shift upper-bounds the centred Frobenius
                    # norm. Its rounding therefore needs no extra allowance.
                    shift = np.eye(n) * (np.trace(hi) / n)
                    size = up(np.maximum(hi - shift, shift - lo))
                    for v in up(size * size).flat:
                        squares = up(squares + v)
                if self.normalise:
                    squares = up(squares / n)
                total = up(total + up(np.sqrt(squares)))
            return float(up(np.float64(self.dt) * total))

    def C(self, x) -> float:
        """Gauge value C(x) for a displacement ``x`` of shape (p,)."""
        if np.iscomplexobj(x) or not np.isfinite(self.dt) or self.dt < 0:
            raise ValueError("expected real offsets and nonnegative finite duration")
        x = np.asarray(x, dtype=float)
        if x.shape != (len(self.grams[0]),) or not np.isfinite(x).all():
            raise ValueError("one finite displacement per structure required")
        if not x.any():
            return 0.0
        total = 0.0
        for k, G in enumerate(self.grams):
            square = x @ G @ x
            scale = abs(x) @ abs(G) @ abs(x)
            if not np.isfinite(scale) or not np.isfinite(square):
                raise ArithmeticError("Gram cost is not representable")
            if square <= 1e-10 * scale:
                if self.operators is None:
                    raise ArithmeticError(
                        "unresolved Gram cancellation requires original operators"
                    )
                row = self.operators[:, k]
                # Prove cancellation from the inputs before rounding products.
                if len(x) == 2 and x[0] == -x[1] and np.array_equal(row[0], row[1]):
                    continue
                combined = sum(w * h for w, h in zip(x, row, strict=True))
                value = vector_norm(traceless(combined).ravel())
                if self.normalise:
                    value /= sqrt(combined.shape[0])
                if value == 0 and any(
                    w and np.any(traceless(h)) for w, h in zip(x, row, strict=True)
                ):
                    return self.cost_upper(x)
                total += value
            else:
                total += np.sqrt(square)
        value = self.dt * float(total)
        if not isfinite(value) or (value == 0 and total and self.dt):
            raise ArithmeticError("directional cost is not representable")
        return value

    def C_box(self, m) -> float:
        """Upper bound on ``max C(x)`` over the box ``|x_j| <= m_j``.

        Each interval term maximised independently over the ``2^p`` sign
        vertices: an upper bound, attained when one vertex is worst on
        every interval.
        """
        m = np.asarray(m, dtype=float)
        p = m.size
        signs = np.array(
            [[1 if (v >> j) & 1 else -1 for j in range(p)] for v in range(2**p)],
            dtype=float,
        )
        z = signs * m
        total = 0.0
        for G in self.grams:
            total += float(np.sqrt(max(0.0, np.max(np.einsum("vi,ij,vj->v", z, G, z)))))
        return self.dt * total

    def radius(self, d, budget: float) -> float:
        """Radius ``budget / C(d)`` along direction ``d`` (``inf`` if ``C(d) = 0``)."""
        return margin_from(budget, self.C(d))

    def alpha_cs(self) -> float:
        """Upper bound ``sqrt(t_f lambda_max(Delta sum_k G^(k)))`` on
        ``max_{|d|_2 = 1} C(d)``.

        From Cauchy-Schwarz over intervals; possibly conservative.
        """
        Gsum = self.dt * np.sum(self.grams, axis=0)
        tf = self.dt * len(self.grams)
        lam = float(np.max(np.linalg.eigvalsh((Gsum + Gsum.T) / 2)))
        return float(np.sqrt(max(0.0, tf * lam)))

    def inradius(self, budget: float) -> float:
        """Certified Euclidean inradius ``budget / alpha_cs()`` of
        ``C(x) <= budget``."""
        return margin_from(budget, self.alpha_cs())


def quadratic_radius(a, b, budget):
    """Largest radius with ``a*r + b*r**2 <= budget`` for nonnegative finite inputs.

    ``inf`` when both coefficients vanish. Peer of MATLAB
    ``qrobustness.lengthspace.quadratic_radius``.
    """
    if not all(isfinite(x) and x >= 0 for x in (a, b, budget)):
        raise ValueError("coefficients and budget must be finite and nonnegative")
    if b == 0:
        return budget / a if a > 0 else inf
    if budget == 0:
        return 0.0
    half = a / 2
    root = hypot(half, sqrt(b) * sqrt(budget))
    if root == 0:
        # An underflowed product does not imply a vanishing coefficient.
        return sqrt(budget) / sqrt(b)
    return (budget / (1 + half / root)) / root


def static_chord_coefficients(generators, durations):
    """Return the path coefficient and the linear and quadratic chord terms.

    Each matrix is the Hermitian interaction-picture generator for unit
    displacement on one interval, and must be constant there (idle, or
    nominal Hamiltonian commuting with the structure). A generator that
    varies within an interval has uncounted within-interval commutators.
    Refine the intervals, or use scripts/xqrm_enclosures.py. Floating
    point. Peer of MATLAB
    ``qrobustness.lengthspace.static_chord_coefficients``.
    """
    if len(generators) != len(durations) or not len(generators):
        raise ValueError("supply one duration per generator")
    matrices = np.asarray(generators, dtype=complex)
    dt = np.asarray(durations, dtype=float)
    if (
        matrices.ndim != 3
        or matrices.shape[1] != matrices.shape[2]
        or matrices.shape[1] == 0
        or dt.shape != (len(generators),)
        or not np.isfinite(matrices).all()
        or not np.isfinite(dt).all()
        or np.any(dt < 0)
        or not np.array_equal(matrices, matrices.conj().swapaxes(1, 2))
    ):
        raise ValueError("require finite Hermitian matrices and nonnegative durations")
    normaliser = sqrt(matrices.shape[1])
    primitive = np.zeros_like(matrices[0])
    path = remainder = 0.0
    for generator, duration in zip(matrices, dt, strict=True):
        step = duration * traceless(generator)
        path += np.linalg.norm(step, "fro") / normaliser
        remainder += np.linalg.norm(primitive @ step - step @ primitive, "fro")
        primitive += step
    return (
        path,
        np.linalg.norm(primitive, "fro") / normaliser,
        remainder / (2 * normaliser),
    )


def _durations(dt, tau: int) -> Array:
    """Per-interval durations from a scalar or a sequence, checked."""
    dts = np.broadcast_to(np.asarray(dt, dtype=float), (tau,)).copy()
    if not np.all(np.isfinite(dts)) or np.any(dts < 0):
        raise ValueError("durations must be finite and nonnegative")
    return dts


def _unit_intervals(H_list, Hhat_lists, dt, widths=None):
    """Use each interval's fractional time as its integration variable."""
    tau = len(H_list)
    if not tau or not Hhat_lists or any(len(row) != tau for row in Hhat_lists):
        raise ValueError("require structures on every nominal interval")
    dts = _durations(dt, tau)

    def scale(h, matrix):
        matrix = np.asarray(matrix, dtype=complex)
        step = h * matrix
        if not np.all(np.isfinite(step)):
            raise ArithmeticError("duration-scaled Hamiltonian is not representable")
        if h and np.any((step == 0) & (matrix != 0)):
            raise ArithmeticError("duration-scaled Hamiltonian underflow")
        return step

    def row(matrices):
        return [scale(h, matrix) for h, matrix in zip(dts, matrices, strict=True)]

    structures = [row(matrices) for matrices in Hhat_lists]
    if widths is not None:
        structures = [
            [scale(width, matrix) for matrix in matrices]
            for width, matrices in zip(widths, structures, strict=True)
        ]
    return row(H_list), structures


def _frobenius(matrix):
    return float(vector_norm(np.ravel(matrix)))


def _phase_integral(omega: Array, t1: float, t2: float) -> Array:
    """Entrywise ``int_t1^t2 exp(1j omega t) dt``, without cancellation."""
    half = 0.5 * omega * (t2 - t1)
    zero = half == 0.0
    sinc = np.where(zero, 1.0, np.sin(half) / np.where(zero, 1.0, half))
    return (t2 - t1) * np.exp(0.5j * omega * (t1 + t2)) * sinc


def _frame(W: Array, M: Array) -> Array:
    """``W' M W``: an eigenbasis matrix returned to the input frame."""
    return W.conj().T @ M @ W


def interaction_pieces(H_list: HList, Hhat_lists: Sequence[HList], dt, q: int):
    """Interaction-picture structures on ``q`` equal pieces of each interval.

    ``U_0`` nominal, ``Hbar_j`` centred:
    ``G_j(t) = U_0(t)' Hbar_j^(k) U_0(t)`` varies in an interval unless
    the structure commutes with the nominal Hamiltonian. Each piece:
    length ``h``, midpoints ``G_j(t_m)``, exact integrals of ``G_j`` over
    the first half and the whole piece; per structure ``||G_j||_F``,
    ``||G_j||_2``, ``||G_j'||_F = ||[H_0^(k), H_j^(k)]||_F``.

    Parameters
    ----------
    H_list : list of tau ndarrays, shape (N, N)
        Nominal interval Hamiltonians.
    Hhat_lists : sequence of p lists of tau ndarrays, shape (N, N)
        Per-structure, per-interval structures.
    dt : float or sequence of tau floats
        Interval durations.
    q : int
        Pieces per interval.

    Returns
    -------
    list of dict
        One entry per piece, in time order. Keys: ``h``, ``mid``,
        ``half``, ``whole`` (arrays of shape (p, N, N)); ``fro``,
        ``spec`` and ``deriv`` (arrays of shape (p,)); and ``interval``.
    """
    if not isinstance(q, (int, np.integer)) or q < 1:
        raise ValueError(f"q must be a positive integer, got {q!r}")
    tau = len(H_list)
    if tau == 0 or any(len(lst) != tau for lst in Hhat_lists) or not Hhat_lists:
        raise ValueError("require structures on every nominal interval")
    dts = _durations(dt, tau)
    N = np.asarray(H_list[0]).shape[0]
    U = np.eye(N, dtype=complex)
    pieces = []
    for k, H in enumerate(H_list):
        H = np.asarray(H, dtype=complex)
        lam, V = segment_eig(H)
        omega = lam[:, None] - lam[None, :]
        bars = [traceless(np.asarray(lst[k], dtype=complex)) for lst in Hhat_lists]
        X = np.array([V.conj().T @ B @ V for B in bars])
        fro = np.array([_frobenius(B) for B in bars])
        spec = np.array([np.linalg.norm(B, 2) if B.size else 0.0 for B in bars])
        deriv = np.array(
            [
                _frobenius(H @ np.asarray(lst[k]) - np.asarray(lst[k]) @ H)
                for lst in Hhat_lists
            ]
        )
        W = V.conj().T @ U  # rows in the eigenbasis of H, columns in the input
        h = dts[k] / q

        for i in range(q):
            t1, tm, t2 = i * h, (i + 0.5) * h, (i + 1) * h
            phase_mid = np.exp(1j * omega * tm)
            half = _phase_integral(omega, t1, tm)
            whole = _phase_integral(omega, t1, t2)
            pieces.append(
                {
                    "interval": k,
                    "h": h,
                    "mid": np.array([_frame(W, x * phase_mid) for x in X]),
                    "half": np.array([_frame(W, x * half) for x in X]),
                    "whole": np.array([_frame(W, x * whole) for x in X]),
                    "fro": fro,
                    "spec": spec,
                    "deriv": deriv,
                }
            )
        U = segment_propagator(lam, V, dts[k]) @ U
    return pieces


@dataclass
class ChordCoefficients:
    """Coefficients of the sensitivity-aware bound along a static ray.

    For a displacement ``x = r d`` the Choi angle obeys
    ``theta(U_0, U_x) <= min(path r, a r + b r^2)``. ``correction`` is the
    part of ``b`` added to bound the time integral between quadrature
    nodes; it vanishes when each structure commutes with the nominal.
    """

    path: float
    a: float
    b: float
    correction: float

    def radius(self, budget: float) -> float:
        """Largest certified ``r``: the larger of the path and chord radii."""
        if budget <= 0:
            return 0.0
        return max(
            margin_from(budget, self.path), quadratic_radius(self.a, self.b, budget)
        )


def chord_ray_coefficients(
    H_list: HList, Hhat_lists: Sequence[HList], dt, d, q: int = 8
) -> ChordCoefficients:
    """Sensitivity-aware coefficients for a piecewise-constant nominal.

    ``Omega(t) = int_0^t G_d``, ``G_d = sum_j d_j G_j``. ``a`` is
    ``||Omega(T)||_F / sqrt(N)`` from exact piece integrals. ``b`` bounds
    ``int_0^T ||[Omega(t), G_d(t)]||_F dt / (2 sqrt(N))`` by the midpoint
    value on each piece of length ``h`` plus ``l h^2 / 4``,
    ``l = 2 (||Omega(t_m)||_F + h ||G_d||_F / 2) ||G_d'||_F`` bounding
    the integrand slope. ``path`` is ``C^stat_FS(d)``. Floating point;
    quadrature remainder bounded, not estimated.

    Parameters
    ----------
    H_list : list of tau ndarrays, shape (N, N)
        Nominal interval Hamiltonians at the centre of the ray.
    Hhat_lists : sequence of p lists of tau ndarrays, shape (N, N)
        Per-structure, per-interval structures.
    dt : float or sequence of tau floats
        Interval durations.
    d : array_like, shape (p,)
        Ray direction.
    q : int
        Pieces per interval for the commutator integral.

    Returns
    -------
    ChordCoefficients
    """
    d = np.asarray(d, dtype=float).ravel()
    if d.shape != (len(Hhat_lists),) or not np.all(np.isfinite(d)):
        raise ValueError("d must have one finite entry per structure")
    H_list, Hhat_lists = _unit_intervals(H_list, Hhat_lists, dt)
    combined = [
        sum(
            dj * np.asarray(lst[k], dtype=complex)
            for dj, lst in zip(d, Hhat_lists, strict=True)
        )
        for k in range(len(H_list))
    ]
    pieces = interaction_pieces(H_list, [combined], 1.0, q)
    N = np.asarray(H_list[0]).shape[0]
    scale = np.sqrt(N)
    omega = np.zeros((N, N), dtype=complex)
    path = remainder = correction = 0.0
    for piece in pieces:
        h = piece["h"]
        mid, g, c = piece["mid"][0], piece["fro"][0], piece["deriv"][0]
        at_mid = omega + piece["half"][0]
        value = _frobenius(at_mid @ mid - mid @ at_mid)
        slope = 2.0 * (_frobenius(at_mid) + 0.5 * h * g) * c
        remainder += h * value + slope * h * h / 4.0
        correction += slope * h * h / 4.0
        path += h * g
        omega = omega + piece["whole"][0]
    a = _frobenius(omega)
    if not np.all(np.isfinite([a, path, remainder, correction])):
        raise ArithmeticError("chord coefficients are not representable")
    return ChordCoefficients(
        path=float(path / scale),
        a=float(a / scale),
        b=float(remainder / (2.0 * scale)),
        correction=float(correction / (2.0 * scale)),
    )

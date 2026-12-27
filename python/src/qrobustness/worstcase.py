# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Certificates for the worst case over input states.

The other modules bound the trace amplitude ``F = |Tr(Uf' U)| / N``, an
average over inputs. This module bounds
``F_wc = min_psi |<psi| Uf' U |psi>|`` over unit inputs, and
``theta_wc = arccos F_wc``. For channels, the worst-case channel fidelity is

    F_wcch(Phi) = min_psi <psi| (Uf (x) I)'
        (Phi (x) id)(|psi><psi|) (Uf (x) I) |psi>

over pure states of system and ancilla, threshold ``F_T^2`` (process
fidelity). For a unitary channel, ``F_wcch = F_wc^2``. Theorem 2:
``F_wcch(Phi_delta) >= F_wcch(Phi_0) - (1/2) ||Phi_delta - Phi_0||_dia``,
so the diamond gauge and process-fidelity rate Lipschitz constant apply
unchanged. Speed of ``theta_wc`` along a path is the half spread
``||H||_c = (lambda_max - lambda_min) / 2`` of its generator, in place
of average-case ``||Hbar||_F / sqrt(N)``.

Amplitude and angle; :class:`WorstCaseGauge` with box, separable and
Lipschitz forms; single-structure trajectory radius. Sensitivity-aware
bound on a static ray and a trajectory box; continuation radius at each
centre; diamond gauge. ``F_wcch``: unitary-channel value, continuation
lower bound from a unitary nominal, one-step rate radius, floating
witness search (upper bound), continuation radius. Half diamond
distance ``e`` and its budget against ``sqrt(1 - F_T^2)`` remain but
are deprecated: that threshold is not ``F_T^2`` on ``F_wcch``. Floating
point.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from math import inf, pi
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import schur

from .core import Array, HList, MarginResult, iterative_margin, traceless
from .lengthspace import (
    ChordCoefficients,
    _durations,
    _frobenius,
    _unit_intervals,
    angle_budget,
    interaction_pieces,
    margin_from,
    quadratic_radius,
)
from .lindblad import (
    VerificationFailure,
    choi_matrix,
    diamond_norm_free,
    hamiltonian_dnorm,
    hamiltonian_part,
    unitary_superop,
)

__all__ = [
    "UNITARY_TOL",
    "worst_case_amplitude",
    "worst_case_angle",
    "WorstCaseGauge",
    "worst_case_gauge",
    "WorstCaseMargin",
    "worst_case_fs_margin",
    "worst_case_ray_coefficients",
    "WorstCaseBox",
    "worst_case_box",
    "worst_case_radius_fn",
    "worst_case_channel_error",
    "worst_case_channel_budget",
    "worst_case_diamond_gauge",
    "worst_case_open_margin",
    "worst_case_channel_fidelity",
    "worst_case_channel_value",
    "WorstCaseWitness",
    "worst_case_channel_witness",
    "worst_case_channel_lower",
    "worst_case_rate_radius",
    "worst_case_channel_radius_fn",
]

#: Largest ``||W' W - I||_F / sqrt(N)`` accepted for ``W = Uf' U``.
UNITARY_TOL = 1e-8


def _half_spread(H: Array) -> float:
    """``||H||_c = (lambda_max - lambda_min) / 2`` of the Hermitian part of ``H``."""
    H = np.asarray(H, dtype=complex)
    if H.size == 0:
        return 0.0
    w = np.linalg.eigvalsh(0.5 * (H + H.conj().T))
    return float(0.5 * (w[-1] - w[0]))


def _spectral(H: Array) -> float:
    """Spectral norm ``||H||_2`` (0 for an empty matrix)."""
    H = np.asarray(H)
    return float(np.linalg.norm(H, 2)) if H.size else 0.0


def _signs(p: int) -> Array:
    """The ``2^p`` sign vertices, in the order used by the path gauges."""
    return np.array(
        [[1 if (v >> j) & 1 else -1 for j in range(p)] for v in range(2**p)],
        dtype=float,
    )


def _half_arc(U: Array, Uf: Array) -> float:
    """Half the shortest arc holding the spectrum of ``Uf' U``, or ``pi/2``."""
    U = np.asarray(U, dtype=complex)
    Uf = np.asarray(Uf, dtype=complex)
    if U.ndim != 2 or U.shape[0] != U.shape[1] or U.shape != Uf.shape or U.size == 0:
        raise ValueError("U and Uf must be nonempty square matrices of the same size")
    if not (np.all(np.isfinite(U)) and np.all(np.isfinite(Uf))):
        raise ValueError("U and Uf must be finite")
    W = Uf.conj().T @ U
    N = W.shape[0]
    defect = _frobenius(W.conj().T @ W - np.eye(N)) / np.sqrt(N)
    if not defect <= UNITARY_TOL:
        raise ValueError("U and Uf must be unitary")
    # Schur form: W is normal up to rounding, so the diagonal holds its
    # eigenvalues. The angle projects each onto the unit circle.
    T = schur(W, output="complex")[0]
    angles = np.sort(np.angle(np.diag(T)))
    gap = 2.0 * pi - (angles[-1] - angles[0])
    if N > 1:
        gap = max(gap, float(np.max(np.diff(angles))))
    if gap <= pi:
        return pi / 2
    return 0.5 * (2.0 * pi - gap)


def worst_case_amplitude(U: Array, Uf: Array) -> float:
    """Worst-case amplitude ``F_wc = min_psi |<psi| Uf' U |psi>|`` over unit states.

    Numerical range of unitary ``W = Uf' U`` is the hull of its
    eigenvalues. Arc length ``L < pi``: distance from 0 to the hull is
    ``cos(L / 2)``. Otherwise 0 is in the hull and ``F_wc = 0``.
    Single-qubit ``W`` in SU(2) with trace ``2 cos(phi)``:
    ``F_wc = |cos(phi)|``.

    Parameters
    ----------
    U, Uf : ndarray, shape (N, N)
        Achieved and target unitaries; ``||W' W - I||_F / sqrt(N)`` must not
        exceed :data:`UNITARY_TOL`.

    Returns
    -------
    float
        ``F_wc`` in ``[0, 1]``, invariant under a global phase of either
        argument.
    """
    half = _half_arc(U, Uf)
    return 0.0 if half >= pi / 2 else float(np.cos(half))


def worst_case_angle(U: Array, Uf: Array) -> float:
    """Worst-case angle ``theta_wc = arccos F_wc``, computed from the arc directly.

    Half the shortest arc holding the spectrum of ``Uf' U`` (``pi/2`` when 0
    is in the numerical range); see :func:`worst_case_amplitude`.
    """
    return float(_half_arc(U, Uf))


def _check_structures(Hhat_lists: Sequence[HList]) -> Tuple[int, int, int]:
    """Return ``(p, tau, N)`` for p lists of tau square matrices."""
    p = len(Hhat_lists)
    if p == 0:
        raise ValueError("require at least one structure")
    tau = len(Hhat_lists[0])
    if tau == 0 or any(len(row) != tau for row in Hhat_lists):
        raise ValueError("require structures on every interval")
    N = np.asarray(Hhat_lists[0][0]).shape[0]
    return p, tau, N


@dataclass
class WorstCaseGauge:
    """Worst-case path gauge ``C_wc(x) = sum_k dt_k ||sum_j x_j H_j^(k)||_c``.

    ``C_wc`` is a convex seminorm without a Gram form. Trajectory
    ``x(t)`` from centre worst-case amplitude ``F_nu`` keeps
    ``F_wc >= F_T`` while ``C_wc`` of the displacement stays within
    ``arccos F_T - arccos F_nu``.

    Attributes
    ----------
    structures : ndarray, shape (tau, p, N, N)
        Traceless structures ``Hbar_j^(k)``.
    dts : ndarray, shape (tau,)
        Interval durations.
    """

    structures: Array
    dts: Array

    def _weights(self, x) -> Array:
        x = np.asarray(x, dtype=float).ravel()
        if x.shape != (self.structures.shape[1],) or not np.all(np.isfinite(x)):
            raise ValueError("give one finite entry per structure")
        return x

    def _widths(self, m) -> Array:
        m = self._weights(m)
        if np.any(m < 0):
            raise ValueError("box half-widths must be nonnegative")
        return m

    def C(self, x) -> float:
        """Gauge value ``C_wc(x)``."""
        x = self._weights(x)
        return float(
            sum(
                dt * _half_spread(np.einsum("j,jab->ab", x, row))
                for dt, row in zip(self.dts, self.structures, strict=True)
            )
        )

    def C_box(self, m) -> float:
        """Supremum of ``int ||sum_j delta_j(t) H_j||_c dt`` over ``|delta_j| <= m_j``.

        The half spread is convex, so each interval term is maximised at
        one of the ``2^p`` sign vertices. Measurable trajectories may
        switch vertex between intervals, so the sum over intervals is
        exact for them.
        """
        m = self._widths(m)
        vertices = _signs(m.size) * m
        return float(
            sum(
                dt * max(_half_spread(np.einsum("j,jab->ab", v, row)) for v in vertices)
                for dt, row in zip(self.dts, self.structures, strict=True)
            )
        )

    def separable(self, m) -> float:
        """Separable bound ``sum_j m_j sum_k dt_k ||H_j^(k)||_c`` on :meth:`C_box`."""
        m = self._widths(m)
        return float(np.dot(m, self._speeds()))

    def _speeds(self) -> Array:
        """Per-structure speeds ``sum_k dt_k ||H_j^(k)||_c``."""
        return np.array(
            [
                sum(
                    dt * _half_spread(row[j])
                    for dt, row in zip(self.dts, self.structures, strict=True)
                )
                for j in range(self.structures.shape[1])
            ]
        )

    @staticmethod
    def budget(F_nu: float, FT: float) -> float:
        """Angle budget ``arccos F_T - arccos F_nu`` on worst-case amplitudes."""
        return angle_budget(F_nu, FT)

    def contains(self, x, F_nu: float, FT: float) -> bool:
        """True if displacement ``x`` satisfies ``C_wc(x) <= budget(F_nu, FT)``."""
        return self.C(x) <= self.budget(F_nu, FT)

    def boundary_radius(self, d, F_nu: float, FT: float) -> float:
        """Certified radius ``budget / C_wc(d)`` along ``d`` (``inf`` if zero)."""
        return margin_from(self.budget(F_nu, FT), self.C(d))

    def alpha(self) -> float:
        """Upper bound on ``max_{|x|_2 = 1} C_wc(x)``.

        The smaller of two bounds. One is the Gram bound
        ``sqrt(t_f lambda_max(sum_k dt_k P^(k)) / 2)``. It follows from
        ``||X||_c <= ||Xbar||_F / sqrt(2)`` and Cauchy-Schwarz over
        intervals, with ``P^(k)`` the traceless Gram matrices. The other
        is the separable bound ``|s|_2`` with
        ``s_j = sum_k dt_k ||H_j^(k)||_c``.
        """
        rows = self.structures
        p = rows.shape[1]
        P = np.zeros((p, p))
        for dt, row in zip(self.dts, rows, strict=True):
            flat = row.reshape(p, -1)
            P += dt * np.real(flat.conj() @ flat.T)
        tf = float(np.sum(self.dts))
        lam = float(np.max(np.linalg.eigvalsh(0.5 * (P + P.T))))
        gram = float(np.sqrt(max(0.0, tf * lam) / 2.0))
        return min(gram, float(np.linalg.norm(self._speeds())))

    def inradius(self, F_nu: float, FT: float) -> float:
        """Certified Euclidean inradius ``budget / alpha()`` of the region."""
        return margin_from(self.budget(F_nu, FT), self.alpha())

    def L_dir(self, d, FT: float) -> float:
        """Directional Lipschitz constant ``sqrt(1 - F_T^2) C_wc(d)`` of ``F_wc``.

        Valid on the safe set ``F_wc >= F_T``, where ``sin(theta_wc)`` is
        at most ``sqrt(1 - F_T^2)``.
        """
        if not 0.0 < FT < 1.0:
            raise ValueError("FT must satisfy 0 < FT < 1")
        return float(np.sqrt(1.0 - FT * FT) * self.C(d))

    def lipschitz_radius(self, d, F_nu: float, FT: float) -> float:
        """Radius ``(F_nu - F_T) / L_dir(d)`` of the weaker Lipschitz form."""
        return margin_from(F_nu - FT, self.L_dir(d, FT))


def worst_case_gauge(Hhat_lists: Sequence[HList], dt) -> WorstCaseGauge:
    """Build the worst-case path gauge.

    Parameters
    ----------
    Hhat_lists : sequence of p lists of tau ndarrays, shape (N, N)
        Per-structure, per-interval Hermitian structures. The trace part
        is removed (it changes no half spread).
    dt : float or sequence of tau floats
        Interval durations.

    Returns
    -------
    WorstCaseGauge
    """
    p, tau, N = _check_structures(Hhat_lists)
    dts = _durations(dt, tau)
    rows = np.array(
        [
            [traceless(np.asarray(Hhat_lists[j][k])) for j in range(p)]
            for k in range(tau)
        ],
        dtype=complex,
    ).reshape(tau, p, N, N)
    return WorstCaseGauge(structures=rows, dts=dts)


@dataclass
class WorstCaseMargin:
    """Worst-case trajectory radius for one structure.

    Every measurable trajectory with ``||delta||_inf <= r`` keeps
    ``F_wc >= F_T``.

    Attributes
    ----------
    r : float
        ``(arccos F_T - theta_0) / speed`` (``inf`` if the speed is 0).
    speed : float
        ``sum_k dt_k ||Hhat^(k)||_c``.
    theta_0, theta_T : float
        ``arccos F0`` and ``arccos F_T``.
    F0 : float
        Nominal worst-case amplitude.
    """

    r: float
    speed: float
    theta_0: float
    theta_T: float
    F0: float


def worst_case_fs_margin(Hhat_list: HList, dt, F0: float, FT: float) -> WorstCaseMargin:
    """Worst-case radius ``(arccos F_T - arccos F0) / sum_k dt_k ||Hhat^(k)||_c``.

    Parameters
    ----------
    Hhat_list : list of tau ndarrays, shape (N, N)
        Structure on each interval.
    dt : float or sequence of tau floats
        Interval durations.
    F0 :
        Nominal worst-case amplitude, ``FT < F0 <= 1``.
    FT :
        Threshold on the worst-case amplitude, ``0 < FT <= 1``.

    Returns
    -------
    WorstCaseMargin
    """
    if not (0.0 < FT <= 1.0) or not (0.0 < F0 <= 1.0):
        raise ValueError("Require 0 < FT, F0 <= 1")
    if not (F0 > FT):
        raise ValueError("Require F0 > FT")
    gauge = worst_case_gauge([Hhat_list], dt)
    speed = float(gauge._speeds()[0])
    theta_T = float(np.arccos(FT))
    theta_0 = float(np.arccos(min(F0, 1.0)))
    return WorstCaseMargin(
        r=margin_from(theta_T - theta_0, speed),
        speed=speed,
        theta_0=theta_0,
        theta_T=theta_T,
        F0=float(F0),
    )


def _spectral_derivs(H_list, Hhat_lists) -> Array:
    """``||[H_0^(k), H_j^(k)]||_2`` per interval and structure, shape (tau, p)."""
    out = np.empty((len(H_list), len(Hhat_lists)))
    for k, H in enumerate(H_list):
        H = np.asarray(H, dtype=complex)
        for j, row in enumerate(Hhat_lists):
            S = np.asarray(row[k], dtype=complex)
            out[k, j] = _spectral(H @ S - S @ H)
    return out


def worst_case_ray_coefficients(
    H_list: HList, Hhat_lists: Sequence[HList], dt, d, q: int = 8
) -> ChordCoefficients:
    """Sensitivity-aware worst-case coefficients along a static ray.

    For ``x = r d``, ``theta_wc(U_0, U_x) <= min(path r, a r + b r^2)``,
    hence ``theta_wc(U_f, U_x) <= theta_wc(U_f, U_0) + min(...)``.
    ``G_d = sum_j d_j G_j``, ``Omega(t) = int_0^t G_d``:
    ``a = ||Omega(T)||_c`` from exact piece integrals. ``b`` bounds
    ``(1/2) int_0^T ||[Omega(t), G_d(t)]||_2 dt`` by the midpoint value
    on each piece of length ``h`` plus ``l h^2 / 4``,
    ``l = 2 (||Omega(t_m)||_2 + h ||G_d||_2 / 2) ||G_d'||_2``,
    ``||G_d'||_2 = ||[H_0^(k), H_d^(k)]||_2``. ``path = C_wc(d)``.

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
        ``radius(budget)`` is the larger of the path and quadratic radii
        for a worst-case budget ``arccos F_T - arccos F_wc(U_0)``.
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
    derivs = _spectral_derivs(H_list, [combined])[:, 0]
    N = np.asarray(H_list[0]).shape[0]
    omega = np.zeros((N, N), dtype=complex)
    remainder = correction = 0.0
    for piece in pieces:
        h = piece["h"]
        mid, g = piece["mid"][0], piece["spec"][0]
        at_mid = omega + piece["half"][0]
        value = _spectral(at_mid @ mid - mid @ at_mid)
        slope = 2.0 * (_spectral(at_mid) + 0.5 * h * g) * derivs[piece["interval"]]
        remainder += h * value + slope * h * h / 4.0
        correction += slope * h * h / 4.0
        omega = omega + piece["whole"][0]
    path = float(sum(_half_spread(H) for H in combined))
    a = _half_spread(omega)
    if not np.all(np.isfinite([a, path, remainder, correction])):
        raise ArithmeticError("worst-case chord coefficients are not representable")
    return ChordCoefficients(
        path=path,
        a=float(a),
        b=float(remainder / 2.0),
        correction=float(correction / 2.0),
    )


@dataclass
class WorstCaseBox:
    """Worst-case sensitivity-aware bound for a box of measurable trajectories.

    Every ``|delta_j(t)| <= m_j`` has
    ``theta_wc(U_0, U_delta) <= min(path, A + B)``. ``A`` is the smaller
    of two upper bounds on ``A_wc = sup ||int sum_j delta_j G_j||_c``:
    ``A_sep = sum_j m_j int ||G_j||_c`` and ``A_gram``, the Gram bound of
    :func:`qrobustness.timevarying.chord_box` with ``sqrt(2)`` in place
    of ``sqrt(N)`` (``||X||_c <= ||Xbar||_F / sqrt(2)``). ``B`` bounds
    ``(1/2) int_0^T int_0^t sum_jk m_j m_k ||[G_j(s), G_k(t)]||_2 ds dt``.
    ``path`` is :meth:`WorstCaseGauge.C_box`. Scale box by ``r``: ``A``
    and ``path`` scale by ``r``, ``B`` by ``r^2``. Unavailable quadratic
    bound: ``B = inf``, path radius still available.
    """

    m: Array
    A_sep: float
    A_gram: float
    A: float
    B: float
    path: float

    def bound(self) -> float:
        """Upper bound on the worst-case angle over the box."""
        return min(self.path, self.A + self.B)

    def radius(self, budget: float) -> float:
        """Largest certified factor ``r`` for the scaled box ``r m``."""
        if budget <= 0:
            return 0.0
        path_radius = margin_from(budget, self.path)
        if not np.isfinite(self.B):
            return path_radius
        return max(path_radius, quadratic_radius(self.A, self.B, budget))


def worst_case_box(
    H_list: HList, Hhat_lists: Sequence[HList], dt, m, q: int = 8
) -> WorstCaseBox:
    """Worst-case sensitivity-aware certificate for the box ``|delta_j| <= m_j``.

    Each interval is split into ``q`` pieces. Double integrals are
    bounded by midpoint values on square cells (triangles within a piece)
    plus slope terms. The Gram form uses
    ``||G_j'||_F = ||[H_0, H_j]||_F`` and ``||G_j||_F`` as in
    :func:`qrobustness.timevarying.chord_box`. The commutator form uses
    ``||G_j'||_2 = ||[H_0, H_j]||_2`` and ``||G_k||_2``.

    Parameters
    ----------
    H_list : list of tau ndarrays, shape (N, N)
        Nominal interval Hamiltonians.
    Hhat_lists : sequence of p lists of tau ndarrays, shape (N, N)
        Per-structure, per-interval structures.
    dt : float or sequence of tau floats
        Interval durations.
    m : array_like, shape (p,)
        Box half-widths.
    q : int
        Pieces per interval.

    Returns
    -------
    WorstCaseBox
    """
    m = np.asarray(m, dtype=float).ravel()
    p = len(Hhat_lists)
    if m.shape != (p,) or not np.all(np.isfinite(m)) or np.any(m < 0):
        raise ValueError("m must have one finite nonnegative entry per structure")
    H_list, Hhat_lists = _unit_intervals(H_list, Hhat_lists, dt, widths=m)
    pieces = interaction_pieces(H_list, Hhat_lists, 1.0, q)
    N = np.asarray(H_list[0]).shape[0]
    h = np.array([pc["h"] for pc in pieces])
    x = np.array([pc["mid"] for pc in pieces])  # (P, p, N, N)
    g = np.array([pc["fro"] for pc in pieces])
    s = np.array([pc["spec"] for pc in pieces])
    c_fro = np.array([pc["deriv"] for pc in pieces])
    spec_derivs = _spectral_derivs(H_list, Hhat_lists)
    c = np.array([spec_derivs[pc["interval"]] for pc in pieces])
    n_p = len(pieces)

    # Path gauge and separable bound, both exact for measurable trajectories.
    signs = _signs(p)
    path = A_sep = 0.0
    for row in zip(*Hhat_lists, strict=True):
        centred = np.array([traceless(matrix) for matrix in row])
        path += max(_half_spread(np.einsum("j,jab->ab", v, centred)) for v in signs)
        A_sep += sum(_half_spread(matrix) for matrix in centred)

    # Gram bound, as in chord_box with sqrt(2) in place of sqrt(N).
    weight = np.repeat(h, p)
    flat = x.reshape(n_p * p, -1)
    slope = (c_fro * h[:, None] ** 2).reshape(-1)
    norms = (g * h[:, None]).reshape(-1)
    weighted = flat * weight[:, None]
    gram_scale = float(np.max(np.abs(weighted), initial=0.0))
    gram_main = 0.0
    if gram_scale > 0.0 and np.isfinite(gram_scale):
        weighted = weighted / gram_scale
        for start in range(0, len(weighted), 512):
            block = np.real(weighted[start : start + 512].conj() @ weighted.T)
            gram_main += float(np.sum(np.abs(block)))
    main_root = gram_scale * (np.sqrt(gram_main) / np.sqrt(2.0))
    corr_root = np.sqrt(np.sum(slope)) * (np.sqrt(np.sum(norms)) / 2.0)
    A_gram = float(np.hypot(main_root, corr_root))
    if not np.isfinite(A_gram) or (gram_scale == 0.0 and path > 0.0):
        A_gram = path

    # Commutator remainder with spectral norms: square cells across pieces,
    # triangles within a piece.
    comm_scale = max(float(np.max(s)), float(np.max(c)), np.finfo(float).tiny)
    x = x / comm_scale
    c, s = c / comm_scale, s / comm_scale
    alpha = np.sum(c * h[:, None] ** 2, axis=1)
    beta = np.sum(s * h[:, None], axis=1)
    later_alpha = np.cumsum(alpha[::-1])[::-1]
    later_beta = np.cumsum(beta[::-1])[::-1]
    cross = 0.0
    for P in range(n_p - 1):
        cross += 0.5 * (alpha[P] * later_beta[P + 1] + beta[P] * later_alpha[P + 1])
        rest = x[P + 1 :].reshape(-1, N, N)
        rest_w = weight[(P + 1) * p :]
        for j in range(p):
            if m[j] == 0:
                continue
            comm = x[P, j] @ rest - rest @ x[P, j]
            values = np.linalg.norm(comm, ord=2, axis=(1, 2))
            cross += h[P] * float(values @ rest_w)
    within = 0.0
    for P in range(n_p):
        for j in range(p):
            for k in range(p):
                value = _spectral(x[P, j] @ x[P, k] - x[P, k] @ x[P, j])
                drift = (c[P, j] * s[P, k] + s[P, j] * c[P, k]) * h[P]
                within += 0.5 * h[P] ** 2 * (value + drift)
    comm = float((cross + within) / 2.0)
    B = comm_scale * (comm_scale * comm)
    if not np.isfinite(B) or (comm > 0 and B < np.finfo(float).tiny):
        B = float("inf")
    if not np.all(np.isfinite([A_gram, A_sep, path])):
        raise ArithmeticError("worst-case box coefficients are not representable")
    return WorstCaseBox(
        m=m,
        A_sep=float(A_sep),
        A_gram=A_gram,
        A=float(min(A_sep, A_gram)),
        B=float(B),
        path=float(path),
    )


def worst_case_radius_fn(
    build_H_list: Callable[[Array], HList],
    Hhat_lists: Sequence[HList],
    dt,
    mu0,
    d,
    FT: float,
    q: int = 8,
) -> Callable[[float, float], float]:
    """Worst-case safe radius on the ray ``mu0 + s d``, recomputed at each centre.

    At centre ``s`` with worst-case amplitude ``F``, nominal Hamiltonians
    are ``build_H_list(mu0 + s d)``; structures unchanged; budget
    ``arccos F_T - arccos F``. Radius: larger of path and
    sensitivity-aware radii of :func:`worst_case_ray_coefficients`.
    Coefficients even in ``d``, so both sides of the centre. Use with a
    ray function returning :func:`worst_case_amplitude`.

    Returns
    -------
    callable
        ``radius(F, s)`` for ``iterative_margin(safe_radius_at_fn=...)``.
    """
    mu0 = np.asarray(mu0, dtype=float)
    d = np.asarray(d, dtype=float)

    def radius(F: float, s: float) -> float:
        budget = angle_budget(F, FT)
        if not budget > 0:
            return 0.0
        coeffs = worst_case_ray_coefficients(
            build_H_list(mu0 + s * d), Hhat_lists, dt, d, q
        )
        return coeffs.radius(budget)

    return radius


def worst_case_channel_error(
    S: Array, Uf: Array, dnorm: Optional[Callable[[Array], float]] = None
) -> float:
    """Verified upper bound on ``e = (1/2) ||S - S_f||_dia``, ``S_f = Uf . Uf'``.

    For a unitary channel ``e = sqrt(1 - F_wc^2)``. The default bound is
    :func:`qrobustness.lindblad.diamond_norm_free` on the floating
    difference ``S - S_f``. That bound can be conservative (for a qutrit
    unitary, by 10 to 20 per cent). Pass
    ``dnorm=lambda D: lindblad.diamond_norm(D).value_certified`` for the
    verified SDP bound, which needs cvxpy.

    Parameters
    ----------
    S : (N^2, N^2) superoperator (column stacking).
    Uf : (N, N) unitary target.
    dnorm : callable, optional
        Superoperator -> diamond-norm upper bound.

    Returns
    -------
    float
    """
    S = np.asarray(S, dtype=complex)
    Uf = np.asarray(Uf, dtype=complex)
    if S.ndim != 2 or Uf.ndim != 2 or S.shape != (Uf.shape[0] ** 2,) * 2:
        raise ValueError("S must be N^2 x N^2 for an N x N target")
    D = S - unitary_superop(Uf)
    if not np.any(D):
        return 0.0
    if dnorm is None:
        value = float(diamond_norm_free(D).value_certified)
    else:
        value = float(dnorm(D))
    if not np.isfinite(value) or value < 0:
        raise ValueError("dnorm must return a finite nonnegative upper bound")
    return 0.5 * value


def worst_case_channel_budget(
    S0: Array,
    Uf: Array,
    FT: float,
    dnorm: Optional[Callable[[Array], float]] = None,
) -> float:
    """Budget ``e_T - e(S0)`` with ``e_T = sqrt(1 - F_T^2)`` and
    ``e(S0)`` bounded above.

    .. deprecated::
        ``e <= sqrt(1 - F_T^2)`` is not the threshold ``F_wcch >= F_T^2``
        used for the process fidelity. The two cases were therefore not
        compared like for like. Use :func:`worst_case_rate_radius` with
        :func:`worst_case_channel_fidelity` or
        :func:`worst_case_channel_lower`.

    A channel ``Phi`` with ``(1/2) ||Phi - Phi_0||_dia`` at most this budget
    has ``e(Phi) <= e_T``; for a unitary channel this is ``F_wc >= F_T``.
    Negative when the nominal is not certified.

    Parameters
    ----------
    S0 : (N^2, N^2) nominal superoperator.
    Uf : (N, N) unitary target.
    FT : worst-case amplitude threshold, ``0 < FT <= 1``.
    dnorm : passed to :func:`worst_case_channel_error`.
    """
    warnings.warn(
        "worst_case_channel_budget is deprecated; use worst_case_rate_radius",
        DeprecationWarning,
        stacklevel=2,
    )
    if not 0.0 < FT <= 1.0:
        raise ValueError("FT must satisfy 0 < FT <= 1")
    return float(np.sqrt(1.0 - FT * FT) - worst_case_channel_error(S0, Uf, dnorm))


def _default_dnorm(S: Array) -> float:
    """Closed form for ``-1j[B, .]``, otherwise the solver-free bound."""
    S = np.asarray(S)
    if not np.any(S):
        return 0.0
    if hamiltonian_part(S) is not None:
        try:
            return float(hamiltonian_dnorm(S).value_certified)
        except VerificationFailure:
            pass
    return float(diamond_norm_free(S).value_certified)


def worst_case_diamond_gauge(
    Ghat_lists: Sequence[Sequence[Array]],
    dt,
    x=None,
    m=None,
    dnorm: Optional[Callable[[Array], float]] = None,
) -> float:
    """Diamond gauge ``(1/2) sum_k dt_k ||sum_j x_j K_j^(k)||_dia`` or its box form.

    Bounds ``(1/2) ||Phi_delta - Phi_0||_dia`` when every propagator is
    CPTP, so ``e(Phi_delta) <= e(Phi_0) + gauge``. For a box ``m`` each
    interval term is maximised over the ``2^p`` sign vertices. That
    bounds every measurable trajectory with ``|delta_j(t)| <= m_j``.

    Parameters
    ----------
    Ghat_lists : p sequences of tau (N^2, N^2) arrays
        Structure generators for unit displacement.
    dt : float or sequence of tau floats
        Interval durations.
    x, m : array_like, shape (p,)
        Static displacement or box half-widths; give exactly one.
    dnorm : callable, optional
        Superoperator -> diamond-norm upper bound. Default the closed form
        for ``-1j[B, .]`` and otherwise
        :func:`qrobustness.lindblad.diamond_norm_free`.

    Returns
    -------
    float
    """
    if (x is None) == (m is None):
        raise ValueError("give exactly one of x and m")
    if dnorm is None:
        dnorm = _default_dnorm
    p = len(Ghat_lists)
    tau = len(Ghat_lists[0]) if p else 0
    if p == 0 or tau == 0 or any(len(row) != tau for row in Ghat_lists):
        raise ValueError("require structures on every interval")
    dts = _durations(dt, tau)
    if x is not None:
        weights = np.atleast_2d(np.asarray(x, dtype=float).ravel())
    else:
        mm = np.asarray(m, dtype=float).ravel()
        if np.any(mm < 0):
            raise ValueError("box half-widths must be nonnegative")
        weights = _signs(p) * mm
    if weights.shape[1] != p or not np.all(np.isfinite(weights)):
        raise ValueError("give one finite entry per structure")
    total = 0.0
    for k in range(tau):
        Ks = [np.asarray(row[k], dtype=complex) for row in Ghat_lists]
        best = 0.0
        for w in weights:
            value = float(dnorm(sum(wj * Kj for wj, Kj in zip(w, Ks, strict=True))))
            if not np.isfinite(value) or value < 0:
                raise ValueError("dnorm must return a finite nonnegative upper bound")
            best = max(best, value)
        total += dts[k] * best
    return 0.5 * total


def worst_case_open_margin(
    error_fn: Callable[[float], float],
    L: float,
    eT: float,
    omega: Tuple[float, float] = (0.0, inf),
    **kwargs,
) -> MarginResult:
    """Certified margin of a scalar parameter on the half diamond distance.

    .. deprecated::
        The threshold ``e_T = sqrt(1 - F_T^2)`` is not
        ``F_wcch >= F_T^2``. Use :func:`qrobustness.iterative_margin`
        with :func:`worst_case_channel_lower` and
        :func:`worst_case_channel_radius_fn`.

    Runs :func:`qrobustness.iterative_margin` on ``1 - error_fn`` with
    threshold ``1 - e_T``, so each safe radius is ``(e_T - e) / L``.
    ``error_fn`` must upper-bound ``e`` (e.g.
    :func:`worst_case_channel_error` of the channel). ``L`` a Lipschitz
    constant of ``e``, e.g. :func:`qrobustness.lindblad.rate_lipschitz`
    or the diamond gauge of a unit displacement. ``error_fn > e_T`` is
    not a certified violation, so the bracket's upper end is not a
    witness.

    Parameters
    ----------
    error_fn : scalar parameter -> upper bound on e.
    L : Lipschitz constant of e.
    eT : threshold e_T, e.g. ``sqrt(1 - F_T^2)``.
    omega : admissible parameter interval (default ``[0, inf)``).
    **kwargs : passed to :func:`qrobustness.iterative_margin`.

    Returns
    -------
    MarginResult
    """
    warnings.warn(
        "worst_case_open_margin is deprecated; use worst_case_channel_radius_fn",
        DeprecationWarning,
        stacklevel=2,
    )
    if not 0.0 <= eT <= 1.0:
        raise ValueError("eT must satisfy 0 <= eT <= 1")
    return iterative_margin(
        lambda mu: 1.0 - float(error_fn(mu)), L, 1.0 - eT, omega=omega, **kwargs
    )


# ---------------------------------------------------------------------------
# Worst-case channel fidelity F_wcch, threshold F_T^2
# ---------------------------------------------------------------------------


def _channel_threshold(FT: float) -> float:
    if not 0.0 < FT <= 1.0:
        raise ValueError("FT must satisfy 0 < FT <= 1")
    return FT * FT


def worst_case_channel_fidelity(U: Array, Uf: Array) -> float:
    """Worst-case channel fidelity of the unitary channel ``U . U'``: ``F_wc^2``.

    The numerical range of ``W (x) I`` is that of ``W = Uf' U``. The
    minimum over pure states with an ancilla of
    ``|<psi|W (x) I|psi>|^2`` is therefore
    :func:`worst_case_amplitude` squared.
    """
    F = worst_case_amplitude(U, Uf)
    return float(F * F)


def _channel_tensor(S: Array, Uf: Array) -> Array:
    """``T = S_f' S`` as ``T4[i, j, k, l] = T[i N + j, k N + l]``."""
    S = np.asarray(S, dtype=complex)
    Uf = np.asarray(Uf, dtype=complex)
    N = Uf.shape[0] if Uf.ndim == 2 else 0
    if Uf.ndim != 2 or Uf.shape != (N, N) or N == 0 or S.shape != (N * N, N * N):
        raise ValueError("S must be N^2 x N^2 for an N x N target")
    if not (np.all(np.isfinite(S)) and np.all(np.isfinite(Uf))):
        raise ValueError("S and Uf must be finite")
    T = unitary_superop(Uf).conj().T @ S
    return T.reshape(N, N, N, N)


def _channel_value_grad(T4: Array, X: Array) -> Tuple[float, Array]:
    """``F(R) = Tr(T kron(conj R, R))`` at ``R = X X' / ||X||_F^2`` and
    its gradient in X.

    With blocks ``T_ik``, ``Tr(T kron(A, B)) = sum_ik A[k, i] Tr(T_ik B)``.
    For Hermitian ``dR``, ``dF = Tr(G dR)`` with ``G = M^T + P``,
    ``M[i, k] = Tr(T_ik R)`` and ``P = sum_ik conj(R)[k, i] T_ik``. The
    gradient on the sphere is ``2 (G_h - Tr(G_h R)) X / ||X||_F^2``.
    """
    s = float(np.real(np.vdot(X, X)))
    R = (X @ X.conj().T) / s
    M = np.einsum("ijkl,lj->ik", T4, R)
    P = np.einsum("ijkl,ki->jl", T4, R.conj())
    F = float(np.real(np.trace(P @ R)))
    G = M.T + P
    Gh = 0.5 * (G + G.conj().T)
    c = float(np.real(np.trace(Gh @ R)))
    return F, 2.0 * (Gh @ X - c * X) / s


def worst_case_channel_value(S: Array, Uf: Array, psi: Array) -> float:
    """``<psi| (Uf (x) I)' (Phi (x) id)(|psi><psi|) (Uf (x) I) |psi>`` for
    an explicit input.

    Parameters
    ----------
    S : (N^2, N^2) column-stacking superoperator of ``Phi``.
    Uf : (N, N) unitary target.
    psi : (N,) or (N, n_anc) array
        The input ``sum_a psi[:, a] (x) |a>``, normalised here; an upper
        bound on ``F_wcch(Phi)``.

    Returns
    -------
    float
        ``Tr(S_f' S kron(conj R, R))`` with ``R = psi psi' / ||psi||_F^2``.
    """
    T4 = _channel_tensor(S, Uf)
    N = T4.shape[0]
    X = np.asarray(psi, dtype=complex).reshape(N, -1)
    if not (np.all(np.isfinite(X)) and np.any(X)):
        raise ValueError("psi must be finite and nonzero")
    return _channel_value_grad(T4, X)[0]


@dataclass
class WorstCaseWitness:
    """Floating witness of :func:`worst_case_channel_witness`.

    Attributes
    ----------
    value : float
        ``F`` at ``psi``, an upper bound on ``F_wcch`` up to rounding.
    psi : ndarray, shape (N, n_anc)
        Unit input ``sum_a psi[:, a] (x) |a>``.
    start : int
        Index of the start that reached it. 0 is the supplied ``psi0``,
        then the arc state, the maximally entangled state and the fixed
        starts.
    iterations : int
        Gradient steps from that start.
    """

    value: float
    psi: Array
    start: int
    iterations: int


def _witness_starts(S: Array, Uf: Array, ancilla: int, extra: int, psi0) -> list:
    """Starts shared with the MATLAB peer, in the order documented there."""
    N = Uf.shape[0]
    starts = []
    if psi0 is not None:
        X = np.asarray(psi0, dtype=complex).reshape(N, -1)
        if X.shape[1] > ancilla:
            raise ValueError("psi0 has more columns than the ancilla dimension")
        Z = np.zeros((N, ancilla), dtype=complex)
        Z[:, : X.shape[1]] = X
        starts.append(Z)
    # Arc state of the leading Kraus operator K0 (row-major top eigenvector
    # of the Choi matrix): the sum of the eigenvectors of Uf' K0 at the two
    # ends of the shortest arc holding its eigenvalue angles.
    J = choi_matrix(np.asarray(S, dtype=complex))
    J = 0.5 * (J + J.conj().T)
    w, V = np.linalg.eigh(J)
    K0 = V[:, -1].reshape(N, N)
    lam, E = np.linalg.eig(Uf.conj().T @ K0)
    ang = np.angle(lam)
    order = np.argsort(ang, kind="stable")
    a = ang[order]
    gaps = np.append(np.diff(a), a[0] + 2 * pi - a[-1])
    g = int(np.argmax(gaps))
    i_lo, i_hi = order[(g + 1) % N], order[g]
    x = E[:, i_lo] / np.linalg.norm(E[:, i_lo])
    if i_hi != i_lo:
        x = x + E[:, i_hi] / np.linalg.norm(E[:, i_hi])
    Z = np.zeros((N, ancilla), dtype=complex)
    Z[:, 0] = x
    starts.append(Z)
    Z = np.zeros((N, ancilla), dtype=complex)
    for b in range(min(N, ancilla)):
        Z[b, b] = 1.0
    starts.append(Z)
    rows = np.arange(N)[:, None]
    cols = np.arange(ancilla)[None, :]
    for k in range(1, extra + 1):
        starts.append(
            np.exp(1j * (1.1 * rows * rows + 2.7 * cols + 0.37 * k))
            * (1.0 + 0.5 * np.cos(rows + 3.0 * cols + k))
        )
    return starts


def _descend(
    T4: Array, X: Array, maxiter: int, gtol: float
) -> Tuple[float, Array, int]:
    """Gradient descent on the unit sphere with Armijo backtracking."""
    X = X / np.linalg.norm(X)
    F, g = _channel_value_grad(T4, X)
    t = 1.0
    it = 0
    while it < maxiter:
        gn2 = float(np.real(np.vdot(g, g)))
        if np.sqrt(gn2) <= gtol:
            break
        accepted = False
        for _ in range(60):
            Xn = X - t * g
            Xn = Xn / np.linalg.norm(Xn)
            Fn, gnew = _channel_value_grad(T4, Xn)
            if Fn <= F - 1e-4 * t * gn2:
                accepted = True
                break
            t *= 0.5
        if not accepted:
            break
        progress = F - Fn
        X, F, g = Xn, Fn, gnew
        t *= 2.0
        it += 1
        if progress <= 1e-15:
            break
    return F, X, it


def worst_case_channel_witness(
    S: Array,
    Uf: Array,
    ancilla: Optional[int] = None,
    psi0: Optional[Array] = None,
    extra: int = 4,
    maxiter: int = 2000,
    gtol: float = 1e-10,
) -> WorstCaseWitness:
    """Floating search for an input with a low channel fidelity (upper bound on F_wcch).

    Minimises ``F(psi)`` of :func:`worst_case_channel_value` over unit
    ``psi`` in ``C^N (x) C^ancilla`` by sphere gradient descent with
    Armijo backtracking. Deterministic starts shared with MATLAB:
    ``psi0`` (if given, zero-padded), arc state of the leading Kraus
    operator, maximally entangled state, ``extra`` fixed full-rank
    starts. Any input upper-bounds ``F_wcch``. Search proves nothing
    below. Enclose the value at returned ``psi`` to certify a violation.

    Parameters
    ----------
    S : (N^2, N^2) superoperator.
    Uf : (N, N) unitary target.
    ancilla : int, optional
        Ancilla dimension (default N, which suffices).
    psi0 : (N,) or (N, k) array, optional
        Additional first start.
    extra : int
        Number of fixed full-rank starts.
    maxiter, gtol : int, float
        Gradient steps per start and the gradient-norm stop.

    Returns
    -------
    WorstCaseWitness
    """
    T4 = _channel_tensor(S, Uf)
    N = T4.shape[0]
    ancilla = N if ancilla is None else int(ancilla)
    if ancilla < 1:
        raise ValueError("ancilla must be at least 1")
    best = None
    first = 0 if psi0 is not None else 1
    for i, X in enumerate(_witness_starts(S, Uf, ancilla, int(extra), psi0)):
        if not np.any(X):
            continue
        F, Xb, it = _descend(T4, X, int(maxiter), float(gtol))
        if best is None or F < best.value:
            best = WorstCaseWitness(value=F, psi=Xb, start=i + first, iterations=it)
    return best


def worst_case_channel_lower(
    S: Array,
    U0: Array,
    Uf: Array,
    dnorm: Optional[Callable[[Array], float]] = None,
) -> float:
    """Continuation lower bound
    ``F_wc(U0)^2 - (1/2) ||Phi o U0^-1 - id||_dia`` on F_wcch.

    With ``Psi = Phi o (U0 . U0')^-1`` and ``phi = (U0 (x) I) psi``,
    ``F(psi) = |<phi|W|phi>|^2 + <phi|W (Psi - id)(phi phi') W'|phi>``
    for ``W = (Uf U0') (x) I``. The second term is at least
    ``-(1/2) ||Psi - id||_dia``. Right composition with a unitary channel
    preserves the diamond norm, so the bound is taken of ``S - S_U0``.

    Parameters
    ----------
    S : (N^2, N^2) superoperator of ``Phi``.
    U0 : (N, N) unitary nominal (the channel at zero rate).
    Uf : (N, N) unitary target.
    dnorm : callable, optional
        Superoperator -> diamond-norm upper bound (default the closed form
        for ``-1j[B, .]`` and otherwise
        :func:`qrobustness.lindblad.diamond_norm_free`).

    Returns
    -------
    float
    """
    S = np.asarray(S, dtype=complex)
    U0 = np.asarray(U0, dtype=complex)
    if S.ndim != 2 or U0.ndim != 2 or S.shape != (U0.shape[0] ** 2,) * 2:
        raise ValueError("S must be N^2 x N^2 for an N x N nominal")
    F0 = worst_case_channel_fidelity(U0, Uf)
    D = S - unitary_superop(U0)
    if not np.any(D):
        return F0
    value = float((_default_dnorm if dnorm is None else dnorm)(D))
    if not np.isfinite(value) or value < 0:
        raise ValueError("dnorm must return a finite nonnegative upper bound")
    return F0 - 0.5 * value


def worst_case_rate_radius(F0: float, L: float, FT: float) -> float:
    """One-step worst-case radius ``(F_wcch(Phi_0) - F_T^2) / L``, 0 if not positive.

    ``F0`` must bound ``F_wcch(Phi_0)`` below
    (:func:`worst_case_channel_fidelity` of a unitary nominal or
    :func:`worst_case_channel_lower`). ``L`` is the Lipschitz constant of
    the process fidelity in the rate, ``(1/2) t_f ||D||_dia``
    (:func:`qrobustness.lindblad.rate_lipschitz`), or the diamond gauge
    of a unit displacement. ``FT`` is the amplitude threshold. The
    channel threshold is ``FT^2``.
    """
    FT2 = _channel_threshold(FT)
    if not L > 0:
        raise ValueError("L must be positive")
    return max(0.0, (float(F0) - FT2) / L)


def worst_case_channel_radius_fn(
    build_S: Callable[[float], Array],
    U0: Array,
    Uf: Array,
    L: float,
    FT: float,
    dnorm: Optional[Callable[[Array], float]] = None,
) -> Callable[[float, float], float]:
    """Worst-case channel radius along a scalar parameter, recomputed at each centre.

    At a centre ``s`` the bound :func:`worst_case_channel_lower` of
    ``build_S(s)`` is evaluated. The radius is
    ``(min(F, lower) - F_T^2) / L``. ``fidelity_fn`` may therefore be the
    lower bound itself (the returned callable's ``lower`` attribute,
    cached) or a floating estimate such as
    :func:`worst_case_channel_witness`. Run
    ``iterative_margin(radius.lower, L, FT**2, omega=...,
    safe_radius_at_fn=radius)``. ``omega`` must keep every channel CPTP
    (for a rate, ``[0, inf)``).

    Returns
    -------
    callable
        ``radius(F, s)`` with attribute ``lower(s)``.
    """
    FT2 = _channel_threshold(FT)
    if not L > 0:
        raise ValueError("L must be positive")
    U0 = np.asarray(U0, dtype=complex)
    cache: dict = {}

    def lower(s: float) -> float:
        s = float(s)
        if s not in cache:
            cache[s] = worst_case_channel_lower(build_S(s), U0, Uf, dnorm)
        return cache[s]

    def radius(F: float, s: float) -> float:
        value = min(float(F), lower(s))
        return max(0.0, (value - FT2) / L)

    radius.lower = lower  # type: ignore[attr-defined]
    return radius

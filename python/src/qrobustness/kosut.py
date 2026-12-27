# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Kosut-Lidar-Rabitz time-bandwidth bound (arXiv:2507.01215, Theorem 1).

Specialised to H_unc = delta Hhat. Returns rates w_unc, w_avg, w_dev,
the fidelity lower bound, and margin M^K or M^K_tv.
``uncertainty='trajectory'`` for |delta(t)| <= m.

A scalar identity shift is a global phase and does not change the
overlap. ``centred=True`` applies the theorem to Hhat^(k) - c_k I.
The default uses the raw structure and the triangle bound.

Trajectory measure bounds are upper bounds, so the trajectory margin is
a lower end. :func:`trajectory_margin_bracket` adds an upper end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar

Array = np.ndarray
HList = Sequence[Array]

#: Largest ``T*Omega_bnd`` for which ``F_lb > 0``.
T_OMEGA_MAX = 2.0 * np.sqrt(np.log(1.0 + np.sqrt(2.0)))


@dataclass
class UncertaintyRates:
    """Per-unit-delta uncertainty measures w_unc, w_avg, w_dev of a controller.

    Attributes
    ----------
    w_unc, w_avg, w_dev :
        ``Omega_unc``, ``Omega_avg``, ``Omega_avg^dev`` at constant ``delta = 1``.
    T :
        Gate duration ``t_f``.
    w_avg_traj, w_dev_traj :
        Upper bounds on ``Omega_avg``, ``Omega_avg^dev`` over
        ``|delta(t)| <= 1``. ``w_avg_traj`` defaults to ``w_avg_traj_tri``;
        when ``centred``, the smallest of ``w_avg_traj_tri``,
        ``w_avg_traj_gram``, ``w_avg_traj_dual``.
        ``w_dev_traj = w_unc + w_avg_traj`` (triangle inequality).
    w_dev_certified :
        Rigorous upper bound on ``Omega_avg^dev``. True value in
        ``[w_dev, w_dev_certified]`` (sampling under-estimates a supremum).
    w_dev_refinement :
        Relative increase of ``w_dev`` from refinement over the seed grid.
    w_dev_bracket_lo, w_dev_bracket_hi :
        Independent rigorous bracket on ``Omega_avg^dev`` from isospectrality.
    n_dev_used :
        Grid points per interval at the finest sweep.
    dev_converged :
        Whether successive refined sweeps agreed to ``dev_tol``.
    dev_cycles_max :
        Largest number of cycles of the fastest Bohr frequency per interval.
    dev_samples_per_cycle :
        Samples per cycle achieved at the finest sweep.
    dev_resolved :
        False when ``n_dev_max`` caps the grid below the requested samples
        per cycle; ``w_dev`` may then be under-estimated.
    centred :
        True if rates use centred structures ``Hhat^(k) - c_k I``.
    w_avg_traj_tri :
        Triangle bound ``mean_k ||Hhat^(k)||_2`` (of the centred structure
        when ``centred``).
    w_avg_traj_gram :
        Gram bound on the trajectory ``Omega_avg`` (``centred`` or ``shift``
        only; see :func:`trajectory_gram_bound`).
    w_avg_traj_dual, w_avg_traj_dual_lo :
        One qubit, ``centred`` or ``shift`` only. Certified upper bound on
        trajectory ``Omega_avg`` from the dual sphere grid, and the grid
        maximum (a lower bound on the supremum it bounds; see
        :func:`trajectory_dual_bound`). NaN otherwise.
    w_avg_traj_lo, w_dev_traj_lo :
        ``traj_lower`` only (else NaN). LOWER bounds on ``Omega_avg`` and
        ``Omega_avg^dev`` of one admissible ``|delta(t)| = 1`` sign pattern
        (:func:`trajectory_ascent`; bounds (1), (2) of
        :class:`TrajectoryUpperModel`). :func:`margin_upper` is then an
        UPPER end of ``M^K_tv`` at this shift. ``w_avg_traj`` and
        ``w_dev_traj`` remain the upper bounds behind the lower end.
    traj_vector, traj_pieces :
        Unit vector ``v*`` of that sign pattern and pieces per interval of
        its lower bound (``None`` and 0 without ``traj_lower``).
    shift, shift_family :
        Constant shift ``d`` (NaN if none) and base: ``'const'``
        (``Hhat^(k) - d I``), ``'mid'`` (``Hhat^(k) - c_k I - d I``,
        ``c_k`` spectral centres), or ``''`` (raw structure).
    """

    w_unc: float
    w_avg: float
    w_dev: float
    T: float
    w_avg_traj: float = float("nan")
    w_dev_traj: float = float("nan")
    w_dev_certified: float = float("nan")
    w_dev_refinement: float = float("nan")
    w_dev_bracket_lo: float = float("nan")
    w_dev_bracket_hi: float = float("nan")
    n_dev_used: int = 0
    dev_converged: bool = False
    dev_cycles_max: float = float("nan")
    dev_samples_per_cycle: float = float("nan")
    dev_resolved: bool = False
    centred: bool = False
    w_avg_traj_tri: float = float("nan")
    w_avg_traj_gram: float = float("nan")
    w_avg_traj_dual: float = float("nan")
    w_avg_traj_dual_lo: float = float("nan")
    shift: float = float("nan")
    shift_family: str = ""
    w_avg_traj_lo: float = float("nan")
    w_dev_traj_lo: float = float("nan")
    traj_vector: Array | None = None
    traj_pieces: int = 0

    def time_bandwidth(self, delta: float) -> float:
        """``T*Omega_bnd`` at constant perturbation ``delta``."""
        return time_bandwidth(self, delta)


def _spectral_norm(A: Array) -> float:
    return float(np.linalg.norm(A, 2))


#: Pieces per interval of the trajectory Gram bound (as worstcase.worst_case_box).
GRAM_PIECES = 8
#: Cell centres per free coordinate of a cube face of the qubit dual grid.
DUAL_GRID = 64


def spectral_centre(A: Array) -> float:
    """Centre ``(lambda_max + lambda_min) / 2`` of the Hermitian part of ``A``.

    A centre within four ulps of the largest eigenvalue magnitude is
    returned as 0, leaving a symmetric spectrum (Pauli control) exactly
    unchanged. Any real centre gives a valid centred bound; this one
    minimises ``||A - c I||_2``.
    """
    A = np.asarray(A, dtype=complex)
    lam = np.linalg.eigvalsh(0.5 * (A + A.conj().T))
    c = 0.5 * (float(lam[-1]) + float(lam[0]))
    if abs(c) <= 4.0 * np.finfo(float).eps * float(np.max(np.abs(lam))):
        return 0.0
    return c


def centre_structures(dH_list: HList) -> list[Array]:
    """``Hhat^(k) - c_k I`` with ``c_k`` from :func:`spectral_centre`."""
    out = []
    for dH in dH_list:
        dH = np.asarray(dH, dtype=complex)
        c = spectral_centre(dH)
        out.append(dH - c * np.eye(dH.shape[0]) if c else dH)
    return out


def trajectory_gram_bound(
    H_list: HList, dH_list: HList, dt: float, q: int = GRAM_PIECES
) -> float:
    """Gram upper bound on ``sup_{|delta(t)| <= 1} ||T^-1 int delta Htil dt||_2``.

    ``Hhat^(k) = B_k + tau_k I``, ``B_k`` traceless, ``Btil`` its
    interaction-picture form. ``X = int delta Htil``:
    ``||X||_2 <= kappa_N ||int delta Btil||_F + |int delta tau|``,
    ``kappa_N = sqrt((N - 1) / N)`` (spectral-to-Frobenius factor of a
    traceless Hermitian matrix). Largest ``|lambda_1|`` satisfies
    ``lambda_1^2 <= (N - 1) / N sum_i lambda_i^2`` (``1/sqrt(2)`` for a
    qubit). Worst-case-box ``||X||_c <= ||X||_F / sqrt(2)`` does not
    bound the spectral norm the theorem needs when ``N > 2``. Also
    ``||X||_2 <= ||X||_F``,
    ``||X||_F^2 = ||int delta Btil||_F^2 + N (int delta tau)^2``. Over
    the box, ``sup ||int delta Y||_F^2 <= int int |<Y(s), Y(t)>_F| ds dt``.
    Bound as in :func:`qrobustness.worstcase.worst_case_box`: ``q``
    pieces per interval, midpoints on each square cell, slope term
    ``sum_i ||Btil'|| h_i^2 * sum_j ||Btil|| h_j / 2``,
    ``||Btil'||_F = ||[H^(k), Hhat^(k)]||_F``. Returns the smaller bound
    over ``T``.
    """
    return gram_model(H_list, dH_list, dt, q).value(0.0)


@dataclass
class GramModel:
    """Data of :func:`trajectory_gram_bound`, evaluable at a constant shift.

    Shifting every structure by ``-d I`` leaves the traceless parts and
    the Gram matrix unchanged. It replaces ``tau_k`` by ``tau_k - d``.
    """

    gram: Array
    taus: Array
    corr: float
    h: float
    q: int
    N: int
    dt: float
    T: float
    s_b: float

    def value(self, d: float = 0.0) -> float:
        """The Gram bound for the structures ``Hhat^(k) - d I``."""
        h, N = self.h, self.N
        taus = self.taus - d
        g_b = h * h * self.s_b + self.corr
        g_a = h * h * float(np.sum(np.abs(self.gram + N * np.outer(taus, taus))))
        g_a += self.corr
        kappa = np.sqrt((N - 1) / N)
        b1 = kappa * np.sqrt(g_b) + self.dt * float(np.sum(np.abs(taus))) / self.q
        b2 = np.sqrt(g_a)
        return float(min(b1, b2) / self.T)


def gram_model(
    H_list: HList, dH_list: HList, dt: float, q: int = GRAM_PIECES
) -> GramModel:
    """Build the :class:`GramModel` of :func:`trajectory_gram_bound`."""
    tau = len(H_list)
    N = np.asarray(H_list[0]).shape[0]
    h = dt / q
    T = tau * dt
    P = np.eye(N, dtype=complex)
    mids, taus, slope, norms = [], [], 0.0, 0.0
    for k in range(tau):
        H = np.asarray(H_list[k], dtype=complex)
        A = np.asarray(dH_list[k], dtype=complex)
        lam, V = np.linalg.eigh(H)
        t_k = float(np.real(np.trace(A))) / N
        B = A - t_k * np.eye(N)
        Bv = V.conj().T @ B @ V
        W = V.conj().T @ P
        deriv = float(np.linalg.norm(H @ A - A @ H))
        fro = float(np.linalg.norm(B))
        for i in range(q):
            ph = np.exp(1j * (i + 0.5) * h * lam)
            X = W.conj().T @ (Bv * np.outer(ph, ph.conj())) @ W
            mids.append(X.reshape(-1))
            taus.append(t_k)
            slope += deriv * h * h
            norms += fro * h
        P = (V * np.exp(-1j * dt * lam)) @ V.conj().T @ P
    flat = np.array(mids)
    gram = np.real(flat.conj() @ flat.T)
    return GramModel(
        gram=gram,
        taus=np.array(taus),
        corr=0.5 * slope * norms,
        h=h,
        q=q,
        N=N,
        dt=dt,
        T=T,
        s_b=float(np.sum(np.abs(gram))),
    )


_PAULI = np.array(
    [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex
)


def _bloch(X: Array) -> Array:
    """Bloch vector ``Re tr(X sigma_i) / 2`` of a 2 x 2 matrix."""
    return np.real(np.einsum("ab,iba->i", X, _PAULI)) / 2.0


def _abs_integral(alpha, beta, gamma, omega, dt):
    """``int_0^dt |alpha + beta cos(omega s) + gamma sin(omega s)| ds``, exactly.

    Vectorised over ``alpha, beta, gamma`` (equal shapes). ``omega >= 0``
    and ``dt > 0`` are scalars. The zeros split ``[0, dt]`` into pieces of
    one sign, on which the antiderivative gives the integral.
    """
    alpha, beta, gamma = (np.asarray(v, dtype=float) for v in (alpha, beta, gamma))
    if omega <= 0.0:
        return dt * np.abs(alpha + beta)

    def F(s):
        return (
            alpha[..., None] * s
            + (
                beta[..., None] * np.sin(omega * s)
                + 2.0 * gamma[..., None] * np.sin(0.5 * omega * s) ** 2
            )
            / omega
        )

    R = np.hypot(beta, gamma)
    psi = np.arctan2(gamma, beta)
    cross = np.abs(alpha) < R
    ratio = np.where(cross, -alpha / np.where(cross, R, 1.0), 0.0)
    theta = np.arccos(np.clip(ratio, -1.0, 1.0))
    jmax = int(np.ceil(omega * dt / (2.0 * np.pi))) + 1
    js = np.arange(-1, jmax + 1, dtype=float)
    z = np.concatenate(
        [
            (psi[..., None] + theta[..., None] + 2.0 * np.pi * js) / omega,
            (psi[..., None] - theta[..., None] + 2.0 * np.pi * js) / omega,
        ],
        axis=-1,
    )
    inside = cross[..., None] & (z > 0.0) & (z < dt)
    z = np.sort(np.where(inside, z, dt), axis=-1)
    shape = alpha.shape + (1,)
    pts = np.concatenate([np.zeros(shape), z, np.full(shape, dt)], axis=-1)
    return np.sum(np.abs(np.diff(F(pts), axis=-1)), axis=-1)


def _cube_directions(n: int) -> Array:
    """Cell centres of the three positive cube faces in R^3 (unnormalised)."""
    c = -1.0 + (2.0 * np.arange(n) + 1.0) / n
    a, b = np.meshgrid(c, c, indexing="ij")
    free = np.stack([a.ravel(), b.ravel()], axis=1)
    return np.concatenate([np.insert(free, axis, 1.0, axis=1) for axis in range(3)])


def trajectory_dual_bound(
    H_list: HList, dH_list: HList, dt: float, n: int = DUAL_GRID
) -> tuple[float, float]:
    """Qubit bracket on ``sup_{|delta(t)| <= 1} ||T^-1 int delta Htil dt||_2``.

    Qubit: ``Htil(t) = a(t).sigma + tau(t) I``. With
    ``||X||_2 = sup_{|v| = 1} |<v|X|v>|``, the box supremum of the
    traceless part is ``T^-1 max_{|n| = 1} g(n)``,
    ``g(n) = int |a(t).n| dt``. On an interval,
    ``a(t).n = alpha + beta cos(omega s) + gamma sin(omega s)`` (rotation
    about the Bloch axis of ``H^(k)``, ``omega`` its eigenvalue gap),
    integrated exactly between zeros. ``g`` is convex, even and
    positively homogeneous. The normalised cube-face grid with ``n`` cell
    centres per face coordinate covers the sphere within angle ``rho``,
    ``sin rho = sqrt(2) / n``, so its convex hull contains the ball of
    radius ``cos rho`` and ``max g <= max_grid g / cos rho``. Returns
    ``(lo, hi)``: ``lo = max_grid g / T`` (lower bound on the traceless
    supremum) and ``hi = lo / cos rho + mean |tau|`` (certified upper
    bound on the supremum).
    """
    model = dual_model(H_list, dH_list, dt, n)
    return model.lo, model.value(0.0)


@dataclass
class DualModel:
    """Data of :func:`trajectory_dual_bound`, evaluable at a constant shift."""

    lo: float
    cos_rho: float
    traces: Array
    dt: float
    T: float

    def value(self, d: float = 0.0) -> float:
        """The dual-grid upper bound for the structures ``Hhat^(k) - d I``."""
        tau_sum = 0.0
        for t_k in self.traces:
            tau_sum += abs(float(t_k) - d) * self.dt
        return float(self.lo / self.cos_rho + tau_sum / self.T)


def dual_model(H_list: HList, dH_list: HList, dt: float, n: int = DUAL_GRID):
    """Build the :class:`DualModel` of :func:`trajectory_dual_bound`."""
    if np.asarray(H_list[0]).shape != (2, 2):
        raise ValueError("trajectory_dual_bound needs 2 x 2 Hamiltonians")
    if n * n <= 2:
        raise ValueError("dual grid needs n^2 > 2")
    tau = len(H_list)
    T = tau * dt
    dirs = _cube_directions(n)
    norm_dirs = np.linalg.norm(dirs, axis=1)
    g = np.zeros(len(dirs))
    traces = []
    P = np.eye(2, dtype=complex)
    for k in range(tau):
        H = np.asarray(H_list[k], dtype=complex)
        A = np.asarray(dH_list[k], dtype=complex)
        traces.append(float(np.real(np.trace(A))) / 2.0)
        b = _bloch(P.conj().T @ A @ P)
        hv = _bloch(P.conj().T @ H @ P)
        hn = float(np.linalg.norm(hv))
        if hn > 0.0:
            u = hv / hn
            u0 = float(b @ u) * u
            u1 = b - u0
            u2 = -np.cross(u, u1)
        else:
            u0, u1, u2 = b, np.zeros(3), np.zeros(3)
        g += _abs_integral(dirs @ u0, dirs @ u1, dirs @ u2, 2.0 * hn, dt)
        lam, V = np.linalg.eigh(H)
        P = (V * np.exp(-1j * dt * lam)) @ V.conj().T @ P
    best = float(np.max(g / norm_dirs)) / T
    cos_rho = float(np.sqrt(1.0 - 2.0 / (n * n)))
    return DualModel(lo=best, cos_rho=cos_rho, traces=np.array(traces), dt=dt, T=T)


def _time_average_htil(lam: Array, V: Array, dH: Array, dt: float) -> Array:
    """Exact ``int_0^dt exp(+i H s) dH exp(-i H s) ds`` from the eigenpairs of ``H``.

    Entry ``(m, n)`` is scaled by ``dt exp(i Y) sin(Y)/Y``,
    ``Y = dt (lam_m - lam_n)/2``. The form has no cancellation, so only
    ``Y == 0`` is masked.
    """
    Y = 0.5 * dt * (lam[:, None] - lam[None, :])
    zero = Y == 0.0
    S = np.where(zero, 1.0, np.sin(Y) / np.where(zero, 1.0, Y))
    W = dt * np.exp(1j * Y) * S
    inner = (V.conj().T @ dH @ V) * W
    return V @ inner @ V.conj().T


def uncertainty_rates(
    H_list: HList,
    dH_list: HList,
    dt: float,
    n_quad: int | None = None,
    n_dev: int = 17,
    dev_tol: float = 1e-9,
    n_dev_max: int = 4097,
    adaptive_dev: bool = True,
    dev_samples_per_cycle: float = 16.0,
    centred: bool = False,
    gram_pieces: int = GRAM_PIECES,
    dual_grid: int = DUAL_GRID,
    shift: float | None = None,
    traj_lower: bool = False,
) -> UncertaintyRates:
    """Uncertainty rates w_unc, w_avg, w_dev of a piecewise-constant controller.

    ``w_unc`` exact; ``w_avg`` exact to roundoff (closed-form time
    average). ``w_dev`` is a sampled supremum and can only be
    under-estimated; ``w_dev_certified`` and ``w_dev_bracket_*`` bound it
    rigorously.

    Parameters
    ----------
    H_list :
        Nominal per-interval Hamiltonians ``H^(k)``, each ``(N, N)``.
    dH_list :
        Per-interval structures ``Hhat^(k)``, so ``H_unc^(k) = delta * dH_list[k]``.
    dt :
        Interval length ``Delta``.
    n_quad :
        Accepted and ignored.
    n_dev :
        Minimum grid points per interval (endpoints included) for the
        supremum defining ``Omega_avg^dev``.
    dev_tol :
        Relative tolerance between successive refined sweeps.
    n_dev_max :
        Cap on grid points per interval.
    adaptive_dev :
        If False, sample once on the seed grid without refinement or polish.
    dev_samples_per_cycle :
        Requested samples per cycle of the fastest Bohr frequency of ``H^(k)``.
    centred :
        If True, use ``Hhat^(k) - c_k I`` (:func:`centre_structures`) for
        every rate, and bound trajectory ``Omega_avg`` by the smallest of
        triangle, Gram (:func:`trajectory_gram_bound`) and, for a qubit,
        dual-grid (:func:`trajectory_dual_bound`) bounds. A scalar shift
        on each interval is a global phase of the perturbed propagator, so
        the theorem applies to the centred structure for constant and
        time-varying ``delta``. Default False: raw structure, triangle
        bound.
    gram_pieces :
        Pieces per interval of the Gram bound (``centred`` or ``shift``).
    dual_grid :
        Cell centres per cube-face coordinate of the qubit dual grid
        (``centred`` or ``shift``).
    shift :
        If given, constant ``d``: every structure (after centring if
        ``centred``) becomes ``Hhat^(k) - d I``, a global phase, valid for
        any real ``d``. Trajectory bound is then the smallest of triangle,
        Gram and dual bounds, as for ``centred``. ``shift=0.0`` keeps the
        raw structure with those bounds. A constant shift leaves
        ``Htil(t) - <Htil>`` and ``w_dev`` unchanged.
        :func:`shifted_rates` chooses the margin-maximising shift.
    traj_lower :
        If True, also trajectory lower bounds ``w_avg_traj_lo``,
        ``w_dev_traj_lo`` (:func:`trajectory_refined` at this shift) for
        :func:`margin_upper`. Default False.

    Returns
    -------
    UncertaintyRates
        The rates, ``T = len(H_list) * dt``, and the error-control fields.
    """
    tau = len(H_list)
    if tau == 0:
        raise ValueError("H_list must be non-empty")
    if len(dH_list) != tau:
        raise ValueError("H_list and dH_list must have equal length")
    if dt <= 0:
        raise ValueError("dt must be positive")

    N = H_list[0].shape[0]
    T = tau * dt
    if centred:
        dH_list = centre_structures(dH_list)
    if shift is not None:
        d = float(shift)
        dH_list = [np.asarray(A, dtype=complex) - d * np.eye(N) for A in dH_list]
    bounds = bool(centred) or shift is not None

    # Per-interval eigendecomposition of the nominal Hamiltonian and the
    # left-accumulated propagator P_{k-1}.
    eigs: list[tuple[Array, Array]] = []
    Pref: list[Array] = [np.eye(N, dtype=complex)]
    for k in range(tau):
        lam, V = np.linalg.eigh(H_list[k])
        eigs.append((lam, V))
        phase = np.exp(-1j * dt * lam)
        Useg = (V * phase) @ V.conj().T
        Pref.append(Useg @ Pref[-1])

    def Htil(k: int, s: float) -> Array:
        """Interaction-picture ``Htil`` at time ``t_{k-1} + s``, per unit delta."""
        lam, V = eigs[k]
        phase = np.exp(1j * s * lam)
        E = (V * phase) @ V.conj().T  # exp(+i H^(k) s)
        inner = E @ dH_list[k] @ E.conj().T
        P = Pref[k]
        return P.conj().T @ inner @ P

    # Omega_unc: H_unc is piecewise constant, so the sup is over intervals.
    norms_dH = [_spectral_norm(np.asarray(dH)) for dH in dH_list]
    w_unc = max(norms_dH)

    # <Htil> = (1/T) sum_k int_0^dt Htil(k, s) ds, in closed form per interval.
    acc = np.zeros((N, N), dtype=complex)
    for k in range(tau):
        lam, V = eigs[k]
        M = _time_average_htil(lam, V, np.asarray(dH_list[k]), dt)
        P = Pref[k]
        acc += P.conj().T @ M @ P
    Havg = acc / T
    w_avg = _spectral_norm(Havg)

    # Omega_avg^dev = sup_t ||Htil(t) - <Htil>||: grid search, then Brent polish.
    def f(k: int, s: float) -> float:
        return _spectral_norm(Htil(k, s) - Havg)

    # Seed grid from the fastest Bohr frequency of H^(k) (cycles per interval).
    cycles = [float(np.ptp(lam)) * dt / (2.0 * np.pi) for lam, _ in eigs]
    n_seed = [
        min(
            max(int(n_dev), 3, int(np.ceil(dev_samples_per_cycle * ck)) + 1),
            int(n_dev_max),
        )
        for ck in cycles
    ]

    def sweep(scale: int, polish: bool) -> tuple[float, float]:
        """Return (best sampled or polished value, Lipschitz shortfall of the grid)."""
        best = 0.0
        gap = 0.0
        for k in range(tau):
            n_grid = min(scale * (n_seed[k] - 1) + 1, int(n_dev_max))
            grid = np.linspace(0.0, dt, n_grid)
            vals = [f(k, s) for s in grid]
            local_best = max(vals)

            # f is Lipschitz in s with L_s = 2 ||H|| ||Hhat||; shortfall <= L_s h / 2.
            L_s = 2.0 * _spectral_norm(np.asarray(H_list[k])) * norms_dH[k]
            gap = max(gap, 0.5 * L_s * dt / (n_grid - 1))

            best_k = local_best
            if polish:
                for i, v in enumerate(vals):
                    interior = (
                        0 < i < n_grid - 1 and v >= vals[i - 1] and v >= vals[i + 1]
                    )
                    if not (interior or v >= local_best):
                        continue
                    a = grid[max(i - 1, 0)]
                    b = grid[min(i + 1, n_grid - 1)]
                    if b <= a:
                        continue
                    res = minimize_scalar(
                        lambda s, k=k: -f(k, s),
                        bounds=(a, b),
                        method="bounded",
                        options={"xatol": 1e-15},
                    )
                    best_k = max(best_k, float(-res.fun))
            best = max(best, best_k)
        return best, gap

    w_dev_sampled, lipschitz_gap = sweep(1, polish=False)

    if not adaptive_dev:
        w_dev = w_dev_sampled
        refinement = 0.0
        dev_converged = False
        scale = 1
    else:
        # Double the grid until successive polished sweeps agree to dev_tol.
        scale = 1
        w_dev, _ = sweep(scale, polish=True)
        dev_converged = False
        while max(n_seed) * scale < n_dev_max:
            scale *= 2
            w_next, _ = sweep(scale, polish=True)
            change = abs(w_next - w_dev) / max(w_next, 1e-300)
            w_dev = max(w_dev, w_next)
            if change <= dev_tol:
                dev_converged = True
                break
        refinement = (w_dev - w_dev_sampled) / w_dev if w_dev > 0 else 0.0
    n_used = min(scale * (max(n_seed) - 1) + 1, int(n_dev_max))
    # Samples per cycle on the grid that was actually used, after the cap.
    final_achieved = [
        (min(scale * (n - 1) + 1, int(n_dev_max)) - 1) / ck if ck > 0 else float("inf")
        for n, ck in zip(n_seed, cycles, strict=True)
    ]
    samples_used = float(min(final_achieved)) if final_achieved else float("inf")
    dev_resolved = bool(samples_used >= dev_samples_per_cycle)

    # Isospectrality: ||Htil(t)|| = ||Hhat^(k)||, which brackets the deviation norm.
    bracket_lo = max(0.0, max(n - w_avg for n in norms_dH))
    bracket_hi = w_unc + w_avg

    # Trajectory class |delta(t)| <= 1: ||<delta Htil>|| <= mean_k ||Hhat^(k)||.
    w_avg_traj = w_tri = float(np.mean(norms_dH))
    w_gram = w_dual = w_dual_lo = float("nan")
    if bounds:
        w_gram = trajectory_gram_bound(H_list, dH_list, dt, gram_pieces)
        w_avg_traj = min(w_avg_traj, w_gram)
        if N == 2:
            w_dual_lo, w_dual = trajectory_dual_bound(H_list, dH_list, dt, dual_grid)
            w_avg_traj = min(w_avg_traj, w_dual)

    traj = {}
    if traj_lower:
        pc, v, _, _ = trajectory_refined(H_list, dH_list, dt, 0.0)
        cand = sign_candidate(pc, v, 0.0)
        om, dev = TrajectoryUpperModel(pc.T, pc.h, pc.lo, pc.hi, [cand]).measures(
            cand, 0.0
        )
        traj = {
            "w_avg_traj_lo": om,
            "w_dev_traj_lo": dev,
            "traj_vector": v,
            "traj_pieces": pc.q,
        }

    return UncertaintyRates(
        **traj,
        w_unc=float(w_unc),
        w_avg=float(w_avg),
        w_dev=float(w_dev),
        T=float(T),
        w_avg_traj=w_avg_traj,
        w_dev_traj=float(w_unc) + w_avg_traj,
        w_dev_certified=float(w_dev_sampled + lipschitz_gap),
        w_dev_refinement=float(refinement),
        w_dev_bracket_lo=float(bracket_lo),
        w_dev_bracket_hi=float(bracket_hi),
        n_dev_used=int(n_used),
        dev_converged=dev_converged,
        dev_cycles_max=float(max(cycles)) if cycles else 0.0,
        dev_samples_per_cycle=samples_used,
        dev_resolved=dev_resolved,
        centred=bool(centred),
        shift=float("nan") if shift is None else float(shift),
        shift_family="mid" if centred else ("const" if shift is not None else ""),
        w_avg_traj_tri=w_tri,
        w_avg_traj_gram=float(w_gram),
        w_avg_traj_dual=float(w_dual),
        w_avg_traj_dual_lo=float(w_dual_lo),
    )


UNCERTAINTIES = ("constant", "trajectory")


def _select_rates(rates: UncertaintyRates, uncertainty: str) -> tuple[float, float]:
    """``(w_avg, w_dev)`` for ``'constant'`` or ``'trajectory'`` uncertainty."""
    if uncertainty not in UNCERTAINTIES:
        raise ValueError(f"uncertainty must be one of {UNCERTAINTIES}")
    if uncertainty == "constant":
        return rates.w_avg, rates.w_dev
    if not (np.isfinite(rates.w_avg_traj) and np.isfinite(rates.w_dev_traj)):
        raise ValueError("trajectory rates unavailable; recompute uncertainty_rates()")
    return rates.w_avg_traj, rates.w_dev_traj


def time_bandwidth(
    rates: UncertaintyRates, delta: float, uncertainty: str = "constant"
) -> float:
    """Time-bandwidth product ``T*Omega_bnd`` at perturbation size ``delta``.

    Parameters
    ----------
    rates :
        Output of :func:`uncertainty_rates`.
    delta :
        Perturbation size (constant value, or sup-norm for ``'trajectory'``).
    uncertainty :
        ``'constant'`` or ``'trajectory'``.

    Returns
    -------
    float
        ``sqrt(T^2 w_unc w_dev delta^2 + 4 T w_avg |delta|)``.
    """
    w_avg, w_dev = _select_rates(rates, uncertainty)
    d = abs(float(delta))
    a = rates.T**2 * rates.w_unc * w_dev
    b = 4.0 * rates.T * w_avg
    return float(np.sqrt(a * d * d + b * d))


def fidelity_bound(T_omega_bnd: float) -> float:
    """Fidelity lower bound ``F_lb`` for a given ``T*Omega_bnd``.

    Parameters
    ----------
    T_omega_bnd :
        Non-negative time-bandwidth product.

    Returns
    -------
    float
        ``F_lb`` in ``[0, 1]``; ``0`` from :data:`T_OMEGA_MAX` on.
    """
    y = float(T_omega_bnd)
    if y < 0:
        raise ValueError("T_omega_bnd must be non-negative")
    if y >= T_OMEGA_MAX:
        return 0.0
    return float(max(1.0 - 0.5 * (np.exp((y / 2.0) ** 2) - 1.0) ** 2, 0.0))


def fidelity_bound_at(
    rates: UncertaintyRates, delta: float, uncertainty: str = "constant"
) -> float:
    """Fidelity lower bound ``F_lb`` at perturbation size ``delta``.

    Parameters and ``uncertainty`` as in :func:`time_bandwidth`.
    """
    return fidelity_bound(time_bandwidth(rates, delta, uncertainty))


ABSORPTIONS = ("angular", "additive")


def effective_threshold(
    FT: float, nominal_error: float = 0.0, absorption: str = "angular"
) -> float:
    """Threshold on the achieved-gate fidelity implied by ``F_T`` on the target.

    Bound refers to the achieved nominal gate; margin to the target.
    ``'angular'``: ``cos(arccos F_T - arccos(1 - eps_0))``, sufficient.
    ``'additive'``: ``F_T + eps_0``, not sufficient.

    Parameters
    ----------
    FT :
        Fidelity threshold ``F_T`` in ``(0, 1)``.
    nominal_error :
        Nominal error ``eps_0 = 1 - F_0`` in ``[0, 1]``.
    absorption :
        ``'angular'`` (default) or ``'additive'``.

    Returns
    -------
    float
        Effective threshold ``F_eff``; ``1.0`` when the nominal angle
        exhausts the budget (nothing is certifiable).
    """
    if not (0.0 < FT < 1.0):
        raise ValueError("FT must satisfy 0 < FT < 1")
    if not (0.0 <= nominal_error <= 1.0):
        raise ValueError("nominal_error must satisfy 0 <= nominal_error <= 1")
    if absorption not in ABSORPTIONS:
        raise ValueError(
            f"Unknown absorption={absorption!r}; expected one of {ABSORPTIONS}"
        )
    if absorption == "additive":
        return float(min(FT + nominal_error, 1.0))
    theta_T = np.arccos(FT)
    theta_nom = np.arccos(1.0 - nominal_error)
    if theta_nom >= theta_T:
        return 1.0
    return float(np.cos(theta_T - theta_nom))


def threshold_time_bandwidth(
    FT: float, nominal_error: float = 0.0, absorption: str = "angular"
) -> float:
    """``T*Omega_bnd`` at which ``F_lb`` equals ``F_eff``.

    Parameters
    ----------
    FT, nominal_error, absorption :
        As in :func:`effective_threshold`.

    Returns
    -------
    float
        ``2 sqrt(ln(1 + sqrt(2 (1 - F_eff))))``; ``0.0`` when ``F_eff >= 1``.
    """
    F_eff = effective_threshold(FT, nominal_error, absorption)
    eps = 1.0 - F_eff
    if eps <= 0.0:
        return 0.0
    return float(2.0 * np.sqrt(np.log(1.0 + np.sqrt(2.0 * eps))))


def margin(
    rates: UncertaintyRates,
    FT: float,
    nominal_error: float = 0.0,
    absorption: str = "angular",
    uncertainty: str = "constant",
) -> float:
    """Perturbation margin M^K (or M^K_tv) implied by the bound.

    ``'constant'`` certifies constant ``|delta| <= M^K`` only, not a
    sup-norm time-varying margin. ``'trajectory'`` certifies every
    measurable ``|delta(t)| <= M^K_tv``.

    Parameters
    ----------
    rates :
        Output of :func:`uncertainty_rates`.
    FT, nominal_error, absorption :
        As in :func:`effective_threshold`.
    uncertainty :
        ``'constant'`` (default) or ``'trajectory'``.

    Returns
    -------
    float
        Largest ``|delta|`` with ``F_lb >= F_eff``; ``0.0`` if none, ``inf``
        if the structure does not enter the bound.
    """
    w_avg, w_dev = _select_rates(rates, uncertainty)
    y = threshold_time_bandwidth(FT, nominal_error, absorption)
    if y <= 0.0:
        return 0.0
    a = rates.T**2 * rates.w_unc * w_dev
    b = 4.0 * rates.T * w_avg
    y2 = y * y
    if a <= 0.0 and b <= 0.0:
        return float("inf")
    # Rationalised positive root of a m^2 + b m = y2; stable also when a ~ 0.
    return float(2.0 * y2 / (b + np.sqrt(b * b + 4.0 * a * y2)))


# --- The margin-maximising scalar shift -------------------------------------


def time_averaged_structure(H_list: HList, dH_list: HList, dt: float) -> Array:
    """``<Htil> = T^-1 int_0^T U_0(t)' Hhat(t) U_0(t) dt`` in closed form.

    The same arithmetic as the ``w_avg`` step of :func:`uncertainty_rates`.
    """
    tau = len(H_list)
    N = np.asarray(H_list[0]).shape[0]
    P = np.eye(N, dtype=complex)
    acc = np.zeros((N, N), dtype=complex)
    for k in range(tau):
        lam, V = np.linalg.eigh(H_list[k])
        M = _time_average_htil(lam, V, np.asarray(dH_list[k]), dt)
        acc += P.conj().T @ M @ P
        P = (V * np.exp(-1j * dt * lam)) @ V.conj().T @ P
    return acc / (tau * dt)


def _eig_range(A: Array) -> tuple[float, float]:
    A = np.asarray(A, dtype=complex)
    lam = np.linalg.eigvalsh(0.5 * (A + A.conj().T))
    return float(lam[0]), float(lam[-1])


def _margin_value(T: float, w_unc: float, w_avg: float, w_dev: float, y: float):
    """M^K from rates and the threshold ``T Omega_bnd`` ``y`` (as :func:`margin`)."""
    if y <= 0.0:
        return 0.0
    a = T**2 * w_unc * w_dev
    b = 4.0 * T * w_avg
    y2 = y * y
    if a <= 0.0 and b <= 0.0:
        return float("inf")
    return float(2.0 * y2 / (b + np.sqrt(b * b + 4.0 * a * y2)))


@dataclass
class ShiftModel:
    """The Kosut measures of ``Hhat^(k) - d I`` as functions of a constant ``d``.

    ``lo``, ``hi``: per-interval extreme eigenvalues of the (Hermitian)
    structures, so ``||Hhat^(k) - d I||_2 = max(hi_k - d, d - lo_k)``.
    ``avg_lo``, ``avg_hi``: those of ``<Htil>``, so
    ``w_avg(d) = max(avg_hi - d, d - avg_lo)``. ``w_dev`` is invariant
    under a constant shift. ``gram`` and ``dual`` evaluate the trajectory
    bounds at ``d``.
    """

    T: float
    lo: Array
    hi: Array
    avg_lo: float
    avg_hi: float
    w_dev: float
    gram: GramModel | None = None
    dual: DualModel | None = None

    def norms(self, d: float) -> Array:
        """``||Hhat^(k) - d I||_2`` per interval."""
        return np.maximum(self.hi - d, d - self.lo)

    def w_unc(self, d: float) -> float:
        return float(np.max(self.norms(d)))

    def w_avg(self, d: float) -> float:
        return float(max(self.avg_hi - d, d - self.avg_lo))

    def w_avg_traj(self, d: float) -> float:
        """Smallest of the triangle, Gram and dual bounds at ``d``."""
        w = float(np.mean(self.norms(d)))
        if self.gram is not None:
            w = min(w, self.gram.value(d))
        if self.dual is not None:
            w = min(w, self.dual.value(d))
        return w

    def margin(self, d: float, y: float, uncertainty: str = "constant") -> float:
        """M^K (or M^K_tv) at shift ``d`` for the threshold ``T Omega_bnd = y``."""
        w_unc = self.w_unc(d)
        if uncertainty == "constant":
            return _margin_value(self.T, w_unc, self.w_avg(d), self.w_dev, y)
        if uncertainty != "trajectory":
            raise ValueError(f"uncertainty must be one of {UNCERTAINTIES}")
        w_traj = self.w_avg_traj(d)
        return _margin_value(self.T, w_unc, w_traj, w_unc + w_traj, y)

    def interval(self) -> tuple[float, float]:
        """Shifts outside this interval only increase every measure."""
        return (
            float(min(np.min(self.lo), self.avg_lo)),
            float(max(np.max(self.hi), self.avg_hi)),
        )


def shift_model(
    H_list: HList,
    dH_list: HList,
    dt: float,
    w_dev: float,
    gram_pieces: int = GRAM_PIECES,
    dual_grid: int = DUAL_GRID,
    bounds: bool = True,
) -> ShiftModel:
    """Build the :class:`ShiftModel` of the structures ``dH_list``.

    ``w_dev`` is supplied (from :func:`uncertainty_rates`, or an
    enclosure). ``bounds=False`` skips the Gram and dual models.
    """
    ranges = [_eig_range(A) for A in dH_list]
    avg = time_averaged_structure(H_list, dH_list, dt)
    avg_lo, avg_hi = _eig_range(avg)
    gram = dual = None
    if bounds:
        gram = gram_model(H_list, dH_list, dt, gram_pieces)
        if np.asarray(H_list[0]).shape == (2, 2):
            dual = dual_model(H_list, dH_list, dt, dual_grid)
    return ShiftModel(
        T=len(H_list) * dt,
        lo=np.array([r[0] for r in ranges]),
        hi=np.array([r[1] for r in ranges]),
        avg_lo=avg_lo,
        avg_hi=avg_hi,
        w_dev=float(w_dev),
        gram=gram,
        dual=dual,
    )


#: Grid points and golden-section steps of :func:`maximise_scalar`.
SHIFT_GRID = 401
SHIFT_GOLDEN = 100


def maximise_scalar(f, lo: float, hi: float, extra=(), n: int = SHIFT_GRID):
    """Deterministic maximiser of ``f`` on ``[lo, hi]``, for a unimodal ``f``.

    Evaluates ``f`` on ``n`` equally spaced points and the ``extra``
    candidates. Then refines the best grid cell by ``SHIFT_GOLDEN``
    golden-section steps. Returns ``(x, f(x))``, the best point evaluated.
    On ties the first point wins: grid before extras before refinement.
    """
    if not hi > lo:
        hi = lo
    pts = list(np.linspace(lo, hi, n)) if hi > lo else [lo]
    vals = [f(x) for x in pts]
    i = int(np.argmax(vals))
    best_x, best_v = float(pts[i]), float(vals[i])
    for x in extra:
        v = f(float(x))
        if v > best_v:
            best_x, best_v = float(x), float(v)
    if len(pts) > 1:
        a = float(pts[max(i - 1, 0)])
        b = float(pts[min(i + 1, len(pts) - 1)])
        r = (np.sqrt(5.0) - 1.0) / 2.0
        c, e = b - r * (b - a), a + r * (b - a)
        fc, fe = f(c), f(e)
        for _ in range(SHIFT_GOLDEN):
            if fc >= fe:
                b, e, fe = e, c, fc
                c = b - r * (b - a)
                fc = f(c)
            else:
                a, c, fc = c, e, fe
                e = a + r * (b - a)
                fe = f(e)
        for x, v in ((c, fc), (e, fe)):
            if v > best_v:
                best_x, best_v = float(x), float(v)
    return best_x, best_v


def choose_shift(model: ShiftModel, y: float, uncertainty: str, extra=()):
    """``(d, M)``: the constant shift maximising the margin of ``model``.

    ``0`` and ``extra`` are always candidates. The result is never worse
    than any of them.
    """
    lo, hi = model.interval()
    return maximise_scalar(
        lambda d: model.margin(d, y, uncertainty), lo, hi, extra=(0.0,) + tuple(extra)
    )


def shifted_rates(
    H_list: HList,
    dH_list: HList,
    dt: float,
    FT: float,
    nominal_error: float = 0.0,
    absorption: str = "angular",
    gram_pieces: int = GRAM_PIECES,
    dual_grid: int = DUAL_GRID,
    classes: Sequence[str] = UNCERTAINTIES,
    **sweep,
) -> dict[str, UncertaintyRates]:
    """Rates at the scalar shift that maximises M^K, one per uncertainty class.

    Any scalar shift of the structure is a global phase, so every choice
    is a valid bound; the largest margin is the fair one. Families:
    ``Hhat^(k) - d I`` (``'const'``: raw structure ``d = 0`` and, when
    spectral centres agree on every interval, mid-spectrum centring);
    otherwise also ``Hhat^(k) - c_k I - d I`` (``'mid'``). Over ``d`` the
    measures are explicit (:class:`ShiftModel`; ``w_dev`` invariant).
    :func:`choose_shift` maximises the margin; rates are recomputed at
    the chosen shift. Recomputed ``w_dev`` must match the unshifted value
    to ``1e-9`` (else ArithmeticError). Never worse than the raw
    structure or mid-spectrum centring.

    ``sweep`` goes to :func:`uncertainty_rates`. ``classes`` selects
    uncertainty classes (default both). Returns
    ``{'constant': rates, 'trajectory': rates}`` (selected keys), each
    with ``shift`` and ``shift_family`` set.
    """
    y = threshold_time_bandwidth(FT, nominal_error, absorption)
    mids = [spectral_centre(A) for A in dH_list]
    uniform = len(set(mids)) == 1
    families = [("const", [np.asarray(A, dtype=complex) for A in dH_list])]
    if not uniform:
        families.append(("mid", centre_structures(dH_list)))
    kw = dict(sweep, gram_pieces=gram_pieces, dual_grid=dual_grid)
    base, models = {}, {}
    for name, S in families:
        base[name] = uncertainty_rates(H_list, S, dt, shift=0.0, **kw)
        models[name] = shift_model(
            H_list, S, dt, base[name].w_dev, gram_pieces, dual_grid
        )
    for cls in classes:
        if cls not in UNCERTAINTIES:
            raise ValueError(f"uncertainty must be one of {UNCERTAINTIES}")
    out = {}
    for cls in classes:
        best = None
        for name, _ in families:
            extra = (mids[0],) if (name == "const" and uniform) else ()
            d, m = choose_shift(models[name], y, cls, extra)
            if best is None or m > best[2]:
                best = (name, d, m)
        name, d, _ = best
        S = dict(families)[name]
        rates = uncertainty_rates(H_list, S, dt, shift=d, **kw)
        ref = base[name]
        tol = 1e-9 * max(ref.w_dev, ref.w_unc, rates.w_unc)
        if abs(rates.w_dev - ref.w_dev) > tol:
            raise ArithmeticError(
                f"w_dev changed under a constant shift: {ref.w_dev!r} -> {rates.w_dev!r}"
            )
        rates.shift_family = name
        out[cls] = rates
    return out


def klr_radius_fn(build_H_list, dH_list: HList, dt: float, FT: float, **kw):
    """KLR safe radius on the ray ``s``, recomputed at each centre.

    At centre ``s`` with fidelity ``F`` (trace amplitude, or worst-case
    amplitude for worst-case continuation) the nominal Hamiltonians are
    ``build_H_list(s)``; structures unchanged. The theorem bounds fidelity
    relative to the achieved gate at ``s``, so the radius is constant-class
    ``M^K`` there, nominal error ``1 - F`` absorbed angularly, at the
    margin-maximising scalar shift (:func:`shifted_rates`). ``M^K``
    certifies ``|delta| <= M^K`` on both sides of the centre. ``kw`` goes
    to :func:`shifted_rates`.

    Returns
    -------
    callable
        ``radius(F, s)`` for ``iterative_margin(safe_radius_at_fn=...)``.
    """

    def radius(F: float, s: float) -> float:
        if not F > FT:
            return 0.0
        eps = max(0.0, 1.0 - float(F))
        rates = shifted_rates(
            build_H_list(s),
            dH_list,
            dt,
            FT,
            nominal_error=eps,
            classes=("constant",),
            **kw,
        )["constant"]
        return margin(rates, FT, nominal_error=eps)

    return radius


# --- The upper end of M^K_tv: lower bounds on the trajectory measures --------
#
# Sign pattern e(t) in {-1, 1}: X_e = T^-1 int e(t) A(t) dt, A(t) the
# interaction-picture structure shifted by -d I. Theorem 1 certifies
# delta = m e only if m <= R(e), root of
# m^2 T^2 Omega_unc(e) Omega_dev(e) + 4 T m Omega_avg(e) = y^2, so
# m* = inf_{|e| <= 1} R(e) satisfies m* <= R(e) for every admissible e.
# R decreases in each measure: lower bounds on the measures of one e
# give an upper bound on m*. For |e| = 1,
# Omega_unc(e) = max_k ||Hhat_k - d I||_2 =: w_unc(d), and unit w:
#   Omega_avg(e) = ||X_e||_2 >= |<w|X_e|w>|                                 (1)
#   Omega_dev(e) >= |<w|A(t)|w> - d| + |<w|X_e|w>|                          (2)
# (2) flips e on a piece of width eta around t with the aligning sign.
# That changes X_e and the averaged measure by at most 2 eta w_unc(d) / T,
# so R(e_eta) is bounded by R(bounds (1), (2)) as eta -> 0, and m* is at
# most that bound. t is a piece midpoint, where A is continuous, so (2)
# holds for the supremum and the essential supremum alike. Quadratic
# forms are exact on pieces: for any partition P,
# <w|X_e|w> = T^-1 sum_P e_P int_P <w|A|w> dt when e is constant on each P,
# and int_P <w|A|w> dt has a closed form in the eigenbasis of H_k.


#: Pieces per control interval of the first trajectory lower-bound pass.
TRAJ_PIECES = 16
#: Most pieces per control interval of the refinement.
TRAJ_PIECES_MAX = 256
#: Largest Bohr phase (radians) one piece may advance (trajectory_piece_count).
TRAJ_PHASE = 0.125
#: Intervals whose start eigenvectors seed the ascent; quasi-random seeds.
TRAJ_START_INTERVALS = 8
TRAJ_QUASI_STARTS = 4
#: Iteration cap of one ascent (it stops at a fixed sign pattern).
TRAJ_ASCENT_ITER = 200
#: (midpoint, sign) pairs whose top eigenvectors enter the deviation bound.
TRAJ_DEV_VECTORS = 4
#: Initial cells, relative tolerance and leaf cap of the supremum over shifts.
TRAJ_CELLS = 32
TRAJ_CELL_RTOL = 1e-6
TRAJ_CELL_MAX = 4096
#: Rounds that add a sign candidate at the maximising shift.
TRAJ_SHIFT_ROUNDS = 3
#: Fractional parts of multiples of these give the quasi-random seeds.
_QUASI = (0.6180339887498949, 0.7548776662466927)
#: Relative tie tolerance of the ascent's choices. Eigenvalues within it
#: of an extreme eigenvalue form its eigenspace. That eigenspace basis is
#: engine-dependent, so a fixed reference vector is projected onto it. A
#: piece average within it (times the structure scale) of the shift takes
#: the sign +1. Deviation norms within it (times the largest) count as
#: equal. Any choice is a valid bound. The tolerance makes the choice the
#: same in every engine.
TRAJ_TIE = 1e-9


@dataclass
class TrajectoryPieces:
    """Interaction-picture data of the structures on ``q`` pieces per interval.

    Eigenbasis ``H_k = V_k diag(lam_k) V_k'``:
    ``A(t_{k-1} + s) = Y(s)' Sp_k Y(s)``,
    ``Y(s) = diag(conj d(s)) W_k``, ``d(s) = exp(i lam_k s)``,
    ``W_k = V_k' P_{k-1}``, ``Sp_k = V_k' S_k V_k``. Piece ``i`` of
    interval ``k`` is ``[i h, (i + 1) h]``, ``h = dt / q``, and
    ``int_piece A = Y(i h)' K_k Y(i h)``,
    ``K_k = Sp_k o (h exp(i Z) sin(Z) / Z)``,
    ``Z_mn = h (lam_m - lam_n) / 2`` (``o`` entrywise). For ``w`` with
    ``y = W_k w``, ``z = conj d(s) o y``: ``<w|A|w> = z' Sp_k z``.
    ``lo``, ``hi``: extreme eigenvalues of each ``S_k``.
    """

    T: float
    dt: float
    q: int
    h: float
    N: int
    W: list
    K: list
    Sp: list
    lam: list
    lo: Array
    hi: Array

    @property
    def n_pieces(self) -> int:
        return len(self.W) * self.q

    @property
    def sign_tol(self) -> float:
        """Tie tolerance of the sign rule: ``TRAJ_TIE`` times the largest
        eigenvalue magnitude of the structures."""
        return TRAJ_TIE * float(max(np.max(np.abs(self.lo)), np.max(np.abs(self.hi))))

    def _conj_phase(self, k: int, offset: float) -> Array:
        """``conj d(i h + offset)`` for the ``q`` pieces, ``(q, N)``."""
        s = np.arange(self.q) * self.h + offset
        return np.exp(-1j * s[:, None] * self.lam[k][None, :])

    def _stacked(self):
        """Cached ``(W, K, Sp, phase at starts, phase at midpoints)``, stacked."""
        if not hasattr(self, "_stack"):
            tau = len(self.W)
            self._stack = (
                np.array(self.W),
                np.array(self.K),
                np.array(self.Sp),
                np.array([self._conj_phase(k, 0.0) for k in range(tau)]),
                np.array([self._conj_phase(k, 0.5 * self.h) for k in range(tau)]),
            )
        return self._stack

    def forms(self, w: Array) -> tuple[Array, Array]:
        """``(G, a)``: ``int_P <w|A|w>`` per piece, ``<w|A|w>`` at its midpoint."""
        W, K, Sp, ph0, phm = self._stacked()
        y = (W @ w)[:, None, :]
        Z = ph0 * y
        G = np.real(np.sum(Z.conj() * (Z @ np.transpose(K, (0, 2, 1))), 2))
        Z = phm * y
        a = np.real(np.sum(Z.conj() * (Z @ np.transpose(Sp, (0, 2, 1))), 2))
        return G.reshape(-1), a.reshape(-1)

    def x_matrix(self, e: Array) -> tuple[Array, float]:
        """``(T^-1 sum_P e_P int_P A, T^-1 h sum_P e_P)``: ``X_e(d)`` is
        ``X - d L I``."""
        W, K, _, ph0, _ = self._stacked()
        E = e.reshape(len(self.W), self.q)
        phi = np.conj(np.transpose(ph0, (0, 2, 1))) @ (E[:, :, None] * ph0)
        X = np.sum(np.conj(np.transpose(W, (0, 2, 1))) @ (K * phi) @ W, 0)
        X = 0.5 * (X + X.conj().T) / self.T
        return X, float(self.h * np.sum(e) / self.T)

    def mid_matrices(self, k: int) -> Array:
        """``A`` at the ``q`` piece midpoints of interval ``k``, ``(q, N, N)``."""
        Y = self._conj_phase(k, 0.5 * self.h)[:, :, None] * self.W[k][None, :, :]
        out = np.conj(np.transpose(Y, (0, 2, 1))) @ self.Sp[k] @ Y
        return 0.5 * (out + np.conj(np.transpose(out, (0, 2, 1))))

    def start_matrix(self, k: int) -> Array:
        """``A`` at the start of interval ``k``."""
        A = self.W[k].conj().T @ self.Sp[k] @ self.W[k]
        return 0.5 * (A + A.conj().T)


def trajectory_pieces(
    H_list: HList, S_list: HList, dt: float, q: int = TRAJ_PIECES
) -> TrajectoryPieces:
    """Build the :class:`TrajectoryPieces` of the structures ``S_list``."""
    tau = len(H_list)
    N = np.asarray(H_list[0]).shape[0]
    h = dt / q
    P = np.eye(N, dtype=complex)
    W, K, Sp, lams, lo, hi = [], [], [], [], [], []
    for k in range(tau):
        H = np.asarray(H_list[k], dtype=complex)
        S = np.asarray(S_list[k], dtype=complex)
        lam, V = np.linalg.eigh(H)
        Z = 0.5 * h * (lam[:, None] - lam[None, :])
        zero = Z == 0.0
        sinc = np.where(zero, 1.0, np.sin(Z) / np.where(zero, 1.0, Z))
        sp = V.conj().T @ S @ V
        W.append(V.conj().T @ P)
        Sp.append(sp)
        K.append(sp * (h * np.exp(1j * Z) * sinc))
        lams.append(lam)
        ev = np.linalg.eigvalsh(0.5 * (S + S.conj().T))
        lo.append(float(ev[0]))
        hi.append(float(ev[-1]))
        P = (V * np.exp(-1j * dt * lam)) @ V.conj().T @ P
    return TrajectoryPieces(
        T=tau * dt,
        dt=dt,
        q=q,
        h=h,
        N=N,
        W=W,
        K=K,
        Sp=Sp,
        lam=lams,
        lo=np.array(lo),
        hi=np.array(hi),
    )


def _trajectory_signs(G: Array, h: float, d: float, tol: float = 0.0) -> Array:
    """The sign rule ``e_P = 1`` where ``G_P / h >= d - tol``, else ``-1``."""
    return np.where(G / h >= d - tol, 1.0, -1.0)


def _reference_vectors(N: int) -> list[Array]:
    """The quasi-random unit vectors of :func:`trajectory_starts`, then the
    unit basis vectors. These fixed vectors are projected onto
    eigenspaces."""
    idx = np.arange(1, N + 1, dtype=float)
    out = []
    for r in range(1, TRAJ_QUASI_STARTS + 1):
        w = (np.mod(idx * r * _QUASI[0], 1.0) - 0.5) + 1j * (
            np.mod(idx * r * _QUASI[1], 1.0) - 0.5
        )
        out.append(w / np.linalg.norm(w))
    return out + list(np.eye(N, dtype=complex))


def _extreme_vectors(M: Array, which: str = "abs", count: int = 1) -> list[Array]:
    """Up to ``count`` unit vectors of the extreme eigenspace (see
    :func:`_extreme_vector`). The normalised projections of the reference
    vectors whose projections have norm at least 1e-3, in order, at most
    the dimension of the eigenspace."""
    lam, Q = np.linalg.eigh(0.5 * (M + M.conj().T))
    tol = TRAJ_TIE * max(abs(lam[0]), abs(lam[-1]))
    if which == "abs":
        which = "top" if lam[-1] >= -lam[0] - tol else "bottom"
    mask = lam >= lam[-1] - tol if which == "top" else lam <= lam[0] + tol
    S = Q[:, mask]
    out = []
    for r in _reference_vectors(len(lam)):
        proj = S @ (S.conj().T @ r)
        n = float(np.linalg.norm(proj))
        if n >= 1e-3:
            out.append(proj / n)
            if len(out) >= min(count, S.shape[1]):
                return out
    return out or [S[:, 0]]


def _extreme_vector(M: Array, which: str = "abs") -> Array:
    """A unit vector of the extreme eigenspace of the Hermitian part of ``M``.

    ``which``: ``'top'`` (largest eigenvalue), ``'bottom'`` (smallest) or
    ``'abs'`` (largest magnitude: ``'top'`` unless ``-lam_min`` exceeds
    ``lam_max`` by more than the tie tolerance). Eigenvalues within
    ``TRAJ_TIE max|lam|`` of the extreme span its eigenspace. The result
    is the normalised projection onto it of the first reference vector
    (:func:`_reference_vectors`) whose projection has norm at least 1e-3.
    It therefore does not depend on the eigensolver's basis of a
    degenerate space.
    """
    return _extreme_vectors(M, which, 1)[0]


def trajectory_ascent(pc: TrajectoryPieces, d: float, v0: Array):
    """Alternating ascent of ``<v|X_e(d)|v>`` over unit ``v`` and signs ``e``.

    From ``v0``: ``e`` is the sign rule of ``int_P <v|A - d I|v>`` (ties,
    within :attr:`TrajectoryPieces.sign_tol`, to +1). ``v`` is the extreme
    eigenvector (largest magnitude, :func:`_extreme_vector`) of
    ``X_e(d)``. Repeat until ``e`` is unchanged (at most
    :data:`TRAJ_ASCENT_ITER` times). Returns ``(v, e, value)`` with
    ``value = T^-1 sum_P |int_P <v|A - d I|v>|`` (signs by the rule).
    That value is a lower bound on ``T^-1 int |<v|A - d I|v>|`` and hence
    on the trajectory ``Omega_avg``.
    """
    N, tol = pc.N, pc.sign_tol
    G, _ = pc.forms(v0)
    e = _trajectory_signs(G, pc.h, d, tol)
    v = v0
    for _ in range(TRAJ_ASCENT_ITER):
        X, L = pc.x_matrix(e)
        v = _extreme_vector(X - d * L * np.eye(N))
        G, _ = pc.forms(v)
        e_new = _trajectory_signs(G, pc.h, d, tol)
        same = np.array_equal(e_new, e)
        e = e_new
        if same:
            break
    value = float(np.sum(e * (G - d * pc.h))) / pc.T
    return v, e, value


def trajectory_starts(pc: TrajectoryPieces) -> list[Array]:
    """Deterministic start vectors of :func:`trajectory_ascent`.

    First, unit vectors of the top and bottom eigenspaces of ``<A>``.
    Also of ``A`` at the start of up to :data:`TRAJ_START_INTERVALS`
    evenly spaced intervals (``floor(i (tau - 1) / (n - 1))``). Those
    vectors come from :func:`_extreme_vectors`, up to
    :data:`TRAJ_QUASI_STARTS` from a degenerate space. Then
    :data:`TRAJ_QUASI_STARTS` quasi-random vectors with entries
    ``frac(n r g1) - 1/2 + i (frac(n r g2) - 1/2)``, ``n = 1..N``,
    ``r = 1, 2, ...``, normalised.
    """
    tau = len(pc.W)
    X, _ = pc.x_matrix(np.ones(pc.n_pieces))
    mats = [X]
    n = min(tau, TRAJ_START_INTERVALS)
    ks = [0] if n == 1 else [int(np.floor(i * (tau - 1) / (n - 1))) for i in range(n)]
    mats += [pc.start_matrix(k) for k in ks]
    out = []
    for A in mats:
        for which in ("top", "bottom"):
            out += _extreme_vectors(A, which, TRAJ_QUASI_STARTS)
    return out + _reference_vectors(pc.N)[:TRAJ_QUASI_STARTS]


def trajectory_best(pc: TrajectoryPieces, d: float, starts=None):
    """Best :func:`trajectory_ascent` over the starts (the first on ties)."""
    best = None
    for v0 in trajectory_starts(pc) if starts is None else starts:
        res = trajectory_ascent(pc, d, v0)
        if best is None or res[2] > best[2]:
            best = res
    return best


def trajectory_piece_count(
    H_list: HList,
    dt: float,
    pieces: int = TRAJ_PIECES,
    pieces_max: int = TRAJ_PIECES_MAX,
    phase: float = TRAJ_PHASE,
) -> int:
    """Pieces per interval: ``pieces`` doubled until every piece advances the
    largest Bohr phase ``max_k (lam_max - lam_min)(H_k) h`` by at most
    ``phase`` radians, or ``pieces_max`` is reached.

    A sign change of ``<v|A|v>`` inside a piece costs ``|int_P g|`` less
    than ``int_P |g|``. The loss per crossing falls with ``h^2``. Fixing
    the count from the data, rather than from a convergence test on the
    value, makes it the same in every engine.
    """
    w = max(float(np.ptp(np.linalg.eigvalsh(np.asarray(H)))) for H in H_list) * dt
    q = int(pieces)
    while q < pieces_max and w / q > phase:
        q *= 2
    return q


def trajectory_refined(
    H_list: HList,
    S_list: HList,
    dt: float,
    d: float,
    pieces: int = TRAJ_PIECES,
    pieces_max: int = TRAJ_PIECES_MAX,
    phase: float = TRAJ_PHASE,
):
    """Ascent at shift ``d``: the best start on ``pieces`` pieces per
    interval, then one ascent from its ``v`` on the pieces of
    :func:`trajectory_piece_count` (if more). Returns ``(pc, v, e, value)``.
    """
    pc = trajectory_pieces(H_list, S_list, dt, pieces)
    v, e, value = trajectory_best(pc, d)
    q = trajectory_piece_count(H_list, dt, pieces, pieces_max, phase)
    if q != pc.q:
        pc = trajectory_pieces(H_list, S_list, dt, q)
        v, e, value = trajectory_ascent(pc, d, v)
    return pc, v, e, value


def trajectory_dev_vectors(pc: TrajectoryPieces, C: Array, d: float):
    """Top eigenvectors of ``s (A(t_j) - d I) - C`` at the largest norms.

    Over all piece midpoints ``t_j`` and ``s = +1, -1`` (in that order),
    take the :data:`TRAJ_DEV_VECTORS` largest spectral norms. Norms within
    ``TRAJ_TIE`` of the largest, relative, are equal. Ties: earlier ``j``,
    then ``s = +1``. The vectors come from :func:`_extreme_vector`.
    Returns ``(vectors, largest norm)``. The norm is the floating
    spectral-norm form of bound (2).
    """
    N = pc.N
    norms = []
    for k in range(len(pc.W)):
        B = pc.mid_matrices(k) - d * np.eye(N)[None, :, :]
        for si, s in enumerate((1.0, -1.0)):
            ev = np.linalg.eigvalsh(s * B - C[None, :, :])
            nrm = np.maximum(ev[:, -1], -ev[:, 0])
            for i in range(pc.q):
                norms.append((float(nrm[i]), k * pc.q + i, si))
    top = max(n for n, _, _ in norms)
    scale = top if top > 0 else 1.0
    rows = sorted((-np.floor(n / scale / TRAJ_TIE), j, si) for n, j, si in norms)
    out = []
    for _, j, si in rows[:TRAJ_DEV_VECTORS]:
        k, i = divmod(j, pc.q)
        B = pc.mid_matrices(k)[i] - d * np.eye(N)
        s = 1.0 if si == 0 else -1.0
        out.append(_extreme_vector(s * B - C))
    return out, top


@dataclass
class TrajectoryCandidate:
    """One sign pattern of the upper end of ``M^K_tv`` and its unit vectors.

    ``rule``: ``'sign'`` (``e_P = 1`` where
    ``ratio_P = int_P <v|A|v> / h >= d - tol``, else ``-1``) or ``'one'``
    (``e = 1``, the constant class). ``vectors`` ``(m, N)``. ``G``
    ``(m, n_pieces)``: their piece integrals of the unshifted structure.
    ``amax``, ``amin``: their largest and smallest midpoint values
    ``<w|A(t_j)|w>`` at the midpoints ``jmax``, ``jmin``. ``d_ref``: the
    shift the candidate was built at.
    """

    rule: str
    ratio: Array
    vectors: Array
    G: Array
    amax: Array
    amin: Array
    jmax: Array
    jmin: Array
    d_ref: float
    tol: float = 0.0

    def signs(self, d: float) -> Array:
        if self.rule == "one":
            return np.ones(self.G.shape[1])
        return np.where(self.ratio >= d - self.tol, 1.0, -1.0)


def _candidate(pc: TrajectoryPieces, rule: str, head: list, C: Array, d: float):
    vecs = list(head) + trajectory_dev_vectors(pc, C, d)[0]
    G, amax, amin, jmax, jmin = [], [], [], [], []
    for w in vecs:
        g, a = pc.forms(w)
        G.append(g)
        jmax.append(int(np.argmax(a)))
        jmin.append(int(np.argmin(a)))
        amax.append(float(a[jmax[-1]]))
        amin.append(float(a[jmin[-1]]))
    G = np.array(G)
    ratio = G[0] / pc.h if rule == "sign" else np.zeros(0)
    return TrajectoryCandidate(
        rule=rule,
        ratio=ratio,
        vectors=np.array(vecs),
        G=G,
        amax=np.array(amax),
        amin=np.array(amin),
        jmax=np.array(jmax),
        jmin=np.array(jmin),
        d_ref=float(d),
        tol=pc.sign_tol,
    )


def sign_candidate(pc: TrajectoryPieces, v: Array, d: float) -> TrajectoryCandidate:
    """The ``'sign'`` candidate of ``v`` at ``d``: ``v`` and the deviation
    vectors of ``X_e(d)``, ``e`` the sign rule of ``v`` at ``d``."""
    G, _ = pc.forms(v)
    e = _trajectory_signs(G, pc.h, d, pc.sign_tol)
    X, L = pc.x_matrix(e)
    return _candidate(pc, "sign", [v], X - d * L * np.eye(pc.N), d)


def one_candidate(pc: TrajectoryPieces, d: float) -> TrajectoryCandidate:
    """The ``'one'`` candidate: the extreme eigenvectors of ``<A>`` and the
    deviation vectors of ``<A> - d I``."""
    X, _ = pc.x_matrix(np.ones(pc.n_pieces))
    head = [_extreme_vector(X, "top"), _extreme_vector(X, "bottom")]
    return _candidate(pc, "one", head, X - d * np.eye(pc.N), d)


@dataclass
class TrajectoryUpperModel:
    """Upper bounds on the trajectory radius ``m*(d)`` of one shift family.

    At a shift ``d`` (structures ``S_k - d I``) each candidate gives
    ``c_w(d) = T^-1 (sum_P e_P G_wP - d h sum_P e_P)``. The averaged
    measure bound is ``max_w |c_w|`` (1). The deviation bound is
    ``max_w (max(amax_w - d, d - amin_w) + |c_w|)`` (2).
    ``w_unc(d) = max_k max(hi_k - d, d - lo_k)``. ``point`` is the
    smallest candidate radius at ``d``. ``cell`` bounds it on ``[a, b]``
    with the signs of the cell centre fixed (each ``c_w`` is then affine
    in ``d``).
    """

    T: float
    h: float
    lo: Array
    hi: Array
    candidates: list
    family: str = ""
    q: int = 0

    @property
    def domain(self) -> tuple[float, float]:
        return float(np.min(self.lo)), float(np.max(self.hi))

    def w_unc(self, d: float) -> float:
        return float(np.max(np.maximum(self.hi - d, d - self.lo)))

    def measures(self, cand: TrajectoryCandidate, d: float, e=None):
        """``(w_avg lower, w_dev lower)`` of ``cand`` at ``d`` (signs ``e``)."""
        e = cand.signs(d) if e is None else e
        c = (cand.G @ e - d * self.h * np.sum(e)) / self.T
        om = float(np.max(np.abs(c)))
        dev = float(np.max(np.maximum(cand.amax - d, d - cand.amin) + np.abs(c)))
        return om, dev

    def point(self, d: float, y: float) -> float:
        wu = self.w_unc(d)
        best = float("inf")
        for cand in self.candidates:
            om, dev = self.measures(cand, d)
            best = min(best, _margin_value(self.T, wu, om, dev, y))
        return best

    def cell(self, a: float, b: float, y: float) -> float:
        wu = float(np.max(np.maximum(self.hi - b, a - self.lo)))
        best = float("inf")
        for cand in self.candidates:
            e = cand.signs(0.5 * (a + b))
            s, L = cand.G @ e, self.h * np.sum(e)
            ca, cb = (s - a * L) / self.T, (s - b * L) / self.T
            cmin = np.where(ca * cb > 0, np.minimum(np.abs(ca), np.abs(cb)), 0.0)
            om = float(np.max(cmin))
            dev = float(np.max(np.maximum(cand.amax - b, a - cand.amin) + cmin))
            best = min(best, _margin_value(self.T, max(wu, 0.0), om, dev, y))
        return best

    def tails(self, y: float) -> float:
        """Bound for ``d >= max hi`` (signs ``-1``) and ``d <= min lo`` (``+1``).

        Beyond the domain every lower bound is non-decreasing away from
        the leaves under those signs. The radius bound is therefore
        largest at the ends. For a semidefinite structure that direction
        is not ``|d|``.
        """
        lo, hi = self.domain
        out = 0.0
        for d, sign in ((hi, -1.0), (lo, 1.0)):
            wu = self.w_unc(d)
            best = float("inf")
            for cand in self.candidates:
                om, dev = self.measures(cand, d, np.full(cand.G.shape[1], sign))
                best = min(best, _margin_value(self.T, wu, om, dev, y))
            out = max(out, best)
        return out


@dataclass
class ShiftSupremum:
    """Result of :func:`trajectory_sup`. ``upper`` bounds ``m*(d)`` for
    every real ``d``. ``best`` is the largest point value found (at
    ``d_best``). ``leaves`` are the final cells ``(a, b)`` and ``bounds``
    their bounds."""

    upper: float
    best: float
    d_best: float
    leaves: list
    bounds: list
    tail: float


def trajectory_sup(model: TrajectoryUpperModel, y: float) -> ShiftSupremum:
    """Upper bound on ``sup_d m*(d)`` by cell bisection over the domain.

    :data:`TRAJ_CELLS` equal cells of ``[min lo, max hi]``. Cells whose
    bound exceeds ``(1 + TRAJ_CELL_RTOL)`` times the best point value are
    halved (in order) until none is. Stopping also occurs when the leaves
    would exceed :data:`TRAJ_CELL_MAX`, or a cell is narrower than
    ``2^-40`` of the domain. ``upper`` is the largest leaf bound or tail
    bound.
    """
    lo, hi = model.domain
    if not hi > lo:
        p = model.point(lo, y)
        tail = model.tails(y)
        return ShiftSupremum(max(p, tail), p, lo, [(lo, hi)], [p], tail)
    n = TRAJ_CELLS
    edges = [lo + i * (hi - lo) / n for i in range(n)] + [hi]
    leaves = list(zip(edges[:-1], edges[1:], strict=True))
    bounds = [model.cell(a, b, y) for a, b in leaves]
    best, d_best = -1.0, lo
    for a, b in leaves:
        c = 0.5 * (a + b)
        p = model.point(c, y)
        if p > best:
            best, d_best = p, c
    min_width = (hi - lo) * 2.0**-40
    while True:
        thr = best * (1.0 + TRAJ_CELL_RTOL)
        split = [
            i
            for i, (a, b) in enumerate(leaves)
            if bounds[i] > thr and (b - a) > min_width
        ]
        if not split or len(leaves) + len(split) > TRAJ_CELL_MAX:
            break
        new_leaves, new_bounds = [], []
        chosen = set(split)
        for i, (a, b) in enumerate(leaves):
            if i not in chosen:
                new_leaves.append((a, b))
                new_bounds.append(bounds[i])
                continue
            m = a + 0.5 * (b - a)
            for c0, c1 in ((a, m), (m, b)):
                new_leaves.append((c0, c1))
                new_bounds.append(model.cell(c0, c1, y))
                c = 0.5 * (c0 + c1)
                p = model.point(c, y)
                if p > best:
                    best, d_best = p, c
        leaves, bounds = new_leaves, new_bounds
    tail = model.tails(y)
    return ShiftSupremum(max(max(bounds), tail), best, d_best, leaves, bounds, tail)


def trajectory_upper_model(
    H_list: HList,
    S_list: HList,
    dt: float,
    d: float,
    y: float,
    family: str = "",
    pieces: int = TRAJ_PIECES,
    pieces_max: int = TRAJ_PIECES_MAX,
    phase: float = TRAJ_PHASE,
):
    """The model of one shift family and its supremum over shifts.

    The pieces and the first ascent are taken at ``d``
    (:func:`trajectory_refined`). The candidates are ``'one'`` and
    ``'sign'`` at ``d``. While the maximising shift lies more than
    ``1e-3`` of the domain from every candidate's ``d_ref`` (at most
    :data:`TRAJ_SHIFT_ROUNDS` rounds), a ``'sign'`` candidate of the best
    ascent there is added. That ascent starts from the ``v`` of every
    ``'sign'`` candidate and the extreme eigenvectors of ``<A>``. Returns
    ``(model, sup, (v, value))``. ``value`` is the averaged measure bound
    of the ascent at ``d``.
    """
    pc, v, _, value = trajectory_refined(
        H_list, S_list, dt, d, pieces, pieces_max, phase
    )
    model = TrajectoryUpperModel(
        T=pc.T,
        h=pc.h,
        lo=pc.lo,
        hi=pc.hi,
        candidates=[one_candidate(pc, d), sign_candidate(pc, v, d)],
        family=family,
        q=pc.q,
    )
    sup = trajectory_sup(model, y)
    lo, hi = model.domain
    for _ in range(TRAJ_SHIFT_ROUNDS):
        near = min(abs(sup.d_best - c.d_ref) for c in model.candidates)
        if near <= 1e-3 * (hi - lo):
            break
        starts = [c.vectors[0] for c in model.candidates if c.rule == "sign"]
        starts += list(model.candidates[0].vectors[:2])
        v2, _, _ = trajectory_best(pc, sup.d_best, starts)
        model.candidates.append(sign_candidate(pc, v2, sup.d_best))
        sup = trajectory_sup(model, y)
    return model, sup, (v, value)


@dataclass
class TrajectoryBracket:
    """Both ends of the KLR trajectory radius ``M^K_tv``.

    ``lo``: certified lower end of :func:`margin` (``'trajectory'``) at
    the maximising shift (``shift``, ``family``), from upper bounds on
    the measures (triangle, Gram, qubit dual grid). ``hi``: upper bound,
    for every real constant shift of either family, on the radius ``m*``
    that Theorem 1 certifies with the exact trajectory measures; the
    supremum over shifts of :class:`TrajectoryUpperModel`.
    ``hi_at_shift``: that upper bound at ``shift`` alone. ``d_hi``,
    ``family_hi``: where ``hi`` is attained. ``gap``: ``hi`` over the
    best point value, less 1 (bisection slack). ``w_avg_traj_lo``,
    ``w_dev_traj_lo``: lower bounds (1), (2) of the ascent sign pattern
    at ``shift``. ``pieces``: pieces per interval there. ``models``,
    ``sups``: per family, for the enclosures.
    """

    lo: float
    hi: float
    hi_at_shift: float
    shift: float
    family: str
    d_hi: float
    family_hi: str
    gap: float
    w_avg_traj_lo: float
    w_dev_traj_lo: float
    pieces: int
    rates: UncertaintyRates
    models: dict
    sups: dict


def _families(dH_list: HList):
    """The shift families of :func:`shifted_rates` and their extra candidates."""
    mids = [spectral_centre(A) for A in dH_list]
    uniform = len(set(mids)) == 1
    fams = [("const", [np.asarray(A, dtype=complex) for A in dH_list])]
    extras = {"const": (mids[0],) if uniform else ()}
    if not uniform:
        fams.append(("mid", centre_structures(dH_list)))
        extras["mid"] = ()
    return fams, extras


def _memoised(model: ShiftModel) -> ShiftModel:
    """``model`` with ``w_avg_traj`` cached by shift (it does not depend on y)."""
    cache, plain = {}, model.w_avg_traj

    def w_avg_traj(d: float) -> float:
        if d not in cache:
            cache[d] = plain(d)
        return cache[d]

    model.w_avg_traj = w_avg_traj
    return model


def trajectory_margin_brackets(
    H_list: HList,
    dH_list: HList,
    dt: float,
    FT: float,
    nominal_errors: Sequence[float] = (0.0,),
    absorption: str = "angular",
    gram_pieces: int = GRAM_PIECES,
    dual_grid: int = DUAL_GRID,
    pieces: int = TRAJ_PIECES,
    pieces_max: int = TRAJ_PIECES_MAX,
    phase: float = TRAJ_PHASE,
) -> list[TrajectoryBracket]:
    """:func:`trajectory_margin_bracket` for several nominal errors.

    The shift families and their models are built once and shared.
    """
    fams, extras = _families(dH_list)
    kw = {"gram_pieces": gram_pieces, "dual_grid": dual_grid, "adaptive_dev": False}
    models_lo = {}
    for name, S in fams:
        base = uncertainty_rates(H_list, S, dt, shift=0.0, **kw)
        models_lo[name] = _memoised(
            shift_model(H_list, S, dt, base.w_dev, gram_pieces, dual_grid)
        )
    out = []
    for nominal_error in nominal_errors:
        y = threshold_time_bandwidth(FT, nominal_error, absorption)
        chosen = {}
        best = None
        for name, _ in fams:
            d, m = choose_shift(models_lo[name], y, "trajectory", extras[name])
            chosen[name] = d
            if best is None or m > best[2]:
                best = (name, d, m)
        fam0, d0, _ = best
        rates = uncertainty_rates(H_list, dict(fams)[fam0], dt, shift=d0, **kw)
        rates.shift_family = fam0
        lo = margin(rates, FT, nominal_error, absorption, "trajectory")
        models, sups, hi, d_hi, fam_hi, gap = {}, {}, -1.0, d0, fam0, 0.0
        for name, S in fams:
            model, sup, _ = trajectory_upper_model(
                H_list, S, dt, chosen[name], y, name, pieces, pieces_max, phase
            )
            models[name], sups[name] = model, sup
            if sup.upper > hi:
                hi, d_hi, fam_hi = sup.upper, sup.d_best, name
                gap = sup.upper / sup.best - 1.0 if sup.best > 0 else float("inf")
        m0 = models[fam0]
        om0, dev0 = m0.measures(m0.candidates[1], d0)
        rates.w_avg_traj_lo = om0
        rates.w_dev_traj_lo = dev0
        out.append(
            TrajectoryBracket(
                lo=lo,
                hi=hi,
                hi_at_shift=m0.point(d0, y),
                shift=float(d0),
                family=fam0,
                d_hi=float(d_hi),
                family_hi=fam_hi,
                gap=float(gap),
                w_avg_traj_lo=om0,
                w_dev_traj_lo=dev0,
                pieces=m0.q,
                rates=rates,
                models=models,
                sups=sups,
            )
        )
    return out


def trajectory_margin_bracket(
    H_list: HList,
    dH_list: HList,
    dt: float,
    FT: float,
    nominal_error: float = 0.0,
    absorption: str = "angular",
    gram_pieces: int = GRAM_PIECES,
    dual_grid: int = DUAL_GRID,
    pieces: int = TRAJ_PIECES,
    pieces_max: int = TRAJ_PIECES_MAX,
    phase: float = TRAJ_PHASE,
) -> TrajectoryBracket:
    """The bracket ``[lo, hi]`` of the KLR trajectory radius ``M^K_tv``.

    ``lo`` is the trajectory margin of :func:`shifted_rates` (same family,
    shift and value). That margin does not use sampled ``w_dev``, so its
    sweep is skipped. ``hi`` upper-bounds the radius certified with the
    exact measures, for every constant shift of either family. Per family,
    pieces and ascent are taken at its margin-maximising shift;
    :func:`trajectory_upper_model` bounds the supremum over shifts. Only
    ``'const'`` and ``'mid'`` are covered; a time- or trajectory-dependent
    scalar shift is not.
    """
    return trajectory_margin_brackets(
        H_list,
        dH_list,
        dt,
        FT,
        (nominal_error,),
        absorption,
        gram_pieces,
        dual_grid,
        pieces,
        pieces_max,
        phase,
    )[0]


def margin_upper(
    rates: UncertaintyRates,
    FT: float,
    nominal_error: float = 0.0,
    absorption: str = "angular",
) -> float:
    """Upper end of ``M^K_tv`` at the shift of ``rates``.

    Smaller of the radius from ``w_unc``, ``w_avg_traj_lo``,
    ``w_dev_traj_lo`` (lower bounds (1), (2) of one sign pattern) and the
    constant-class margin (``e = 1``; sampled ``w_dev`` is a lower bound).
    Needs ``uncertainty_rates(..., traj_lower=True)``.
    """
    if not (np.isfinite(rates.w_avg_traj_lo) and np.isfinite(rates.w_dev_traj_lo)):
        raise ValueError("trajectory lower bounds unavailable; use traj_lower=True")
    y = threshold_time_bandwidth(FT, nominal_error, absorption)
    m = _margin_value(rates.T, rates.w_unc, rates.w_avg_traj_lo, rates.w_dev_traj_lo, y)
    return float(min(m, margin(rates, FT, nominal_error, absorption, "constant")))

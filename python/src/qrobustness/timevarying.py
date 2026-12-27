# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Certified and empirical margins for time-varying structured uncertainty.

Lipschitz radius r_0: :func:`uniform_margin`. Choi-Fubini-Study radius
r_FS: :func:`fs_margin`, :func:`fs_margin_joint`. Adversarial search
:func:`adversarial_upper_bound` returns the heuristic upper end m_adv of the
bracket on M_tv. r_0 and r_FS certify every measurable trajectory.
Iterated margin M certifies constant perturbations only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .core import (
    Array,
    HList,
    dU_dmu_exact,
    segment_eig,
    segment_propagator,
    traceless,
    gate_fidelity,
)
from .lengthspace import (
    PathGauge,
    _frobenius,
    _unit_intervals,
    angle_budget,
    interaction_pieces,
    interval_grams,
    margin_from,
    quadratic_radius,
)

__all__ = [
    "uniform_margin",
    "tv_fidelity_and_gradient",
    "adversarial_upper_bound",
    "TVBracket",
    "tv_bracket",
    "FSMargin",
    "fs_margin",
    "fs_margin_joint",
    "traceless_hermitian_basis",
    "ChordBox",
    "chord_box",
]


def uniform_margin(L, F: float, FT: float) -> float:
    """Lipschitz radius ``r_0 = (F - F_T) / sum_j L_j`` for time-varying perturbations.

    Every measurable trajectory with
    ``sum_j L_j ||delta_j||_inf <= F - F_T`` keeps ``F >= F_T``.

    Parameters
    ----------
    L : array_like, shape (p,)
        Per-structure Lipschitz constants L_j.
    F :
        Nominal fidelity; must exceed ``FT``.
    FT :
        Fidelity threshold F_T.

    Returns
    -------
    float
        r_0.
    """
    L = np.atleast_1d(np.asarray(L, dtype=float))
    if not (F > FT):
        raise ValueError("Require F > FT")
    return float((F - FT) / np.sum(L))


def tv_fidelity_and_gradient(
    H_list: HList,
    Hhat_list: HList,
    delta: Array,
    dt: float,
    Uf: Array,
) -> Tuple[float, Array]:
    """Fidelity and exact gradient for a piecewise-constant trajectory ``delta``.

    Interval Hamiltonians are ``H^(k) + delta_k Hhat^(k)``.

    Parameters
    ----------
    H_list, Hhat_list : lists of tau ndarrays, shape (N, N)
        Nominal interval Hamiltonians and structures.
    delta : array_like, shape (tau,)
        Perturbation value on each interval.
    dt :
        Interval length Delta.
    Uf : ndarray, shape (N, N)
        Target unitary.

    Returns
    -------
    F : float
        Gate fidelity.
    g : ndarray, shape (tau,)
        ``dF/ddelta_k``.
    """
    delta = np.asarray(delta, dtype=float).ravel()
    tau = len(H_list)
    if delta.size != tau or len(Hhat_list) != tau:
        raise ValueError("delta and Hhat_list must have length tau")
    N = H_list[0].shape[0]

    Hp = [H_list[k] + delta[k] * Hhat_list[k] for k in range(tau)]
    eigs = [segment_eig(H) for H in Hp]
    Useg = [segment_propagator(lam, V, dt) for lam, V in eigs]

    Pref: List[Array] = [np.eye(N, dtype=complex)]
    for k in range(tau):
        Pref.append(Useg[k] @ Pref[-1])
    Utot = Pref[tau]
    F = gate_fidelity(Utot, Uf)
    if F <= 0:
        raise ValueError("Fidelity must be positive for phase")
    z = np.trace(Uf.conj().T @ Utot)
    e_minus_i_phi = np.conj(z / np.abs(z))

    Suff: List[Array] = [np.empty((N, N), dtype=complex) for _ in range(tau + 1)]
    Suff[tau] = np.eye(N, dtype=complex)
    for k in range(tau - 1, -1, -1):
        Suff[k] = Suff[k + 1] @ Useg[k]

    g = np.zeros(tau, dtype=float)
    for k in range(tau):
        lam, V = eigs[k]
        dUk = dU_dmu_exact(lam, V, Hhat_list[k], dt)
        Dk = Suff[k + 1] @ dUk @ Pref[k]
        g[k] = float(np.real(np.trace(Uf.conj().T @ Dk * e_minus_i_phi))) / N
    return F, g


def adversarial_fidelity(
    H_list: HList,
    Hhat_list: HList,
    dt: float,
    Uf: Array,
    m: float,
    n_starts: int = 4,
    seed: Optional[int] = None,
    maxiter: int = 200,
    starts: str = "legacy",
    ftol: Optional[float] = None,
    gtol: Optional[float] = None,
) -> Tuple[float, Array, int]:
    """Heuristic minimum of the fidelity over trajectories with ``||delta||_inf <= m``.

    Multi-start L-BFGS-B on piecewise-constant trajectories, exact
    gradients. Local search: the result is not the true minimum.

    Parameters
    ----------
    H_list, Hhat_list : lists of tau ndarrays, shape (N, N)
        Nominal interval Hamiltonians and structures.
    dt :
        Interval length Delta.
    Uf : ndarray, shape (N, N)
        Target unitary.
    m :
        Sup-norm budget.
    n_starts :
        Number of starts, including the two constant trajectories ``+-m``.
    seed :
        Seed for random starts.
    maxiter :
        L-BFGS-B iteration limit per start.
    starts :
        ``"legacy"``: the two constant trajectories plus uniform random
        interior points. ``"mixed"``: half the random points replaced by
        random sign trajectories ``m * (+-1, ..., +-1)``.
    ftol, gtol :
        L-BFGS-B stopping tolerances; None keeps SciPy's defaults
        (2.2e-9, 1e-5), which can stop before the local minimum at a
        point rounding decides.

    Returns
    -------
    F_min : float
        Smallest fidelity found.
    delta : ndarray, shape (tau,)
        Trajectory attaining it.
    nfev : int
        Fidelity evaluations inside the search.
    """
    tau = len(H_list)
    rng = np.random.default_rng(seed)

    def objective(delta):
        F, g = tv_fidelity_and_gradient(H_list, Hhat_list, delta, dt, Uf)
        return F, g

    best_F = np.inf
    best_delta = np.zeros(tau)
    nfev = 0
    start_list = [m * np.ones(tau), -m * np.ones(tau)]
    n_rand = max(n_starts - 2, 0)
    if starts == "mixed":
        n_sign = n_rand // 2
        start_list += [m * rng.choice([-1.0, 1.0], size=tau) for _ in range(n_sign)]
        n_rand -= n_sign
    elif starts != "legacy":
        raise ValueError(f"unknown starts scheme: {starts!r}")
    start_list += [rng.uniform(-m, m, size=tau) for _ in range(n_rand)]
    options = {"maxiter": maxiter}
    if ftol is not None:
        options["ftol"] = ftol
    if gtol is not None:
        options["gtol"] = gtol
    for x0 in start_list:
        res = minimize(
            objective,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-m, m)] * tau,
            options=options,
        )
        nfev += int(getattr(res, "nfev", 0) or 0)
        if res.fun < best_F:
            best_F = float(res.fun)
            best_delta = np.asarray(res.x)
    return best_F, best_delta, nfev


@dataclass
class TVBracket:
    """Bracket ``r0 <= M_tv <= m_adv`` on the uniform time-varying margin.

    Attributes
    ----------
    r0 : float
        Certified lower end.
    m_adv : float
        Sup-norm budget where the adversary found ``F < F_T``. Heuristic:
        evaluated witness, not a certified bound, not necessarily the
        least violating budget. No violation: search ceiling, not a
        witness.
    F_at_adv : float
        Fidelity of the violating trajectory (or smallest fidelity seen).
    n_evals : int
        Fidelity evaluations inside the adversarial searches.
    delta_adv : ndarray, shape (tau,) or None
        Violating trajectory, for independent re-evaluation. ``None``
        when no violation was found.
    """

    r0: float
    m_adv: float
    F_at_adv: float
    n_evals: int
    delta_adv: Optional[Array] = None


def adversarial_upper_bound(
    H_list: HList,
    Hhat_list: HList,
    dt: float,
    Uf: Array,
    FT: float,
    r0: float,
    m_hi: float,
    rel_tol: float = 1e-2,
    seed: Optional[int] = None,
    n_starts: int = 4,
    starts: str = "legacy",
    maxiter: int = 200,
) -> TVBracket:
    """Bracket M_tv by bisection on the adversary's sup-norm budget.

    Parameters
    ----------
    H_list, Hhat_list : lists of tau ndarrays, shape (N, N)
        Nominal interval Hamiltonians and structures.
    dt :
        Interval length Delta.
    Uf : ndarray, shape (N, N)
        Target unitary.
    FT :
        Fidelity threshold F_T.
    r0 :
        Certified lower end (e.g. r_0 or r_FS).
    m_hi :
        Search ceiling (heuristic, not a bound).
    rel_tol :
        Stop when ``(hi - lo)/hi <= rel_tol``.
    seed :
        Seed for the adversarial starts.
    n_starts, starts, maxiter :
        Passed to :func:`adversarial_fidelity`.

    Returns
    -------
    TVBracket
        If no violation is found at ``m_hi``, returned unrefined with
        ``m_adv = m_hi`` and ``delta_adv = None`` (not a witness).
    """
    lo, hi = r0, m_hi
    nfev = 0
    F_hi, d_hi, n_hi = adversarial_fidelity(
        H_list,
        Hhat_list,
        dt,
        Uf,
        hi,
        n_starts=n_starts,
        seed=seed,
        maxiter=maxiter,
        starts=starts,
    )
    nfev += n_hi
    if F_hi >= FT:
        return TVBracket(r0=r0, m_adv=hi, F_at_adv=F_hi, n_evals=nfev)
    F_at, d_at = F_hi, d_hi
    while (hi - lo) / max(hi, 1e-300) > rel_tol:
        mid = 0.5 * (lo + hi)
        F_mid, d_mid, n_mid = adversarial_fidelity(
            H_list,
            Hhat_list,
            dt,
            Uf,
            mid,
            n_starts=n_starts,
            seed=seed,
            maxiter=maxiter,
            starts=starts,
        )
        nfev += n_mid
        if F_mid < FT:
            # hi moves only to a budget with an exhibited violation.
            hi, F_at, d_at = mid, F_mid, d_mid
        else:
            lo = mid
    return TVBracket(
        r0=r0, m_adv=hi, F_at_adv=F_at, n_evals=nfev, delta_adv=np.asarray(d_at)
    )


def tv_bracket(*args, **kwargs) -> TVBracket:
    """Alias for :func:`adversarial_upper_bound`."""
    return adversarial_upper_bound(*args, **kwargs)


@dataclass
class FSMargin:
    """Choi-Fubini-Study trajectory certificate.

    Attributes
    ----------
    r_fs : float
        r_FS: every measurable trajectory with ``||delta||_inf <= r_fs``
        keeps ``F >= F_T``.
    r0 : float
        Lipschitz radius r_0 as supplied (0 if not).
    r : float
        ``max(r0, r_fs)``.
    speed : float
        Path-length constant ``s = Delta sum_k ||Hbar^(k)||_F / sqrt(N)``.
    theta_0 : float
        ``arccos F0``.
    theta_T : float
        ``arccos F_T``.
    F0 : float
        Nominal fidelity.
    speed_halfspread : float
        Weaker constant ``Delta sum_k ||Hhat^(k)||_c`` from the half spread
        ||X||_c, for diagnostics.
    """

    r_fs: float
    r0: float
    r: float
    speed: float
    theta_0: float
    theta_T: float
    F0: float
    speed_halfspread: float = float("nan")


def _traceless_fro(H: Array) -> float:
    """``||H - (Tr H / N) I||_F``, the exact Choi-speed constant."""
    H = np.asarray(H)
    N = H.shape[0]
    Hbar = H - (np.trace(H) / N) * np.eye(N)
    return float(np.linalg.norm(Hbar, "fro"))


def fs_margin(
    Hhat_list: HList,
    dt: float,
    F0: float,
    FT: float,
    r0: float = 0.0,
) -> FSMargin:
    """Choi-Fubini-Study radius ``r_FS = (arccos F_T - theta_0) / s`` for
    one structure.

    ``s = Delta sum_k ||Hbar^(k)||_F / sqrt(N)``, ``Hbar`` traceless;
    ``r_FS = inf`` if ``s = 0``.

    Parameters
    ----------
    Hhat_list : list of tau ndarrays, shape (N, N)
        Structure on each interval.
    dt :
        Interval length Delta.
    F0 :
        Nominal fidelity; ``FT < F0 <= 1``.
    FT :
        Fidelity threshold F_T, ``0 < FT <= 1``.
    r0 :
        Optional Lipschitz radius r_0 to combine into ``r``.

    Returns
    -------
    FSMargin
    """
    if not (0.0 < FT <= 1.0) or not (0.0 < F0 <= 1.0):
        raise ValueError("Require 0 < FT, F0 <= 1")
    if not (F0 > FT):
        raise ValueError("Require F0 > FT")
    N = np.asarray(Hhat_list[0]).shape[0]
    speed = dt * float(sum(_traceless_fro(H) for H in Hhat_list)) / np.sqrt(N)
    E = [0.5 * float(np.ptp(np.linalg.eigvalsh(np.asarray(H)))) for H in Hhat_list]
    speed_hs = dt * float(np.sum(E))
    theta_T = float(np.arccos(FT))
    theta_0 = float(np.arccos(min(F0, 1.0)))
    r_fs = (theta_T - theta_0) / speed if speed > 0 else float("inf")
    return FSMargin(
        r_fs=float(r_fs),
        r0=float(r0),
        r=max(float(r0), float(r_fs)),
        speed=speed,
        theta_0=theta_0,
        theta_T=theta_T,
        F0=float(F0),
        speed_halfspread=speed_hs,
    )


def toggling_frame_integral(H_list: HList, dHhat_list: HList, dt: float) -> Array:
    """Toggling-frame integral ``int_0^{t_f} U_S(t)' Hbar(t) U_S(t) dt`` of a structure.

    Exact for piecewise-constant Hamiltonians (eigenbasis divided
    differences).

    Parameters
    ----------
    H_list : list of tau ndarrays, shape (N, N)
        Nominal interval Hamiltonians.
    dHhat_list : list of tau ndarrays, shape (N, N)
        Structure on each interval; its traceless part is used.
    dt :
        Interval length Delta.

    Returns
    -------
    ndarray, shape (N, N)
    """
    if len(H_list) != len(dHhat_list):
        raise ValueError("H_list and dHhat_list must have the same length")
    N = np.asarray(H_list[0]).shape[0]
    total = np.zeros((N, N), dtype=complex)
    U = np.eye(N, dtype=complex)  # U_S at the start of the current interval
    for H, dH in zip(H_list, dHhat_list, strict=True):
        lam, V = segment_eig(np.asarray(H))
        dHbar = np.asarray(dH)
        dHbar = dHbar - (np.trace(dHbar) / N) * np.eye(N)
        X = 0.5 * dt * (lam[:, None] - lam[None, :])
        zero = X == 0.0
        sinc = np.where(zero, 1.0, np.sin(X) / np.where(zero, 1.0, X))
        Phi = dt * np.exp(1j * X) * sinc
        seg = V @ ((V.conj().T @ dHbar @ V) * Phi) @ V.conj().T
        total += U.conj().T @ seg @ U
        U = segment_propagator(lam, V, dt) @ U
    return total


def fs_margin_joint(
    Hhat_lists: Sequence[HList],
    dt: float,
    F0: float,
    FT: float,
) -> tuple:
    """Joint Choi-Fubini-Study trajectory certificate for p structures.

    Every measurable ``|delta_j(t)| <= m_j`` with ``ell(m) <= budget``
    keeps ``F >= F_T``. ``ell``: box bound of path gauge
    ``Delta sum_k sqrt(x^T Q^(k) x)``.

    Parameters
    ----------
    Hhat_lists : sequence of p lists of tau ndarrays, shape (N, N)
        Per-structure, per-interval structures.
    dt :
        Interval length Delta.
    F0 :
        Nominal fidelity.
    FT :
        Fidelity threshold F_T.

    Returns
    -------
    ell : callable
        ``ell(m)`` for box half-widths ``m`` of shape (p,)
        (``PathGauge.C_box``).
    budget : float
        ``arccos F_T - theta_0``.
    """
    gauge = PathGauge(
        grams=interval_grams(Hhat_lists, make_traceless=True, normalise=True), dt=dt
    )
    return gauge.C_box, angle_budget(F0, FT)


def traceless_hermitian_basis(N: int) -> Array:
    """Orthonormal basis of the traceless Hermitian N x N matrices.

    Orthonormal for ``Re Tr(A' B)``. Symmetric and antisymmetric
    off-diagonal pairs scaled by ``1/sqrt(2)``, and normalised
    generalised Gell-Mann diagonals. Returns an array of shape
    (N^2 - 1, N, N).
    """
    basis = []
    for a in range(N):
        for b in range(a + 1, N):
            S = np.zeros((N, N), dtype=complex)
            S[a, b] = S[b, a] = 1 / np.sqrt(2)
            A = np.zeros((N, N), dtype=complex)
            A[a, b], A[b, a] = -1j / np.sqrt(2), 1j / np.sqrt(2)
            basis += [S, A]
    for ell in range(1, N):
        D = np.zeros((N, N), dtype=complex)
        D[np.arange(ell), np.arange(ell)] = 1.0
        D[ell, ell] = -ell
        basis.append(D / np.sqrt(ell * (ell + 1)))
    return np.array(basis).reshape(N * N - 1, N, N)


def _sphere_grid_faces(D: int, n: int):
    """Yield the normalised cube-face grid on S^(D-1), one face at a time.

    Each face fixes one coordinate to +-1 and takes the ``n`` cell
    centres in every other coordinate. A unit vector is within chord
    distance ``arcsin(sqrt(D - 1) / n)`` of a grid point when
    ``sqrt(D - 1) < n``.
    """
    centres = -1.0 + (2.0 * np.arange(n) + 1.0) / n
    free = np.stack(np.meshgrid(*([centres] * (D - 1)), indexing="ij"), -1)
    free = free.reshape(-1, D - 1)
    for axis in range(D):
        for sign in (-1.0, 1.0):
            pts = np.insert(free, axis, sign, axis=1)
            yield pts / np.linalg.norm(pts, axis=1, keepdims=True)


@dataclass
class ChordBox:
    """Sensitivity-aware bound for a box of measurable trajectories.

    Every ``|delta_j(t)| <= m_j`` has
    ``theta(U_0, U_delta) <= min(path, A + B)``. ``A``: smaller of two
    upper bounds on ``A_tv``. ``A_dual``: Frobenius dual supremum on a
    certified sphere grid (``inf`` if the grid is too large).
    ``A_gram = sqrt(int int sum_jk m_j m_k |<G_j(s), G_k(t)>| ds dt)
    / sqrt(N)``. ``B`` bounds ``B_tv``. ``path``: box path gauge of the
    Choi certificate. Scale box by ``r``: ``A`` and ``path`` by ``r``,
    ``B`` by ``r^2``. Unavailable quadratic bound: ``B = inf``; path
    radius remains.
    """

    m: Array
    A_dual: float
    A_gram: float
    A: float
    B: float
    path: float
    rho: float
    n_grid: int

    def bound(self) -> float:
        """Upper bound on the Choi angle over the box."""
        return min(self.path, self.A + self.B)

    def radius(self, budget: float) -> float:
        """Largest certified factor ``r`` for the scaled box ``r m``."""
        if budget <= 0:
            return 0.0
        path_radius = margin_from(budget, self.path)
        if not np.isfinite(self.B):
            return path_radius
        return max(path_radius, quadratic_radius(self.A, self.B, budget))


def chord_box(
    H_list: HList,
    Hhat_lists: Sequence[HList],
    dt,
    m,
    q: int = 8,
    grid_n: Optional[int] = None,
    max_grid: int = 200_000,
) -> ChordBox:
    """Sensitivity-aware certificate for the trajectory box ``|delta_j| <= m_j``.

    Each interval splits into ``q`` pieces. Integrals bounded by midpoint
    values plus a slope term from ``||G_j'||_F = ||[H_0, H_j]||_F``, so
    results are upper bounds up to rounding. Dual supremum: cube-face
    grid on the unit sphere of traceless Hermitian matrices, covering
    radius ``rho``, plus ``rho`` times Lipschitz constant
    ``int sum_j m_j ||Gbar_j||_F``; evaluated only if the grid has at
    most ``max_grid`` points (practical for qubits). Gram bound applies
    in every dimension.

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
    grid_n : int, optional
        Grid points per free coordinate of a cube face; default the largest
        value within ``max_grid``.
    max_grid : int
        Largest sphere grid evaluated.

    Returns
    -------
    ChordBox
    """
    m = np.asarray(m, dtype=float).ravel()
    p = len(Hhat_lists)
    if m.shape != (p,) or not np.all(np.isfinite(m)) or np.any(m < 0):
        raise ValueError("m must have one finite nonnegative entry per structure")
    H_list, Hhat_lists = _unit_intervals(H_list, Hhat_lists, dt, widths=m)
    pieces = interaction_pieces(H_list, Hhat_lists, 1.0, q)
    N = np.asarray(H_list[0]).shape[0]
    scale = np.sqrt(N)
    h = np.array([pc["h"] for pc in pieces])
    x = np.array([pc["mid"] for pc in pieces])  # (P, p, N, N)
    g = np.array([pc["fro"] for pc in pieces])  # weighted norms (P, p)
    s = np.array([pc["spec"] for pc in pieces])
    c = np.array([pc["deriv"] for pc in pieces])
    n_p = len(pieces)

    # Path gauge of Theorem 1(2) with per-interval durations.

    signs = np.array(
        [[1 if (v >> j) & 1 else -1 for j in range(p)] for v in range(2**p)],
        dtype=float,
    )
    path = 0.0
    for row in zip(*Hhat_lists, strict=True):
        # Centre once per structure and combine before taking the norm.
        centered = np.array([traceless(matrix) for matrix in row])
        path += (
            max(_frobenius(np.einsum("j,jab->ab", v, centered)) for v in signs) / scale
        )

    # Real coordinates of the weighted midpoint structures.
    basis = traceless_hermitian_basis(N)
    coords = np.real(np.einsum("dab,ijba->ijd", basis, x)).reshape(n_p * p, -1)
    weight = np.repeat(h, p)
    slope = (c * h[:, None] ** 2).reshape(-1)  # m_j ||G_j'|| h^2 per item
    norms = (g * h[:, None]).reshape(-1)  # m_j ||G_j|| h per item

    # Gram bound: |<G_i(s), G_k(t)>| on each square cell plus slope terms.
    weighted = coords * weight[:, None]
    gram_scale = float(np.max(np.abs(weighted), initial=0.0))
    gram_main = 0.0
    if gram_scale > 0.0 and np.isfinite(gram_scale):
        # Restore units after taking the square root of the scaled Gram sum.
        weighted /= gram_scale
        for start in range(0, len(weighted), 512):
            block = weighted[start : start + 512] @ weighted.T
            gram_main += float(np.sum(np.abs(block)))
    main_root = gram_scale * (np.sqrt(gram_main) / scale)
    corr_root = np.sqrt(np.sum(slope)) * (np.sqrt(np.sum(norms)) / np.sqrt(2 * N))
    A_gram = float(np.hypot(main_root, corr_root))
    # A nonzero path requires a nonzero midpoint for at least one structure.
    if not np.isfinite(A_gram) or (gram_scale == 0.0 and path > 0.0):
        A_gram = path

    # Dual supremum on a certified sphere grid.
    D = N * N - 1
    if grid_n is None and D >= 2:
        grid_n = int(np.floor((max_grid / (2 * D)) ** (1.0 / (D - 1))))
    A_dual, rho, n_grid = float("inf"), float("nan"), 0
    if D == 0:
        A_dual, rho = 0.0, 0.0
    elif grid_n and grid_n >= 1 and 2 * D * grid_n ** (D - 1) <= max_grid:
        delta = np.sqrt(D - 1) / grid_n
        if delta < 1:
            rho = float(np.arcsin(delta))
            best = 0.0
            for pts in _sphere_grid_faces(D, grid_n):
                best = max(best, float(np.max(np.abs(pts @ coords.T) @ weight)))
                n_grid += len(pts)
            lipschitz = float(np.sum(norms))
            A_dual = (best + rho * lipschitz + 0.25 * float(np.sum(slope))) / scale

    # Commutator remainder: square cells for s < t in different pieces and
    # triangles within a piece.
    # Keep products in range while forming the quadratic coefficient.
    comm_scale = max(float(np.max(s)), float(np.max(c)), np.finfo(float).tiny)
    x = x / comm_scale
    spec_h = (s / comm_scale) * h[:, None]
    c, s = c / comm_scale, s / comm_scale
    alpha = np.sum(c * h[:, None] ** 2, axis=1)
    beta = np.sum(spec_h, axis=1)  # sum_j m_j s_j h
    cross = 0.0
    later_alpha = np.cumsum(alpha[::-1])[::-1]
    later_beta = np.cumsum(beta[::-1])[::-1]
    for P in range(n_p - 1):
        cross += 0.5 * (alpha[P] * later_beta[P + 1] + beta[P] * later_alpha[P + 1])
        rest = x[P + 1 :].reshape(-1, N, N)
        rest_w = weight[(P + 1) * p :]
        for j in range(p):
            if m[j] == 0:
                continue
            comm = x[P, j] @ rest - rest @ x[P, j]
            values = np.linalg.norm(comm, axis=(1, 2))
            cross += h[P] * float(values @ rest_w)
    within = 0.0
    for P in range(n_p):
        for j in range(p):
            for k in range(p):
                comm = x[P, j] @ x[P, k] - x[P, k] @ x[P, j]
                value = _frobenius(comm)
                drift = (c[P, j] * s[P, k] + s[P, j] * c[P, k]) * h[P]
                within += 0.5 * h[P] ** 2 * (value + drift)
    comm = float((cross + within) / (2.0 * scale))
    B = comm_scale * (comm_scale * comm)
    if not np.isfinite(B) or (comm > 0 and B < np.finfo(float).tiny):
        # A rounded-away quadratic coefficient can change the ray radius.
        B = float("inf")
    if not np.all(np.isfinite([A_gram, path])) or (n_grid and not np.isfinite(A_dual)):
        raise ArithmeticError("trajectory-box coefficients are not representable")
    return ChordBox(
        m=m,
        A_dual=float(A_dual),
        A_gram=A_gram,
        A=float(min(A_dual, A_gram)),
        B=B,
        path=float(path),
        rho=rho,
        n_grid=n_grid,
    )

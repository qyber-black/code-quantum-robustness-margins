# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Adversarial trajectory witnesses: upper ends of the uniform margin M_tv.

Class ``|delta(t)| <= m``: every measurable waveform. No search reaches
the true uniform margin. A certificate gives a lower end. A
piecewise-constant waveform with fidelity below F_T gives
``M_tv <= max_k |delta_k|``. The search seeks a small-amplitude witness.
Average case: trace amplitude ``F = |Tr(Uf' U)| / N``. Worst case:
``F_wc = min_psi |<psi|Uf' U|psi>|``, returning the minimising state for
overlap enclosure.

The search is deterministic and uses no random starts. The MATLAB/Octave
peer (``+qrobustness/+adversary``) follows the same steps:

1. Probe rays ``t s`` from fixed sign directions ``s``; keep the smallest
   crossing. Directions: first-order vertex, the two constants, both
   signs of the leading eigenvectors of the toggling-frame sensitivity
   Gram matrix, and square waves with 1, 2, ... sign changes.
2. Bisect the sup-norm budget below that crossing. At each budget,
   projected gradient descent with Armijo backtracking on the box starts
   from the scaled best witness, then the fixed directions, and stops at
   the first violation. Shrink a violating point along its ray to the
   crossing.

Values and gradients are floating point. The search proves nothing below
its result. Enclose the returned waveform (and state) to certify a
violation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.linalg import schur

from .core import Array, HList, dU_dmu_exact, segment_eig, segment_propagator

__all__ = [
    "CASES",
    "trajectory_value",
    "trajectory_value_and_gradient",
    "arc_state",
    "sensitivity_gram",
    "witness_directions",
    "descend_box",
    "ray_crossing",
    "TrajectoryWitness",
    "trajectory_witness",
]

#: Fidelity cases: the trace amplitude and the worst case over input states.
CASES = ("avg", "wc")


def _check_case(case: str) -> None:
    if case not in CASES:
        raise ValueError(f"case must be one of {CASES}, got {case!r}")


def _segments(H_list: HList, S_list: HList, delta, dt: float):
    delta = np.asarray(delta, dtype=float).ravel()
    tau = len(H_list)
    if delta.size != tau or len(S_list) != tau:
        raise ValueError("delta and S_list must have the length of H_list")
    eigs = [segment_eig(H_list[k] + delta[k] * S_list[k]) for k in range(tau)]
    Useg = [segment_propagator(lam, V, dt) for lam, V in eigs]
    N = H_list[0].shape[0]
    Pref = [np.eye(N, dtype=complex)]
    for k in range(tau):
        Pref.append(Useg[k] @ Pref[-1])
    return eigs, Useg, Pref


def arc_state(W: Array) -> Tuple[float, Array]:
    """Worst-case value and minimising state of a unitary ``W = Uf' U``.

    Numerical range of ``W``: hull of its eigenvalues. Schur vectors
    ``q_a``, ``q_b`` at the ends of the shortest arc of eigenvalue
    angles. Then ``psi = (q_a + q_b) / sqrt(2)`` attains
    ``|<psi|W|psi>| = cos(L / 2)`` for arc length ``L < pi``. Ends: the
    eigenvalues after and before the largest angular gap (lowest index
    on a tie).

    Returns
    -------
    value : float
        ``|<psi|W|psi>|`` at ``psi``. Zero when ``L >= pi`` (0 in the
        numerical range, so not a minimum).
    psi : ndarray, shape (N,)
        Unit state.
    """
    W = np.asarray(W, dtype=complex)
    N = W.shape[0]
    T, Q = schur(W, output="complex")
    ang = np.angle(np.diag(T))
    order = np.argsort(ang, kind="stable")
    a = ang[order]
    gaps = np.append(np.diff(a), a[0] + 2 * pi - a[-1])
    g = int(np.argmax(gaps))
    i_lo, i_hi = int(order[(g + 1) % N]), int(order[g])
    psi = Q[:, i_lo].copy()
    if i_hi != i_lo:
        psi = psi + Q[:, i_hi]
    psi = psi / np.linalg.norm(psi)
    if N > 1 and gaps[g] <= pi:
        return 0.0, psi
    return float(abs(np.vdot(psi, W @ psi))), psi


def trajectory_value(
    H_list: HList, S_list: HList, delta, dt: float, Uf: Array, case: str = "avg"
) -> Tuple[float, Optional[Array]]:
    """Fidelity of the waveform ``delta`` (intervals ``H_k + delta_k S_k``).

    Returns ``(F, psi)``. ``case="avg"``: trace amplitude and ``None``.
    ``case="wc"``: worst-case value at the arc state, and that state
    (:func:`arc_state`).
    """
    _check_case(case)
    _, _, Pref = _segments(H_list, S_list, delta, dt)
    W = Uf.conj().T @ Pref[-1]
    if case == "avg":
        return float(abs(np.trace(W)) / W.shape[0]), None
    return arc_state(W)


def trajectory_value_and_gradient(
    H_list: HList, S_list: HList, delta, dt: float, Uf: Array, case: str = "avg"
) -> Tuple[float, Array, Optional[Array]]:
    """Fidelity of ``delta`` and its gradient in ``delta``.

    ``rho = I / N`` (average) or ``rho = psi psi'`` at the arc state
    (worst case). With ``z = Tr(Uf' U rho)``, the value is ``|z|`` and
    ``dF/ddelta_k = Re(conj(z) Tr(Uf' dU/ddelta_k rho)) / |z|``. Worst
    case: the state is held fixed. Arc-pair cross terms have zero real
    part, so this is the gradient of ``cos(L / 2)`` where the arc ends
    are simple eigenvalues.

    Returns
    -------
    F : float
    g : ndarray, shape (tau,)
    psi : ndarray or None
        Arc state (worst case) or ``None``.
    """
    _check_case(case)
    eigs, Useg, Pref = _segments(H_list, S_list, delta, dt)
    tau = len(H_list)
    N = Uf.shape[0]
    W = Uf.conj().T @ Pref[-1]
    if case == "avg":
        psi = None
        rho = np.eye(N, dtype=complex) / N
        z = np.trace(W) / N
    else:
        F, psi = arc_state(W)
        if F == 0.0:
            return 0.0, np.zeros(tau), psi
        rho = np.outer(psi, psi.conj())
        z = np.vdot(psi, W @ psi)
    F = float(abs(z))
    g = np.zeros(tau)
    if F == 0.0:
        return F, g, psi
    phase = np.conj(z) / F
    T = rho @ Uf.conj().T
    for k in range(tau - 1, -1, -1):
        lam, V = eigs[k]
        dU = dU_dmu_exact(lam, V, S_list[k], dt)
        M = Pref[k] @ T
        g[k] = float(np.real(phase * np.sum(dU * M.T)))
        T = T @ Useg[k]
    return F, g, psi


def sensitivity_gram(H_list: HList, S_list: HList, dt: float) -> Array:
    """Toggling-frame Gram matrix ``G_kl = Re Tr(Abar_k Abar_l) / N`` at delta = 0.

    ``A_k = i U_0' dU/ddelta_k`` is the first-order Hermitian generator of
    interval k; ``Abar_k`` its traceless part. Average-case infidelity of
    a small waveform grows with ``delta' G delta``, so leading
    eigenvectors of ``G`` point to coherently accumulating sign patterns.

    Returns
    -------
    ndarray, shape (tau, tau)
        Symmetric positive semidefinite.
    """
    tau = len(H_list)
    eigs, _, Pref = _segments(H_list, S_list, np.zeros(tau), dt)
    N = H_list[0].shape[0]
    rows = np.empty((tau, N * N), dtype=complex)
    for k in range(tau):
        lam, V = eigs[k]
        A = 1j * (Pref[k + 1].conj().T @ dU_dmu_exact(lam, V, S_list[k], dt) @ Pref[k])
        A = A - (np.trace(A) / N) * np.eye(N)
        rows[k] = A.ravel()
    G = np.real(rows @ rows.conj().T) / N
    return 0.5 * (G + G.T)


def _sign(v: Array) -> Array:
    """Sign vector with ``+1`` at zero entries."""
    return np.where(np.asarray(v) < 0, -1.0, 1.0)


def _normalised_eigvec(v: Array) -> Array:
    """Eigenvector with its largest-magnitude entry (first on a tie) positive."""
    i = int(np.argmax(np.abs(v)))
    return v if v[i] >= 0 else -v


def witness_directions(
    g0: Array, gram: Array, n_gram: int = 2, n_square: int = 6
) -> List[Tuple[str, Array]]:
    """Fixed sign directions (sup norm 1), in the order shared with MATLAB.

    ``gradient`` (``-sign(g0)``), ``const+``, ``const-``. Then for the
    ``n_gram`` leading eigenvectors ``v_j`` of ``gram`` (largest eigenvalue
    first, each normalised by :func:`_normalised_eigvec`): ``gram<j>+``
    (``sign(v_j)``) and ``gram<j>-``. Then square waves ``square<j>``,
    ``s_k = (-1)^floor((j + 1) (2k + 1) / (2 tau))`` for ``k = 0..tau-1``,
    with ``j`` sign changes, ``j = 1..n_square``.
    """
    g0 = np.asarray(g0, dtype=float).ravel()
    tau = g0.size
    out = [
        ("gradient", -_sign(g0)),
        ("const+", np.ones(tau)),
        ("const-", -np.ones(tau)),
    ]
    if n_gram > 0:
        _, V = np.linalg.eigh(np.asarray(gram, dtype=float))
        for j in range(min(n_gram, tau)):
            s = _sign(_normalised_eigvec(V[:, tau - 1 - j]))
            out.append((f"gram{j + 1}+", s))
            out.append((f"gram{j + 1}-", -s))
    k = np.arange(tau)
    for j in range(1, n_square + 1):
        out.append(
            (
                f"square{j}",
                np.where(((j + 1) * (2 * k + 1)) // (2 * tau) % 2 == 0, 1.0, -1.0),
            )
        )
    return out


def descend_box(
    fun: Callable[[Array], Tuple[float, Array, Optional[Array]]],
    x0: Array,
    m: float,
    target: float,
    maxiter: int = 100,
) -> Tuple[float, Array, Optional[Array], int, int]:
    """Projected gradient descent on ``[-m, m]^tau`` with Armijo backtracking.

    First trial step moves the largest gradient entry by ``m``. Step
    doubles after acceptance, halves (at most 40 times) on rejection.
    Stops at the first value below ``target``. Also stops when the
    projected step vanishes (``||dx||_inf <= 1e-12 m``), when no step is
    accepted, when a step gains less than ``1e-15``, or after
    ``maxiter`` accepted steps.

    Returns
    -------
    F, x, psi, iterations, evaluations
    """
    x = np.clip(np.asarray(x0, dtype=float), -m, m)
    F, g, psi = fun(x)
    evals = 1
    gmax = float(np.max(np.abs(g))) if g.size else 0.0
    t = m / gmax if gmax > 0 else 0.0
    it = 0
    while F >= target and it < maxiter and t > 0:
        accepted = False
        stationary = False
        for _ in range(40):
            xn = np.clip(x - t * g, -m, m)
            d = xn - x
            if float(np.max(np.abs(d))) <= 1e-12 * m:
                stationary = True
                break
            Fn, gn, psin = fun(xn)
            evals += 1
            if Fn <= F + 1e-4 * float(g @ d):
                accepted = True
                break
            t *= 0.5
        if not accepted or stationary:
            break
        gain = F - Fn
        x, F, g, psi = xn, Fn, gn, psin
        t *= 2.0
        it += 1
        if gain <= 1e-15:
            break
    return F, x, psi, it, evals


def ray_crossing(
    value: Callable[[Array], float],
    x: Array,
    target: float,
    steps: int = 50,
) -> Tuple[float, int]:
    """Bisect ``t`` in ``(0, 1]`` for ``value(t x) < target``.

    Requires ``value(x) < target``; assumes ``value(0) >= target``.
    Returns the violating end ``t`` (``t x`` below ``target``) and the
    evaluations spent.
    """
    lo, hi = 0.0, 1.0
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if value(mid * x) < target:
            hi = mid
        else:
            lo = mid
    return hi, steps


@dataclass
class TrajectoryWitness:
    """Result of :func:`trajectory_witness`.

    Attributes
    ----------
    found : bool
        Whether a waveform with value below ``target`` was found.
    m_adv : float
        ``max_k |delta_k|`` of the witness (NaN if none).
    F_adv : float
        Floating value: trace amplitude (average) or
        ``|<psi|Uf' U|psi>|`` at ``psi`` (worst case).
    delta : ndarray, shape (tau,) or None
        The waveform.
    psi : ndarray, shape (N,) or None
        Input state (worst case).
    m_ray : float
        Smallest crossing over the fixed rays (NaN if none).
    m_const : float
        Smallest crossing of the two constant rays (NaN if neither).
    start : str
        Start that gave the final witness (``ray:<label>``, ``warm`` or a
        direction label).
    levels : int
        Budget bisection levels.
    evaluations : int
        Fidelity evaluations.
    F0 : float
        Nominal value.
    """

    found: bool
    m_adv: float
    F_adv: float
    delta: Optional[Array]
    psi: Optional[Array]
    m_ray: float
    m_const: float
    start: str
    levels: int
    evaluations: int
    F0: float
    extra: dict = field(default_factory=dict)


def trajectory_witness(
    H_list: HList,
    S_list: HList,
    dt: float,
    Uf: Array,
    FT: float,
    case: str = "avg",
    *,
    m_cap: float = 1.0,
    rel_tol: float = 5e-3,
    maxiter: int = 100,
    margin: float = 1e-10,
    warm: Optional[Array] = None,
    n_gram: int = 2,
    n_square: int = 6,
    gram: Optional[Array] = None,
) -> TrajectoryWitness:
    """Smallest-amplitude violating waveform from the deterministic search.

    Steps: module docstring. ``target = FT - margin``.

    Parameters
    ----------
    H_list, S_list : lists of tau ndarrays, shape (N, N)
        Nominal interval Hamiltonians and structures.
    dt : float
        Interval length.
    Uf : ndarray, shape (N, N)
        Target unitary.
    FT : float
        Threshold.
    case : {"avg", "wc"}
        Average case, or worst case over input states.
    m_cap : float
        Largest amplitude probed (rays scan ``m_cap 2^-j``, j = 30..0).
    rel_tol : float
        Stop budget bisection when ``(hi - lo) / hi <= rel_tol``.
    maxiter : int
        Accepted descent steps per start.
    margin : float
        Required gap below ``FT``.
    warm : array_like, optional
        Waveform tried first as a direction, e.g. the average-case
        witness for the worst case (``F_wc <= F``).
    n_gram, n_square : int
        Gram eigenvectors and square waves among the directions.
    gram : ndarray, optional
        Precomputed :func:`sensitivity_gram`.

    Returns
    -------
    TrajectoryWitness
    """
    _check_case(case)
    target = FT - margin
    tau = len(H_list)
    counter = [0]

    def value(x):
        counter[0] += 1
        return trajectory_value(H_list, S_list, x, dt, Uf, case)[0]

    def fun(x):
        counter[0] += 1
        return trajectory_value_and_gradient(H_list, S_list, x, dt, Uf, case)

    F0, g0, _ = fun(np.zeros(tau))
    nan = float("nan")
    if F0 < target:
        _, psi = trajectory_value(H_list, S_list, np.zeros(tau), dt, Uf, case)
        return TrajectoryWitness(
            True, 0.0, F0, np.zeros(tau), psi, 0.0, 0.0, "nominal", 0, counter[0], F0
        )
    if gram is None:
        gram = sensitivity_gram(H_list, S_list, dt)
    dirs = witness_directions(g0, gram, n_gram, n_square)
    if warm is not None:
        w = np.asarray(warm, dtype=float).ravel()
        if w.size != tau:
            raise ValueError("warm must have length tau")
        if np.any(w):
            dirs = [("warm", w / float(np.max(np.abs(w))))] + dirs

    # 1. Rays.
    best = None  # (amplitude, x, label)
    m_const = nan
    for label, s in dirs:
        t_hit = None
        t_safe = 0.0
        for j in range(30, -1, -1):
            t = m_cap * 2.0**-j
            if value(t * s) < target:
                t_hit = t
                break
            t_safe = t
        if t_hit is None:
            continue
        lo, hi = t_safe, t_hit
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if value(mid * s) < target:
                hi = mid
            else:
                lo = mid
        amp = hi * float(np.max(np.abs(s)))
        if label in ("const+", "const-"):
            m_const = amp if np.isnan(m_const) else min(m_const, amp)
        if best is None or amp < best[0]:
            best = (amp, hi * s, "ray:" + label)
    m_ray = best[0] if best is not None else nan

    starts = [s for label, s in dirs if label != "warm"]
    labels = [label for label, _ in dirs if label != "warm"]

    def attempt(m, w):
        """Descent at budget m; returns (x, label) of a violation or None."""
        cand = []
        if w is not None:
            cand.append(("warm", w * (m / float(np.max(np.abs(w))))))
        cand += [(lab, m * s) for lab, s in zip(labels, starts, strict=True)]
        for lab, x0 in cand:
            F, x, _, _, _ = descend_box(fun, x0, m, target, maxiter)
            if F < target:
                return x, lab
        return None

    levels = 0
    if best is None:
        hit = attempt(m_cap, None)
        levels += 1
        if hit is None:
            return TrajectoryWitness(
                False, nan, nan, None, None, m_ray, m_const, "", levels, counter[0], F0
            )
        t, _ = ray_crossing(value, hit[0], target)
        x = t * hit[0]
        best = (float(np.max(np.abs(x))), x, hit[1])

    # 2. Budget bisection below the best witness.
    hi, w, start = best
    lo = 0.0
    while (hi - lo) / hi > rel_tol:
        mid = 0.5 * (lo + hi)
        levels += 1
        hit = attempt(mid, w)
        if hit is None:
            lo = mid
            continue
        t, _ = ray_crossing(value, hit[0], target)
        x = t * hit[0]
        # max|x| <= mid; may fall below lo (search not monotone in the
        # budget), ending bisection with a smaller witness.
        hi, w, start = float(np.max(np.abs(x))), x, hit[1]

    F_adv, psi = trajectory_value(H_list, S_list, w, dt, Uf, case)
    counter[0] += 1
    return TrajectoryWitness(
        bool(F_adv < target),
        float(np.max(np.abs(w))),
        float(F_adv),
        np.asarray(w, dtype=float),
        psi,
        m_ray,
        m_const,
        start,
        levels,
        counter[0],
        F0,
    )

# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Margins from the bound of Berberich et al., arXiv:2509.08481, Theorem 2.1.

Each control interval is one gate. The per-interval error generator is bounded
by Delta m ||Hhat^(k)||_2. ``uncertainty='independent'`` gives the trajectory
margin M^B_tv; ``'systematic'`` gives the constant-perturbation margin M^B.
The nominal error is absorbed angularly, as for Kosut M^K. Their F_B is the
square of this package's trace fidelity. ``centred=True`` applies the
bound to ``Hhat^(k) - c_k I``
(:func:`qrobustness.kosut.centre_structures`). F_B is invariant under a
scalar-shift global phase, so ``w_k`` becomes the half-spread of
``Hhat^(k)``. :func:`best_shift_margin` selects the largest-margin shift;
``'independent'`` uses per-interval centring (minimises every ``w_k``);
``'systematic'`` searches a constant shift (centring does not minimise
``w_avg``).

Circuit bound, Eq. (11) of arXiv:2509.08481v2 (Theorem 2.1):
:func:`interval_error_generators`, :func:`circuit_terms`,
:func:`circuit_static_margin` (constant offsets, exact at each offset),
:func:`circuit_trajectory_coefficients` (bounded measurable trajectories,
stated relaxation). See section comments below.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import asin, inf, isfinite, pi, sin
from typing import Optional, Sequence

import numpy as np
from scipy.linalg import schur

from .core import segment_eig, segment_propagator
from .lengthspace import interaction_pieces, quadratic_radius

from .kosut import (
    UncertaintyRates,
    _spectral_norm,
    centre_structures,
    maximise_scalar,
    shift_model,
    spectral_centre,
    time_averaged_structure,
)

Array = np.ndarray
HList = Sequence[Array]

UNCERTAINTIES = ("independent", "systematic")

__all__ = [
    "BerberichMargin",
    "margin",
    "best_shift_margin",
    "systematic_margin_value",
    "UNCERTAINTIES",
    "CIRCUIT_FORMS",
    "interval_error_generators",
    "circuit_terms",
    "circuit_angle",
    "circuit_certifies",
    "CircuitStaticMargin",
    "circuit_static_margin",
    "CircuitTrajectory",
    "circuit_trajectory_coefficients",
    "circuit_trajectory_terms",
    "circuit_trajectory_margin",
]


@dataclass
class BerberichMargin:
    """Margin implied by the Berberich et al. bound, with the bound's coefficients."""

    m: float  #: certified sup-norm (or constant) budget
    uncertainty: str  #: 'independent' (trajectory) or 'systematic'
    s_T: float  #: angle budget sin(arccos FT - theta_0)
    a: float  #: quadratic coefficient of X(m) = a m^2 + b m
    b: float  #: linear coefficient
    w_max: float  #: max_k ||Hhat^(k)||_2
    w_mean: float  #: mean_k ||Hhat^(k)||_2
    gamma: float  #: effective gamma at the returned margin
    magnus_ok: bool  #: m Delta w_max < pi holds (required for both forms)
    vacuous: bool  #: True if the nominal angle exhausts the budget
    shift: float = float("nan")  #: constant shift d applied (NaN: none)
    shift_family: str = ""  #: '', 'const' or 'mid' (see kosut.shifted_rates)


def margin(
    H_list: HList,
    dH_list: HList,
    dt: float,
    FT: float,
    nominal_error: float = 0.0,
    uncertainty: str = "independent",
    rates: Optional[UncertaintyRates] = None,
    centred: bool = False,
    shift: Optional[float] = None,
) -> BerberichMargin:
    """Largest budget m certified by the Berberich et al. bound for one controller.

    Parameters
    ----------
    H_list : sequence of (N, N) arrays
        Nominal Hamiltonians H^(k), one per interval.
    dH_list : sequence of (N, N) arrays
        Perturbation structures Hhat^(k), one per interval.
    dt : float
        Interval length Delta.
    FT : float
        Fidelity threshold F_T, 0 < F_T < 1.
    nominal_error : float
        Nominal error 1 - F_0, in [0, 1].
    uncertainty : str
        ``'independent'`` (trajectory class, M^B_tv) or ``'systematic'``
        (constant class, M^B).
    rates : UncertaintyRates, optional
        Precomputed Kosut measures; ``'systematic'`` only. With ``centred``
        they must be centred too.
    centred : bool
        Use the centred structures ``Hhat^(k) - c_k I`` (default False).
    shift : float, optional
        Subtract ``shift * I`` from every structure (after centring).

    Returns
    -------
    BerberichMargin
        ``m`` is the margin. ``vacuous`` True (and ``m = 0``) when nominal
        angle theta_0 exhausts arccos F_T. A margin violating the
        principal-logarithm condition raises ValueError.
    """
    if uncertainty not in UNCERTAINTIES:
        raise ValueError(
            f"Unknown uncertainty={uncertainty!r}; expected one of {UNCERTAINTIES}"
        )
    if not (0.0 < FT < 1.0):
        raise ValueError("FT must satisfy 0 < FT < 1")
    if rates is not None:
        r_shift = float(getattr(rates, "shift", float("nan")))
        same_shift = (shift is None and np.isnan(r_shift)) or (
            shift is not None and r_shift == float(shift)
        )
        if bool(getattr(rates, "centred", False)) != bool(centred) or not same_shift:
            raise ValueError("rates and the requested shift disagree")
    if centred:
        dH_list = centre_structures(dH_list)
    if shift is not None:
        dH_list = [
            np.asarray(A, dtype=complex) - float(shift) * np.eye(np.asarray(A).shape[0])
            for A in dH_list
        ]
    tau = len(H_list)
    w = np.array([_spectral_norm(np.asarray(Hh)) for Hh in dH_list])
    w_max = float(np.max(w))
    w_mean = float(np.mean(w))

    # Reject rather than clamp: an out-of-range value would give a NaN margin.
    if not 0.0 <= nominal_error <= 1.0:
        raise ValueError("nominal_error must satisfy 0 <= nominal_error <= 1")
    theta_0 = float(np.arccos(min(1.0, 1.0 - nominal_error)))
    budget = float(np.arccos(FT)) - theta_0
    if budget <= 0.0 or w_max <= 0.0:
        return BerberichMargin(
            m=0.0,
            uncertainty=uncertainty,
            s_T=0.0,
            a=np.nan,
            b=np.nan,
            w_max=w_max,
            w_mean=w_mean,
            gamma=np.nan,
            magnus_ok=True,
            vacuous=True,
        )
    s_T = float(np.sin(budget))

    # X(m) = tau ((tau-1)/2 delta(m)^2 + ||G||(m)), delta(m) = dt m w_max.
    a_depth = tau * (tau - 1) / 2.0 * (dt * w_max) ** 2
    if uncertainty == "independent":
        a = a_depth
        b = tau * dt * w_mean
    else:  # systematic
        if rates is None:
            w_avg = _spectral_norm(time_averaged_structure(H_list, dH_list, dt))
        else:
            w_avg = rates.w_avg
        T = tau * dt
        a = a_depth + dt**2 * float(np.sum(w**2)) / 2.0
        b = T * w_avg
    m = 2.0 * s_T / (b + np.sqrt(b * b + 4.0 * a * s_T))
    delta = dt * m * w_max
    gamma = (b * m + (a - a_depth) * m * m) / (tau * delta) if delta > 0 else np.nan
    # Both forms read each interval error unitary through its principal
    # logarithm, whose norm is bounded by dt m w_k only while dt m w_max < pi.
    magnus_ok = bool(m * dt * w_max < np.pi)
    if not magnus_ok:
        raise ValueError(
            f"Magnus (principal-logarithm) condition failed for {uncertainty}"
        )
    return BerberichMargin(
        m=float(m),
        uncertainty=uncertainty,
        s_T=s_T,
        a=float(a),
        b=float(b),
        w_max=w_max,
        w_mean=w_mean,
        gamma=float(gamma),
        magnus_ok=magnus_ok,
        vacuous=False,
        shift=float("nan") if shift is None else float(shift),
        shift_family="mid" if centred else ("const" if shift is not None else ""),
    )


def systematic_margin_value(model, d: float, budget: float, tau: int, dt: float):
    """M^B (systematic) of a :class:`qrobustness.kosut.ShiftModel` at shift ``d``.

    ``budget`` is ``arccos F_T - theta_0``. No Magnus check (selection only).
    """
    if budget <= 0.0:
        return 0.0
    s_T = np.sin(budget)
    w = model.norms(d)
    w_max = float(np.max(w))
    a = tau * (tau - 1) / 2.0 * (dt * w_max) ** 2 + dt**2 * float(np.sum(w**2)) / 2.0
    b = tau * dt * model.w_avg(d)
    if a <= 0.0 and b <= 0.0:
        return float("inf")
    return float(2.0 * s_T / (b + np.sqrt(b * b + 4.0 * a * s_T)))


def best_shift_margin(
    H_list: HList,
    dH_list: HList,
    dt: float,
    FT: float,
    nominal_error: float = 0.0,
    uncertainty: str = "independent",
) -> BerberichMargin:
    """M^B at the scalar shift of the structures that maximises it.

    Each interval is a gate: shift ``c_k I`` per interval is a global
    phase, every choice valid. ``'independent'``: ``a``, ``b`` grow with
    ``max_k w_k`` and ``mean_k w_k``; per-interval centring minimises
    every ``w_k = ||Hhat^(k) - c_k I||_2``, hence optimal.
    ``'systematic'``: centring does not minimise
    ``b = T ||<Htil> - cbar I||_2``; search constant ``d`` of
    ``Hhat^(k) - d I`` with :func:`qrobustness.kosut.maximise_scalar`.
    Unequal spectral centres also search centred structures. ``d = 0``
    and the centring are candidates: never worse than either.
    """
    if uncertainty == "independent":
        out = margin(H_list, dH_list, dt, FT, nominal_error, uncertainty, centred=True)
        return out
    if uncertainty not in UNCERTAINTIES:
        raise ValueError(
            f"Unknown uncertainty={uncertainty!r}; expected one of {UNCERTAINTIES}"
        )
    if not 0.0 <= nominal_error <= 1.0:
        raise ValueError("nominal_error must satisfy 0 <= nominal_error <= 1")
    theta_0 = float(np.arccos(min(1.0, 1.0 - nominal_error)))
    budget = float(np.arccos(FT)) - theta_0
    tau = len(H_list)
    mids = [spectral_centre(A) for A in dH_list]
    uniform = len(set(mids)) == 1
    families = [("const", False)] + ([] if uniform else [("mid", True)])
    best = None
    for name, centred in families:
        S = centre_structures(dH_list) if centred else list(dH_list)
        model = shift_model(H_list, S, dt, float("nan"), bounds=False)

        def value(d, model=model):
            return systematic_margin_value(model, d, budget, tau, dt)

        lo, hi = model.interval()
        extra = (0.0, mids[0]) if (name == "const" and uniform) else (0.0,)
        d, m = maximise_scalar(value, lo, hi, extra=extra)
        if best is None or m > best[2]:
            best = (name, centred, d, m)
    name, centred, d, _ = best
    out = margin(
        H_list, dH_list, dt, FT, nominal_error, "systematic", centred=centred, shift=d
    )
    out.shift_family = name
    return out


# ---------------------------------------------------------------------------
# The full circuit bound, arXiv:2509.08481v2, Theorem 2.1, Eq. (11)
# ---------------------------------------------------------------------------
#
# Statement (v2). Gates Ubar_j = exp(-i Hbar_j), j = 1..N. Noisy gates
# U_j = Ubar_j U_e,j, U_e,j = exp(-i H_e,j), H_e,j Hermitian.
# G_j = Vbar_j' H_e,j Vbar_j, Vbar_1 = I, Vbar_j = Ubar_(j-1) ... Ubar_1.
# F(Ubar, U) = |Tr(Ubar' U) / d|^2:
#     F(Ubar, U) >= 1 - X^2,
#     X = (1/2) sum_j || sum_(k>j) [G_j, G_k] ||_2 + || sum_j G_j ||_2.
# Holds for any Hermitian H_e,j with U_e,j = exp(-i H_e,j). No logarithm
# branch is prescribed. The proof bounds ||R - I||_2 <= X for
# R = Ubar' U = exp(-i G_N) ... exp(-i G_1), using
# ||R - Rbar||_2 <= C (Childs et al., Prop. 9; C the commutator sum) and
# ||Rbar - I||_2 <= ||sum_j G_j||_2, Rbar = exp(-i sum_j G_j).
#
# Here gates are control intervals: Ubar_k = exp(-i dt H^(k)). For
# constant offset x, U_e,k = Ubar_k' exp(-i dt (H^(k) + x Hhat^(k))),
# read through its principal logarithm. Replacing G_j by G_j - c_j I
# turns U into exp(i sum_j c_j) U, leaving F and every commutator
# unchanged, and replacing the last term by ||S - c I||_2 with
# S = sum_j G_j, c = sum_j c_j. The minimum over c is the half-spread
# ||S||_c = (lambda_max(S) - lambda_min(S)) / 2 at the spectral centre.
# circuit_terms returns (C, ||S||_c): for every fixed offset, the
# smallest value of the bound over scalar shifts.
#
# Certificates from (C, s = ||S||_c) and angle budget
# beta = arccos F_T - arccos F_0 (angular absorption of the nominal
# error; valid because arccos of the trace amplitude and the worst-case
# angle are metrics on the projective unitary group):
#   'trace'    (theorem as stated): 1 - X^2 >= cos^2 beta, i.e.
#              C + s <= sin beta; certifies squared trace fidelity.
#   'spectral' (from the proof): R' = exp(i c) R is within C of
#              exp(-i (S - c I)), eigenphases in [-s, s]. Bauer-Fike for
#              normal Rbar: every eigenvalue of R' is within chord C of
#              that arc, i.e. angle 2 asin(C / 2). Numerical range of R'
#              is the hull of its eigenvalues, so
#              F_wc(R) >= cos(s + 2 asin(C / 2)) while the angle is at
#              most pi / 2. Certificate: s + 2 asin(C / 2) <= beta.
#              Bounds the worst case over input states (worst-case beta)
#              and, since F >= F_wc, the trace amplitude (average beta).
# The proof does not bound log R: both steps compare unitaries in the
# operator norm.

#: Certificate forms (see the section comment above).
CIRCUIT_FORMS = ("trace", "spectral")
#: Relative grid step of the floating first-crossing search, static class.
CIRCUIT_GRID = 128
#: Relative width at which the margin bisections stop.
CIRCUIT_REL_TOL = 1e-12
#: Grid steps after which the static search stops unresolved.
CIRCUIT_MAX_STEPS = 20000
#: Pieces per interval of the trajectory Gram data (as worstcase.worst_case_box).
CIRCUIT_Q = 8
#: Largest interval eigenphase the static search accepts (principal branch).
CIRCUIT_PHASE_MAX = 3.0


def _hermitian_spectral(A: Array) -> float:
    """Spectral norm of the Hermitian part of ``A``."""
    w = np.linalg.eigvalsh(0.5 * (A + A.conj().T))
    return float(max(abs(w[0]), abs(w[-1])))


def _hermitian_half_spread(A: Array) -> float:
    """Half-spread ``(lambda_max - lambda_min) / 2`` of the Hermitian part of ``A``."""
    w = np.linalg.eigvalsh(0.5 * (A + A.conj().T))
    return float(0.5 * (w[-1] - w[0]))


def interval_error_generators(
    H_list: HList, dH_list: HList, dt: float, x: float
) -> tuple[list[Array], float]:
    """Interaction generators ``G_k`` of Eq. (11) for a constant offset ``x``.

    Interval ``k`` is gate ``k``: ``Ubar_k = exp(-i dt H^(k))``,
    ``W_k = Ubar_k' exp(-i dt (H^(k) + x Hhat^(k)))``,
    ``G_k = Vbar_k' (i log W_k) Vbar_k``. ``Vbar_k`` is the nominal
    propagator before interval ``k``. ``log`` is the principal logarithm
    (eigenphases in ``(-pi, pi]``) from a complex Schur form of unitary
    ``W_k``.

    Returns
    -------
    G : list of (N, N) Hermitian arrays
    max_phase : float
        Largest eigenphase magnitude of the ``W_k``. The branch is
        unambiguous while it is below pi.
    """
    N = np.asarray(H_list[0]).shape[0]
    V = np.eye(N, dtype=complex)
    out = []
    max_phase = 0.0
    for H, A in zip(H_list, dH_list, strict=True):
        H = np.asarray(H, dtype=complex)
        A = np.asarray(A, dtype=complex)
        lam, Q = segment_eig(H)
        U0 = segment_propagator(lam, Q, dt)
        lam1, Q1 = segment_eig(H + x * A)
        U1 = segment_propagator(lam1, Q1, dt)
        W = V.conj().T @ (U0.conj().T @ U1) @ V
        T, Z = schur(W, output="complex")
        phases = np.angle(np.diag(T))
        G = (Z * (-phases)) @ Z.conj().T
        out.append(0.5 * (G + G.conj().T))
        max_phase = max(max_phase, float(np.max(np.abs(phases))))
        V = U0 @ V
    return out, max_phase


def circuit_terms(G_list: HList) -> tuple[float, float]:
    """The two terms of Eq. (11) at the optimal scalar shift.

    Returns ``(C, s)``. Here ``C = (1/2) sum_j ||[G_j, sum_(k>j) G_k]||_2``
    and ``s = ||sum_j G_j||_c``, the half-spread. That half-spread equals
    ``min_c ||sum_j G_j - c I||_2`` (see the section comment).
    """
    N = np.asarray(G_list[0]).shape[0]
    later = np.zeros((N, N), dtype=complex)
    comm = 0.0
    for G in reversed(list(G_list)):
        G = np.asarray(G, dtype=complex)
        comm += 0.5 * _hermitian_spectral(1j * (G @ later - later @ G))
        later = later + G
    return comm, _hermitian_half_spread(later)


def circuit_angle(comm: float, spread: float, form: str = "trace") -> float:
    """The quantity a form compares with its budget.

    ``'trace'``: ``X = C + s``, certified when ``X <= sin(beta)``.
    ``'spectral'``: ``s + 2 asin(C / 2)`` (``inf`` for ``C > 2``).
    Certified when that quantity is at most ``beta``.
    """
    if form == "trace":
        return comm + spread
    if form == "spectral":
        return spread + 2.0 * asin(comm / 2.0) if comm <= 2.0 else inf
    raise ValueError(f"Unknown form={form!r}; expected one of {CIRCUIT_FORMS}")


def circuit_certifies(comm: float, spread: float, budget: float, form: str) -> bool:
    """Whether ``(C, s)`` certifies the angle budget ``beta`` (0 < beta <= pi/2)."""
    if not 0.0 < budget <= 0.5 * pi:
        return False
    value = circuit_angle(comm, spread, form)
    return value <= (sin(budget) if form == "trace" else budget)


@dataclass
class CircuitStaticMargin:
    """Constant-offset margin of the circuit bound along both signs of a ray."""

    m: float  #: symmetric margin min(m_plus, m_minus)
    m_plus: float  #: first crossing on the positive ray
    m_minus: float  #: first crossing on the negative ray
    form: str  #: 'trace' or 'spectral'
    budget: float  #: angle budget beta
    n_evals: int  #: bound evaluations (both rays)
    max_phase: float  #: largest interval eigenphase at an accepted offset
    resolved: bool  #: False if a ray hit CIRCUIT_MAX_STEPS


def _triangle_scale(w: Array, dt: float, target: float) -> float:
    """Largest m with dt sum_k w_k m + dt^2 sum_(j<k) w_j w_k m^2 <= target."""
    lin = dt * float(np.sum(w))
    tail = np.cumsum(w[::-1])[::-1]
    quad = dt * dt * float(np.sum(w[:-1] * tail[1:]))
    return quadratic_radius(lin, quad, target)


def circuit_static_margin(
    H_list: HList,
    dH_list: HList,
    dt: float,
    budget: float,
    form: str = "trace",
    grid: int = CIRCUIT_GRID,
    rel_tol: float = CIRCUIT_REL_TOL,
    max_steps: int = CIRCUIT_MAX_STEPS,
) -> CircuitStaticMargin:
    """Margin of Eq. (11) for constant offsets ``x Hhat^(k)``, floating point.

    Evaluates the bound exactly at each offset (:func:`circuit_terms` of
    :func:`interval_error_generators`). Need not be monotone in ``|x|``.
    Each ray is scanned outward from 0 with steps ``max(m0, x) / grid``
    (``m0`` the triangle estimate) to the first uncertified offset, then
    bisected to ``rel_tol``. A crossing narrower than a grid step can be
    missed. Floating point; scripts/certify_circuit_bound.py covers the
    certified segment with interval evaluations. Interval eigenphases
    reaching CIRCUIT_PHASE_MAX count as not certified.
    """
    if form not in CIRCUIT_FORMS:
        raise ValueError(f"Unknown form={form!r}; expected one of {CIRCUIT_FORMS}")
    if not 0.0 < budget <= 0.5 * pi:
        return CircuitStaticMargin(0.0, 0.0, 0.0, form, budget, 0, 0.0, True)
    w = np.array([_hermitian_half_spread(np.asarray(A)) for A in dH_list])
    if not np.any(w > 0):
        return CircuitStaticMargin(inf, inf, inf, form, budget, 0, 0.0, True)
    m0 = _triangle_scale(w, dt, sin(budget))
    seen = [0.0]

    def ok(x):
        G, phase = interval_error_generators(H_list, dH_list, dt, x)
        if phase >= CIRCUIT_PHASE_MAX:
            return False
        good = circuit_certifies(*circuit_terms(G), budget, form)
        if good:
            seen[0] = max(seen[0], phase)
        return good

    n = 0
    resolved = True
    rays = []
    for sign in (1.0, -1.0):
        x, steps = 0.0, 0
        while True:
            nxt = x + max(m0, x) / grid
            n += 1
            steps += 1
            if not ok(sign * nxt):
                break
            x = nxt
            if steps >= max_steps:
                resolved = False
                nxt = None
                break
        if nxt is not None:
            lo, hi = x, nxt
            while hi - lo > rel_tol * hi:
                mid = 0.5 * (lo + hi)
                n += 1
                if ok(sign * mid):
                    lo = mid
                else:
                    hi = mid
            x = lo
        rays.append(x)
    return CircuitStaticMargin(
        m=min(rays),
        m_plus=rays[0],
        m_minus=rays[1],
        form=form,
        budget=budget,
        n_evals=n,
        max_phase=seen[0],
        resolved=resolved,
    )


def _within_remainder(w: float, c: float, dt: float) -> float:
    """``(1/2) int_0^dt (dt - t) min(2 w^2, 2 w c t) dt``.

    Bounds ``(1/2) int int_(s<u) ||[K(s), K(u)]||_2`` over one interval of
    length ``dt``. Here ``K(t) = Vbar' e^(iHt) Hhat e^(-iHt) Vbar``.
    ``||[K(s), K(u)]||_2 <= 2 w min(w, c (u - s))``, with
    ``w = ||Hhat||_c`` and ``c = ||[H, Hhat]||_2``.
    """
    if w == 0.0 or c == 0.0:
        return 0.0
    t_star = w / c
    if t_star >= dt:
        return w * c * dt**3 / 6.0
    return (
        w * c * (dt * t_star**2 / 2.0 - t_star**3 / 3.0)
        + w * w * (dt - t_star) ** 2 / 2.0
    )


@dataclass
class CircuitTrajectory:
    """Relaxation of Eq. (11) over trajectories ``|delta(t)| <= m``.

    Gate ``k`` is interval ``k``. Time-ordered error
    ``E_k = T exp(-i int_(I_k) delta K)``, interaction frame
    ``K(t) = U_0(t)' Hhat(t) U_0(t)``. ``w_k = ||Hhat^(k)||_c``,
    ``phi_k = m dt w_k``, ``G_k = i log(exp(i c_k) E_k)``, ``c_k`` phase
    of the spectral centre of ``Hhat^(k)``. Then:

    (a) ``||G_k||_2 <= phi_k`` while ``phi_k < pi``: eigenphases of
        ``E_k`` move at speed at most ``|delta| ||K - centre||_2``.
    (b) ``G_k = A_k + R_k``, ``A_k = int_(I_k) delta (K - centre)``,
        ``||R_k||_2 <= r_k = kappa(phi_k) m^2 rho_k``,
        ``kappa(phi) = phi / sin(phi)``. Childs et al. Prop. 9 in the
        continuum limit: ``||E_k - exp(-i A_k)||_2 <= m^2 rho_k``
        (:func:`_within_remainder`). For unitaries ``U, V`` with
        eigenphases in ``[-phi, phi]``, ``phi < pi``,
        ``||log U - log V||_2 <= kappa(phi) ||U - V||_2``. Proof uses
        ``log Z = int_0^1 (Z - I) (I + t (Z - I))^-1 dt`` and
        ``||(I + t (Z - I))^-1||_2^2 <= 1 / (1 - 2 t (1 - t) (1 - cos phi))``,
        whose integral is ``phi / sin(phi)``.
    (c) ``||sum_(k>=j) A_k||_c <= m a_j`` for every window. ``a_j`` is the
        smaller of triangle bound ``sum_(k>=j) dt w_k`` and the Gram bound
        of :func:`qrobustness.worstcase.worst_case_box` on the window
        (``||X||_c <= ||Xbar||_F / sqrt(2)``).

    ``P_j = sum_(k>=j) phi_k``, ``Q_j = sum_(k>=j) r_k``,
    ``||[A, B]||_2 <= 2 ||A||_c ||B||_c``:
        ``s <= min(P_1, m a_1 + Q_1)``,
        ``C <= sum_j phi_j min(P_(j+1), m a_(j+1) + Q_(j+1))``.
    Both bounds are nondecreasing in ``m``, so the certified set is an
    interval and :meth:`margin` bisects it. Replacing the second bracket
    by ``P_(j+1)`` and the first by ``P_1`` recovers :func:`margin`
    (``'independent'``, centred) with ``sum_(j<k) w_j w_k`` in place of
    ``tau (tau - 1) w_max^2 / 2``. This relaxation is never weaker.
    """

    dt: float
    w: Array  #: ||Hhat^(k)||_c per interval
    comm: Array  #: ||[H^(k), Hhat^(k)]||_2 per interval
    rho: Array  #: within-interval remainder coefficients rho_k
    a_suffix: Array  #: window bounds a_j, j = 0..tau (a_tau = 0)
    a_gram: float  #: Gram bound of the whole pulse (unit m)
    a_tri: float  #: triangle bound of the whole pulse (unit m)

    def terms(self, m: float) -> tuple[float, float]:
        """Upper bounds ``(C, s)`` over ``|delta(t)| <= m`` (``inf`` past pi)."""
        phi = m * self.dt * self.w
        if np.any(phi >= pi):
            return inf, inf
        kappa = np.ones_like(phi)
        nz = phi > 0
        kappa[nz] = phi[nz] / np.sin(phi[nz])
        r = kappa * m * m * self.rho
        P = np.concatenate([np.cumsum(phi[::-1])[::-1], [0.0]])
        Q = np.concatenate([np.cumsum(r[::-1])[::-1], [0.0]])
        later = np.minimum(P[1:], m * self.a_suffix[1:] + Q[1:])
        comm = float(np.sum(phi * later))
        spread = float(min(P[0], m * self.a_suffix[0] + Q[0]))
        return comm, spread

    def certifies(self, m: float, budget: float, form: str = "trace") -> bool:
        """Whether every trajectory with ``|delta(t)| <= m`` is certified."""
        return circuit_certifies(*self.terms(m), budget, form)

    def margin(
        self, budget: float, form: str = "trace", rel_tol: float = CIRCUIT_REL_TOL
    ) -> float:
        """Largest certified ``m`` (bisection on the monotone bounds)."""
        if form not in CIRCUIT_FORMS:
            raise ValueError(f"Unknown form={form!r}; expected one of {CIRCUIT_FORMS}")
        if not 0.0 < budget <= 0.5 * pi:
            return 0.0
        if not np.any(self.w > 0):
            return inf
        hi = _triangle_scale(self.w, self.dt, sin(budget))
        lo = 0.0
        while self.certifies(hi, budget, form):
            lo, hi = hi, 2.0 * hi
            if not isfinite(hi):
                return inf
        while hi - lo > rel_tol * hi:
            mid = 0.5 * (lo + hi)
            if self.certifies(mid, budget, form):
                lo = mid
            else:
                hi = mid
        return lo


def circuit_trajectory_coefficients(
    H_list: HList, dH_list: HList, dt: float, q: int = CIRCUIT_Q
) -> CircuitTrajectory:
    """Coefficients of the trajectory relaxation :class:`CircuitTrajectory`.

    Window Gram bounds use ``q`` pieces per interval, midpoint values of
    the traceless interaction-picture structure, and slope term
    ``sum ||[H, Hhat]||_F h^2 * sum ||Hbar||_F h / 2`` of the window, as
    :func:`qrobustness.worstcase.worst_case_box` for the whole pulse.
    Floating point; scripts/certify_circuit_bound.py encloses the same
    quantities.
    """
    tau = len(H_list)
    w = np.array(
        [_hermitian_half_spread(np.asarray(A, dtype=complex)) for A in dH_list]
    )
    comm = np.array(
        [
            _hermitian_spectral(
                1j
                * (
                    np.asarray(H, dtype=complex) @ np.asarray(A, dtype=complex)
                    - np.asarray(A, dtype=complex) @ np.asarray(H, dtype=complex)
                )
            )
            for H, A in zip(H_list, dH_list, strict=True)
        ]
    )
    rho = np.array(
        [_within_remainder(wk, ck, dt) for wk, ck in zip(w, comm, strict=True)]
    )
    pieces = interaction_pieces(H_list, [dH_list], dt, q)
    h = np.array([pc["h"] for pc in pieces])
    flat = np.array([pc["mid"][0].reshape(-1) * pc["h"] for pc in pieces])
    gram = np.abs(np.real(flat.conj() @ flat.T))
    # 2-D suffix sums: main[a] = sum_(i, j >= a) |gram_ij|.
    cum = gram[::-1, ::-1].cumsum(axis=0).cumsum(axis=1)[::-1, ::-1]
    main = np.concatenate([np.diag(cum), [0.0]])
    slope = np.concatenate(
        [
            np.cumsum((np.array([pc["deriv"][0] for pc in pieces]) * h * h)[::-1])[
                ::-1
            ],
            [0.0],
        ]
    )
    norms = np.concatenate(
        [np.cumsum((np.array([pc["fro"][0] for pc in pieces]) * h)[::-1])[::-1], [0.0]]
    )
    gram_bound = np.sqrt(main / 2.0 + slope * norms / 4.0)[::q][: tau + 1]
    tri = np.concatenate([np.cumsum((dt * w)[::-1])[::-1], [0.0]])
    a_suffix = np.minimum(tri, gram_bound)
    a_suffix[tau] = 0.0
    return CircuitTrajectory(
        dt=float(dt),
        w=w,
        comm=comm,
        rho=rho,
        a_suffix=a_suffix,
        a_gram=float(gram_bound[0]),
        a_tri=float(tri[0]),
    )


def circuit_trajectory_terms(tr: CircuitTrajectory, m: float) -> tuple[float, float]:
    """:meth:`CircuitTrajectory.terms` as a function (name shared with MATLAB)."""
    return tr.terms(m)


def circuit_trajectory_margin(
    tr: CircuitTrajectory, budget: float, form: str = "trace"
) -> float:
    """:meth:`CircuitTrajectory.margin` as a function (name shared with MATLAB)."""
    return tr.margin(budget, form)

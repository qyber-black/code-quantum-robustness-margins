# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""State-fidelity margins for pure states under structured Hamiltonian
perturbations.

Half spread ||X||_c, state speed C^st and its joint gauge, preparation
speed C_prep of a gapped eigenvector. State propagation, fidelity,
Fubini-Study angle, angular or Lipschitz state margin, uniform
trajectory radii.

Symmetry sectors: Hermitian S commuting with the preparation
Hamiltonian and its derivative makes every eigenspace of S an invariant
orthogonal block; an eigenvector stays in its block along the ray. Gap,
half-spread and link bounds then hold for the restricted operators;
only that block's eigenvalues separate the prepared state. Optional
``symmetry`` and ``basis`` select the restriction
(:func:`symmetry_sector`); otherwise the whole space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Tuple

import numpy as np

from .core import Array, HList, MarginResult, iterative_margin

__all__ = [
    "TrajectoryRadius",
    "eigen_link_angle",
    "preparation_chain_angle",
    "restrict_to_sector",
    "symmetry_sector",
    "fs_angle",
    "gapped_preparation_radius",
    "integrated_preparation_radius",
    "half_spread",
    "nondegenerate_eigenvector",
    "preparation_speed",
    "propagate_state",
    "state_angular_margin",
    "state_fidelity",
    "state_lipschitz_constant",
    "state_speed",
    "state_speed_joint",
    "trajectory_radius",
]


#: Relative tolerance of the Hermiticity, commutation and invariance checks.
SYMMETRY_TOL = 1e-9
#: Relative tolerance that separates the eigenvalues of a symmetry.
SECTOR_TOL = 1e-8


def restrict_to_sector(A: Array, basis: Array) -> Array:
    """Restriction W' A W of a Hermitian matrix to an invariant subspace.

    Parameters
    ----------
    A : (N, N) array
        Hermitian matrix.
    basis : (N, m) array
        Orthonormal basis W of a subspace that A leaves invariant (for
        instance from :func:`symmetry_sector`).

    Returns
    -------
    (m, m) array
        W' A W, Hermitian. Raises ValueError if ||A W - W (W' A W)||_F
        exceeds ``SYMMETRY_TOL`` max(1, ||A||_F).
    """
    A = np.asarray(A, dtype=complex)
    W = np.asarray(basis, dtype=complex)
    R = W.conj().T @ A @ W
    leak = np.linalg.norm(A @ W - W @ R)
    if leak > SYMMETRY_TOL * max(1.0, float(np.linalg.norm(A))):
        raise ValueError("The operator does not leave the sector invariant")
    return 0.5 * (R + R.conj().T)


def symmetry_sector(H: Array, symmetry: Array, index: int = 0) -> Tuple[Array, int]:
    """Eigenspace of a symmetry that holds eigenvector ``index`` of ``H``.

    Parameters
    ----------
    H : (N, N) array
        Hermitian matrix; must commute with ``symmetry``.
    symmetry : (N, N) array
        Hermitian S (conserved quantity, projector, or Hermitian unitary
        such as a parity). Eigenvalues within ``SECTOR_TOL`` (relative)
        form one sector.
    index : int
        Eigenvalue index of H in ascending order over the whole space.

    Returns
    -------
    basis : (N, m) array
        Orthonormal basis W of the sector (an eigenspace of S).
    level : int
        Index, in ascending order, of the same eigenvalue of W' H W.

    Raises ValueError if S is not Hermitian, does not commute with H, or
    the eigenvalue is degenerate across sectors (sector ambiguous).
    """
    H = np.asarray(H, dtype=complex)
    S = np.asarray(symmetry, dtype=complex)
    scale_s = max(1.0, float(np.linalg.norm(S)))
    if np.linalg.norm(S - S.conj().T) > SYMMETRY_TOL * scale_s:
        raise ValueError("The symmetry must be Hermitian")
    if np.linalg.norm(H @ S - S @ H) > SYMMETRY_TOL * scale_s * max(
        1.0, float(np.linalg.norm(H))
    ):
        raise ValueError("The symmetry does not commute with H")
    ws, Vs = np.linalg.eigh(0.5 * (S + S.conj().T))
    tol = SECTOR_TOL * max(1.0, float(np.max(np.abs(ws))))
    cuts = [0] + [i for i in range(1, ws.size) if ws[i] - ws[i - 1] > tol]
    cuts.append(ws.size)
    bases, values, owner = [], [], []
    for c in range(len(cuts) - 1):
        W = Vs[:, cuts[c] : cuts[c + 1]]
        w = np.linalg.eigvalsh(restrict_to_sector(H, W))
        bases.append(W)
        values.extend(w.tolist())
        owner.extend([c] * w.size)
    values, owner = np.asarray(values), np.asarray(owner)
    order = np.argsort(values, kind="stable")
    value, sector = values[order[index]], owner[order[index]]
    deg = 64 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(values))))
    if np.any((owner != sector) & (np.abs(values - value) <= deg)):
        raise ValueError(
            "The eigenvalue is degenerate across symmetry sectors; the sector is ambiguous"
        )
    level = int(np.sum(owner[order[:index]] == sector))
    return bases[sector], level


def half_spread(H: Array, basis: Array | None = None) -> float:
    """Half spread ||H||_c = (lambda_max - lambda_min)/2 = min_c ||H - c I||_2
    of a Hermitian matrix.

    Orthonormal ``basis`` W of an H-invariant subspace (e.g. from
    :func:`symmetry_sector`): half spread of W' H W, at most that of H.
    """
    if basis is not None:
        H = restrict_to_sector(H, basis)
    w = np.linalg.eigvalsh(np.asarray(H))
    return float((w[-1] - w[0]) / 2)


def nondegenerate_eigenvector(
    H: Array, index: int = 0, symmetry: Array | None = None
) -> Tuple[Array, float, float]:
    """Eigenvector of a Hermitian matrix with its eigenvalue and spectral gap.

    Parameters
    ----------
    H : (N, N) array
        Hermitian matrix.
    index : int
        Eigenvalue index in ascending order (0 is the ground state).
    symmetry : (N, N) array, optional
        Hermitian operator commuting with H. The gap is then taken in the
        sector of the eigenvector only (:func:`symmetry_sector`).
        Eigenvalues of other sectors do not count. A degeneracy across
        sectors is refused.

    Returns
    -------
    psi : (N,) array
        The eigenvector.
    eigenvalue : float
    gap : float
        Distance gamma to the rest of the spectrum (of the sector, with
        ``symmetry``). Raises ValueError if the eigenvalue is degenerate
        to working precision.
    """
    W = None
    if symmetry is not None:
        W, index = symmetry_sector(H, symmetry, index)
        H = restrict_to_sector(H, W)
    w, V = np.linalg.eigh(np.asarray(H))
    if W is not None:
        V = W @ V
    others = np.delete(w, index)
    gap = float(np.min(np.abs(others - w[index]))) if others.size else np.inf
    tol = 64 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(w))))
    if gap <= tol:
        raise ValueError("The eigenvalue is degenerate; the gap must be positive")
    return V[:, index], float(w[index]), gap


def preparation_speed(
    dH: Array,
    psi0: Array,
    gap: float,
    bound: str = "sigma",
    basis: Array | None = None,
) -> float:
    """Upper bound on the preparation speed C_prep of a gapped eigenvector.

    Parameters
    ----------
    dH : (N, N) array
        Derivative d H_prep / d mu of the preparation Hamiltonian.
    psi0 : (N,) array
        Prepared nondegenerate eigenvector.
    gap : float
        Spectral gap gamma of psi0; must be positive.
    bound : str
        ``'sigma'``: sigma/gamma with sigma the standard deviation of dH
        in psi0. ``'spread'``: ||dH||_c / gamma (state-independent, not
        smaller).
    basis : (N, m) array, optional
        Orthonormal basis of an invariant sector holding psi0 (from
        :func:`symmetry_sector`). ``'spread'`` then uses the half spread
        of the restriction of dH, and ``gap`` should be the sector gap.
        sigma is the same with or without the restriction.

    Returns
    -------
    float
        Bound on C_prep. Valid only where the gap is at least ``gap``. An
        interval certificate needs a lower bound on the gap over the
        interval.
    """
    if not gap > 0:
        raise ValueError("The gap must be positive")
    dH = np.asarray(dH)
    if bound == "spread":
        return float(half_spread(dH, basis) / gap)
    if bound != "sigma":
        raise ValueError("bound must be 'sigma' or 'spread'")
    psi0 = np.asarray(psi0, dtype=complex)
    v = dH @ psi0
    m = np.vdot(psi0, v)
    sigma = float(np.linalg.norm(v - m * psi0))
    return float(sigma / gap)


def eigen_link_angle(
    phi: Array,
    H_next: Array,
    index: int = 0,
    mu: float | None = None,
    symmetry: Array | None = None,
) -> Tuple[float, Array]:
    """Two-point bound on the angle from ``phi`` to an eigenvector of ``H_next``.

    Eigenvector ``phi'`` of index ``index``; real shift ``mu`` (default
    Rayleigh quotient of ``phi``). Other eigenvalues give
    ``g = min_l |lambda_l - mu|``, a lower bound on the singular values
    of ``H_next - mu I`` on the complement of ``phi'``, and
    ``sin theta(phi, phi') <= ||(H_next - mu I) phi|| / g``. No
    eigenvector branch or derivative. Floating point.

    With ``symmetry`` (Hermitian, commuting with ``H_next``), the bound
    is taken in the sector of ``phi'`` (:func:`symmetry_sector`): ``phi``
    is projected onto it, ``g`` uses only that sector's eigenvalues, and
    ``arcsin`` of the discarded-component norm is added (zero if ``phi``
    lies in the sector).

    Returns
    -------
    angle : float
        ``arcsin(min(1, ||(H_next - mu I) phi|| / g))``, ``pi/2`` if ``g = 0``.
    phi_next : (N,) array
        The eigenvector ``phi'``.
    """
    phi = np.asarray(phi, dtype=complex)
    phi = phi / np.linalg.norm(phi)
    H = np.asarray(H_next, dtype=complex)
    W, extra = None, 0.0
    if symmetry is not None:
        W, index = symmetry_sector(H, symmetry, index)
        H = restrict_to_sector(H, W)
        inside = W.conj().T @ phi
        kept = float(np.linalg.norm(inside))
        extra = float(np.arcsin(min(1.0, np.linalg.norm(phi - W @ inside))))
        if not kept > 0:
            return float(np.pi / 2), W @ np.linalg.eigh(H)[1][:, index]
        phi = inside / kept
    w, V = np.linalg.eigh(0.5 * (H + H.conj().T))
    if W is not None:
        V = W @ V
    if mu is None:
        mu = float(np.real(np.vdot(phi, H @ phi)))
    residual = float(np.linalg.norm(H @ phi - mu * phi))
    others = np.delete(w, index)
    g = float(np.min(np.abs(others - mu))) if others.size else np.inf
    if not g > 0:
        return float(np.pi / 2), V[:, index]
    angle = float(np.arcsin(min(1.0, residual / g))) + extra
    return min(angle, float(np.pi / 2)), V[:, index]


def preparation_chain_angle(
    H_preps: Sequence[Array],
    index: int = 0,
    phi0: Array | None = None,
    symmetry: Array | None = None,
) -> Tuple[float, list]:
    """Preparation angle along a chain of preparation Hamiltonians.

    Sums :func:`eigen_link_angle` over consecutive links from ``phi0``
    (default: eigenvector ``index`` of ``H_preps[0]``). Projective
    triangle inequality: the sum bounds the angle between first and last
    prepared inputs. Endpoints must be the intended preparations. Each
    link needs separation only at its own end. With ``symmetry``, each
    link is bounded in its target sector (:func:`eigen_link_angle`);
    default start is the sector eigenvector.

    Returns
    -------
    total : float
    links : list of float
        The angle bound of each link.
    """
    if len(H_preps) == 0:
        raise ValueError("require at least one preparation Hamiltonian")
    if phi0 is None and symmetry is None:
        phi = np.linalg.eigh(np.asarray(H_preps[0]))[1][:, index]
    elif phi0 is None:
        phi = nondegenerate_eigenvector(H_preps[0], index, symmetry)[0]
    else:
        phi = np.asarray(phi0, dtype=complex)
    links = []
    for H in H_preps[1:]:
        angle, phi = eigen_link_angle(phi, H, index, symmetry=symmetry)
        links.append(angle)
    return float(sum(links)), links


def gapped_preparation_radius(
    budget: float, gap: float, prep_spread: float, evolution_speed: float = 0.0
) -> float:
    """Certified parameter radius for a gapped, parameter-dependent state preparation.

    Returns the largest r with r (s/(gamma - 2 s r) + C^st) <= budget.
    The gap is bounded below by gamma - 2 s r over the radius (Weyl).
    Also r < gamma/(2 s).

    Parameters
    ----------
    budget : float
        Angle budget arccos F_T - arccos F at the centre.
    gap : float
        Spectral gap gamma of the prepared eigenvector at the centre; positive.
    prep_spread : float
        s = ||d H_prep / d mu||_c.
    evolution_speed : float
        State speed C^st of the subsequent evolution.

    Returns
    -------
    float
        Radius r (0 if budget <= 0, inf if both speeds vanish).
    """
    if not gap > 0:
        raise ValueError("The gap must be positive")
    if budget <= 0:
        return 0.0
    s, C = float(prep_spread), float(evolution_speed)
    if s < 0 or C < 0:
        raise ValueError("Speeds must be non-negative")
    if s == 0 and C == 0:
        return float("inf")
    b = s + C * gap + 2 * s * budget
    disc = max(b * b - 8 * s * C * budget * gap, 0.0)
    return float(2 * budget * gap / (b + np.sqrt(disc)))


def integrated_preparation_radius(
    budget: float, gap: float, prep_spread: float, evolution_speed: float = 0.0
) -> float:
    """Gapped-preparation radius from the integrated speed bound.

    Preparation speed at offset x is at most s/(gamma - 2 s x), so its
    integral over [0, r] is (1/2) log(gamma/(gamma - 2 s r)). Returned r
    is the largest with
    (1/2) log(gamma/(gamma - 2 s r)) + C^st r <= budget. Without
    evolution speed: gamma (1 - exp(-2 budget)) / (2 s), larger than
    :func:`gapped_preparation_radius`, which uses the far-end speed.

    Parameters
    ----------
    budget : float
        Angle budget arccos F_T - arccos F at the centre.
    gap : float
        Spectral gap gamma at the centre; positive.
    prep_spread : float
        s = ||d H_prep / d mu||_c.
    evolution_speed : float
        State speed C^st of the subsequent evolution.

    Returns
    -------
    float
        Radius r (0 if budget <= 0, inf if both speeds vanish). With
        evolution speed the root is found by bisection. The lower end of
        the final bracket is returned.
    """
    if not gap > 0:
        raise ValueError("The gap must be positive")
    if budget <= 0:
        return 0.0
    s, C = float(prep_spread), float(evolution_speed)
    if s < 0 or C < 0:
        raise ValueError("Speeds must be non-negative")
    if s == 0:
        return float(budget / C) if C > 0 else float("inf")
    if C == 0:
        return float(gap * -np.expm1(-2 * budget) / (2 * s))

    def angle(r):
        return 0.5 * np.log(gap / (gap - 2 * s * r)) + C * r

    lo, hi = 0.0, min(budget / C, gap * -np.expm1(-2 * budget) / (2 * s))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if angle(mid) <= budget:
            lo = mid
        else:
            hi = mid
    return float(lo)


def state_speed(Hhat_list: HList, dt: float) -> float:
    """State speed C^st = dt sum_k ||Hhat^(k)||_c of a structure (per unit parameter).

    Parameters
    ----------
    Hhat_list : sequence of (N, N) arrays
        Structure Hhat^(k) per interval.
    dt : float
        Interval length Delta.

    Returns
    -------
    float
        Upper bound on the Fubini-Study speed of any pure state.
    """
    return float(dt * sum(half_spread(H) for H in Hhat_list))


def state_speed_joint(
    Hhat_lists: Sequence[HList], dt: float, x: Sequence[float]
) -> float:
    """Joint state gauge dt sum_k ||sum_j x_j Hhat_j^(k)||_c in direction x.

    Parameters
    ----------
    Hhat_lists : sequence of HList
        One structure list per parameter j.
    dt : float
        Interval length Delta.
    x : (J,) array
        Parameter direction.

    Returns
    -------
    float
        Gauge value, at most sum_j |x_j| C^st_j.
    """
    x = np.asarray(x, dtype=float)
    if len(Hhat_lists) != x.size:
        raise ValueError("Need one direction component per structure")
    total = 0.0
    for k in range(len(Hhat_lists[0])):
        G = sum(x[j] * np.asarray(Hhat_lists[j][k]) for j in range(x.size))
        total += half_spread(G)
    return float(dt * total)


def propagate_state(H_list: HList, dt: float, psi0: Array) -> Array:
    """State after the piecewise-constant evolution prod_k exp(-i H_k dt).

    Parameters
    ----------
    H_list : sequence of (N, N) arrays
        Hermitian Hamiltonians per interval.
    dt : float
        Interval length.
    psi0 : (N,) array
        Initial state.

    Returns
    -------
    (N,) complex array
        Final state.
    """
    psi = np.asarray(psi0, dtype=complex)
    for H in H_list:
        w, V = np.linalg.eigh(np.asarray(H))
        psi = V @ (np.exp(-1j * w * dt) * (V.conj().T @ psi))
    return psi


def state_fidelity(chi: Array, psi: Array) -> float:
    """State fidelity |<chi|psi>| of two normalised states, clipped to at most 1."""
    return float(min(1.0, abs(np.vdot(chi, psi))))


def fs_angle(psi: Array, phi: Array) -> float:
    """Fubini-Study angle arccos |<psi|phi>| between two normalised states.

    Computed with atan2, which keeps full relative accuracy for small angles.
    """
    psi, phi = np.asarray(psi), np.asarray(phi)
    overlap = np.vdot(psi, phi)
    return float(np.arctan2(np.linalg.norm(phi - overlap * psi), abs(overlap)))


def state_lipschitz_constant(FT: float, C: float) -> float:
    """Lipschitz constant sqrt(1 - F_T^2) C of F = |<chi|psi(mu)>| on the
    safe set F > F_T.

    Parameters
    ----------
    FT : float
        Threshold F_T, 0 < F_T < 1.
    C : float
        State speed C^st.

    Returns
    -------
    float
    """
    if not 0.0 < FT < 1.0:
        raise ValueError("Require 0 < FT < 1")
    return float(np.sqrt(1.0 - FT * FT) * C)


def state_angular_margin(
    fidelity_fn: Callable[[float], float],
    C: float,
    FT: float,
    mu0: float = 0.0,
    angular: bool = True,
    **kwargs,
) -> MarginResult:
    """Certified margin of a state fidelity F(mu) = |<chi|psi(mu)>|.

    Parameters
    ----------
    fidelity_fn : callable
        mu -> F(mu).
    C : float
        State speed C^st (plus C_prep if the preparation depends on mu); positive.
    FT : float
        Threshold F_T.
    mu0 : float
        Nominal parameter value.
    angular : bool
        True: safe radius (arccos F_T - arccos F)/C. False: the Lipschitz
        radius (F - F_T)/(sqrt(1 - F_T^2) C), which it dominates.
    **kwargs
        Passed to ``iterative_margin``.

    Returns
    -------
    MarginResult
        As returned by ``iterative_margin``.
    """
    if C <= 0:
        raise ValueError("Speed constant C must be positive")
    L = state_lipschitz_constant(FT, C)
    radius = None
    if angular:
        theta_T = float(np.arctan2(np.sqrt(max(0.0, 1.0 - FT * FT)), FT))

        def radius(F: float) -> float:
            Fc = min(max(F, 0.0), 1.0)
            theta = float(np.arctan2(np.sqrt(max(0.0, 1.0 - Fc * Fc)), Fc))
            return max(0.0, (theta_T - theta) / C)

    return iterative_margin(
        fidelity_fn, L, FT, mu0=mu0, safe_radius_fn=radius, **kwargs
    )


@dataclass
class TrajectoryRadius:
    """Uniform radius r certified for every measurable trajectory with |mu(t)| <= r.

    Attributes
    ----------
    r : float
        Radius budget/speed.
    budget : float
        Angle budget spent.
    speed : float
        Path length per unit ||mu||_inf (C^st for a state, C_a + C_b for a pair).
    """

    r: float
    budget: float
    speed: float


def trajectory_radius(budget: float, speed: float) -> TrajectoryRadius:
    """Radius budget/speed certified for time-varying perturbations.

    Parameters
    ----------
    budget : float
        Positive angle budget. arccos F_T - arccos F_0 for a state
        fidelity. theta_0 - theta_T for distinguishability.
    speed : float
        Path length per unit ||mu||_inf.

    Returns
    -------
    TrajectoryRadius
        ``r`` is inf when ``speed`` is 0.
    """
    if budget <= 0:
        raise ValueError(
            "The budget must be positive (nominal value beyond the threshold)"
        )
    r = budget / speed if speed > 0 else float("inf")
    return TrajectoryRadius(r=float(r), budget=float(budget), speed=float(speed))

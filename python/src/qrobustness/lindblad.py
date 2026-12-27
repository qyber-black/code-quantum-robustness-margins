# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Open-system (Lindblad) robustness margins on the process fidelity F^pro.

Column-stacking superoperators, piecewise-constant channel, F^pro, Choi
conversions. Verified diamond-norm upper bounds: Watrous SDP via cvxpy,
a solver-free variant, and closed forms. Per-parameter constants
L_j = 0.5 sum_k Delta ||G_j^(k)||_diamond feed scalar open-system
margins. The optional extra ``qrobustness[open]`` supplies cvxpy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import expm

from .core import Array, iterative_margin, MarginResult

__all__ = [
    "hamiltonian_superop",
    "dissipator",
    "generator",
    "channel",
    "unitary_superop",
    "process_fidelity",
    "average_gate_fidelity",
    "frechet_derivative",
    "choi_matrix",
    "superop_from_choi",
    "choi_roundtrip_exact",
    "DiamondNorm",
    "VerificationFailure",
    "common_rate_local_dnorm",
    "hamiltonian_part",
    "hamiltonian_dnorm",
    "diamond_norm",
    "diamond_norm_free",
    "open_structure_constants",
    "make_open_fidelity_fn",
    "open_margin",
    "dephasing_time",
    "relaxation_time",
    "coherence_time",
    "rates_from_times",
    "integrated_negativity",
    "time_local_factor",
    "time_local_mean_factor",
    "AmplificationRate",
    "amplification_rate",
    "integrated_amplification",
    "InputGauge",
    "input_gauge",
    "input_radius_fn",
]


# --------------------------------------------------------------------------
# Builders (column-stacking convention)
# --------------------------------------------------------------------------


def hamiltonian_superop(H: Array) -> Array:
    """Superoperator of ``-1j*[H, .]``."""
    N = H.shape[0]
    Id = np.eye(N)
    return -1j * (np.kron(Id, H) - np.kron(H.T, Id))


def dissipator(V: Array) -> Array:
    """Lindblad dissipator superoperator ``D[V]`` taken at unit rate."""
    N = V.shape[0]
    Id = np.eye(N)
    VdV = V.conj().T @ V
    return np.kron(V.conj(), V) - 0.5 * (np.kron(Id, VdV) + np.kron(VdV.T, Id))


def generator(
    H: Array, Vs: Sequence[Array] = (), gammas: Sequence[float] = ()
) -> Array:
    """Lindblad generator ``-1j[H, .] + sum_l gamma_l D[V_l]``.

    Parameters
    ----------
    H : (N, N) Hamiltonian.
    Vs : jump operators V_l, each (N, N).
    gammas : rates gamma_l; must have the same length as ``Vs``.

    Returns
    -------
    (N^2, N^2) generator superoperator.
    """
    G = hamiltonian_superop(H)
    for V, g in zip(Vs, gammas, strict=True):
        G = G + g * dissipator(V)
    return G


def channel(G_list: Sequence[Array], dt: float) -> Array:
    """Channel ``S = prod_k expm(dt*G^(k))`` of a piecewise-constant generator.

    Parameters
    ----------
    G_list : per-interval generators G^(k), each (N^2, N^2); must be non-empty.
    dt : interval length Delta.

    Returns
    -------
    (N^2, N^2) superoperator, later intervals applied on the left.
    """
    if len(G_list) == 0:
        raise ValueError("G_list must not be empty")
    N2 = G_list[0].shape[0]
    S = np.eye(N2, dtype=complex)
    for G in G_list:
        S = expm(dt * G) @ S
    return S


def unitary_superop(U: Array) -> Array:
    """Superoperator for the unitary channel ``rho -> U rho U^dag``."""
    return np.kron(U.conj(), U)


def process_fidelity(S: Array, Uf: Array) -> float:
    """Process fidelity ``F^pro = Re Tr(S_f^dag S) / N^2``, ``S_f = conj(Uf) kron Uf``.

    Parameters
    ----------
    S : (N^2, N^2) channel superoperator.
    Uf : (N, N) unitary target.

    Returns
    -------
    F^pro as a float.
    """
    N = Uf.shape[0]
    Sf = unitary_superop(Uf)
    return float(np.real(np.trace(Sf.conj().T @ S)) / N**2)


def average_gate_fidelity(S: Array, Uf: Array) -> float:
    """Average gate fidelity ``(N F^pro + 1)/(N + 1)`` of ``S`` against ``Uf``."""
    N = Uf.shape[0]
    return (N * process_fidelity(S, Uf) + 1.0) / (N + 1.0)


def frechet_derivative(G: Array, E: Array, dt: float) -> Array:
    """Frechet derivative ``d/ds expm(dt*(G + s E))`` at ``s = 0``.

    Uses the upper-right block of ``expm(dt*[[G, E], [0, G]])``, valid for
    defective Lindblad generators (no eigenbasis method is used).

    Parameters
    ----------
    G, E : (n, n) generator and direction.
    dt : interval length.

    Returns
    -------
    (n, n) derivative.
    """
    n = G.shape[0]
    M = np.zeros((2 * n, 2 * n), dtype=complex)
    M[:n, :n] = G
    M[:n, n:] = E
    M[n:, n:] = G
    return expm(dt * M)[:n, n:]


# --------------------------------------------------------------------------
# Diamond norm (Watrous SDP)
# --------------------------------------------------------------------------


def choi_matrix(S: Array) -> Array:
    """Choi matrix ``J = sum_ij Phi(E_ij) kron E_ij`` (output kron input).

    Exact reindexing of ``S`` (no arithmetic), so a bound on ``J``
    applies to the stored superoperator. :func:`superop_from_choi`
    inverts it.

    Parameters
    ----------
    S : (N^2, N^2) column-stacking superoperator.

    Returns
    -------
    (N^2, N^2) Choi matrix.
    """
    N = int(round(np.sqrt(S.shape[0])))
    S4 = np.asarray(S).reshape(N, N, N, N)
    return S4.transpose(1, 3, 0, 2).reshape(N * N, N * N).copy()


def superop_from_choi(J: Array, N: Optional[int] = None) -> Array:
    """Superoperator from a Choi matrix; exact inverse of :func:`choi_matrix`.

    Parameters
    ----------
    J : (N^2, N^2) Choi matrix.
    N : Hilbert-space dimension; inferred from ``J`` if None.

    Returns
    -------
    (N^2, N^2) superoperator.
    """
    if N is None:
        N = int(round(np.sqrt(J.shape[0])))
    J4 = np.asarray(J).reshape(N, N, N, N)
    return J4.transpose(2, 0, 3, 1).reshape(N * N, N * N).copy()


def choi_roundtrip_exact(S: Array) -> bool:
    """True if ``superop_from_choi(choi_matrix(S))`` equals ``S`` bit for bit."""
    back = superop_from_choi(choi_matrix(S), int(round(np.sqrt(S.shape[0]))))
    return bool(np.array_equal(np.asarray(S), back))


@dataclass
class DiamondNorm:
    """Diamond-norm bound returned by the functions of this module.

    Attributes
    ----------
    value : equal to ``value_certified``; use this as the constant.
    raw : solver optimum (or floating objective) before verification.
    gap : ``value - raw``.
    status : solver status, ``"solver_free"``, or ``"analytic"`` (closed form).
    value_certified : verified upper bound on the diamond norm under
        IEEE-754 rounding (Rump floating-Cholesky feasibility,
        upward-rounded objective). Never returned unverified
        (VerificationFailure instead).
    feas_shift : diagonal shift that made the SDP iterate verifiably feasible.
    solver : name of the solver or closed form that produced ``raw``.
    """

    value: float
    raw: float
    gap: float
    status: str
    value_certified: float = float("nan")
    feas_shift: float = float("nan")
    solver: str = "solver_free"


#: alpha = gamma_{k(n+1)} with this k; Rump's Theorem 2.3 needs only k = 1.
_CHOL_COMPLEX_FACTOR = 8


def _up(x: float) -> float:
    """The next float above ``x``: one rounding-up step."""
    return float(np.nextafter(float(x), np.inf))


def _up_array(x: Array) -> Array:
    """Elementwise :func:`_up`."""
    return np.nextafter(np.asarray(x, dtype=float), np.inf)


def _gamma(m: int) -> float:
    """Upper bound on ``gamma_m = m u / (1 - m u)``; requires ``m u <= 0.01``."""
    u = np.finfo(float).eps / 2.0
    if m * u > 0.01:
        raise VerificationFailure("summation length too large for the error bound")
    return _up(1.02 * m * u)


def _sum_upward(values) -> float:
    """Upper bound on the exact sum of non-negative floats, in any summation order.

    The computed sum satisfies sum <= fl(sum)(1 + 2 gamma_{m-1}) for m terms.
    """
    v = np.asarray(values, dtype=float).ravel()
    m = v.size
    if m == 0:
        return 0.0
    s = _up(float(np.sum(v)))
    if m == 1:
        return s
    return _up(s * _up(1.0 + 2.0 * _gamma(m - 1)))


def _abs_upper(Z: Array) -> Array:
    """Elementwise upper bound on ``|z|`` for complex ``Z``."""
    Z = np.asarray(Z, dtype=complex)
    sq = _up_array(_up_array(Z.real * Z.real) + _up_array(Z.imag * Z.imag))
    return _up_array(np.sqrt(sq))


def _fro_upper(A: Array) -> float:
    """Upper bound on the Frobenius norm of ``A``."""
    A = np.asarray(A, dtype=complex)
    sq = _up_array(_up_array(A.real * A.real) + _up_array(A.imag * A.imag))
    return _up(np.sqrt(_sum_upward(sq)))


def _chol_error_bound(A: Array) -> Optional[float]:
    """Verified bound ``c >= ||Delta||_2`` on the Cholesky backward error of ``A``.

    Rump's Theorem 2.3 (BIT 46, 2006) with alpha_ij replaced by the larger
    alpha = gamma_{8(n+1)}, each operation followed by one rounding-up step.

    Returns
    -------
    The bound, or None if a diagonal entry is negative (``A`` not PSD) or the
    dimension is too large for the bound.
    """
    n = A.shape[0]
    u = np.finfo(float).eps / 2.0
    k = _CHOL_COMPLEX_FACTOR * (n + 1)
    if k * u >= 0.5:
        return None
    alpha = _up(k * u / (1.0 - k * u))
    # alpha/(1 - alpha) absorbs the diagonal inflation 1/(1 - alpha_ii).
    coef = _up(alpha / float(np.nextafter(1.0 - alpha, -np.inf)))
    d = np.real(np.diag(A))
    if np.any(d < 0.0):
        return None
    v = _up_array(np.sqrt(d))  # sqrt is correctly rounded
    tot = _sum_upward(v)
    main = _up(_up(coef * float(np.max(v))) * tot)
    # Underflow term of Rump's Theorem 2.3: M eta in every entry, so n M eta
    # in the norm, with M = 3(2n + max_i a_ii) and eta = 2^-1074.
    eta = float(np.nextafter(0.0, 1.0))
    M = _up(3.0 * _up(2.0 * n + float(np.max(d))))
    under = _up(_up(float(n) * M) * eta)
    return _up(main + under)


def _shift_diag_down(a: float, c: float) -> Optional[float]:
    """Largest double ``t`` with ``t <= a - c`` checked in exact rational arithmetic.

    Returns None if none is found within a few steps (non-finite input).
    """
    from fractions import Fraction

    try:
        fa, fc = Fraction(float(a)), Fraction(float(c))
    except (OverflowError, ValueError):
        return None
    t = float(a) - float(c)
    for _ in range(8):
        if Fraction(t) <= fa - fc:
            return t
        t = float(np.nextafter(t, -np.inf))
    return None


def _verify_psd(A: Array) -> bool:
    """Verify that stored Hermitian ``A`` is PSD (Rump floating-Cholesky test).

    The diagonal is lowered by a verified backward-error bound ``c``. A
    floating Cholesky of the result is then attempted. Success proves
    ``A >= 0``.

    Returns
    -------
    True if ``A >= 0`` is proved, False otherwise (not a proof of
    indefiniteness).
    """
    A = np.asarray(A)
    if not np.all(np.isfinite(A.view(float))):
        return False
    c = _chol_error_bound(A)
    if c is None:
        return False
    A_test = np.array(A, dtype=complex, copy=True)
    for i in range(A.shape[0]):
        t = _shift_diag_down(float(np.real(A[i, i])), c)
        if t is None:
            return False
        A_test[i, i] = t
    # c was computed from A; check that it also bounds the error for A_test.
    c_test = _chol_error_bound(A_test)
    if c_test is None or not (c_test <= c):
        return False
    try:
        np.linalg.cholesky(A_test)
    except np.linalg.LinAlgError:
        return False
    return True


class VerificationFailure(RuntimeError):
    """Raised when a diamond-norm or spectral bound cannot be verified."""


def _verified_psd_repair(
    Y0: Array,
    Y1: Array,
    J: Array,
    shift0: float,
    max_tries: int = 60,
) -> Tuple[Array, Array, float]:
    """Shift ``(Y0, Y1)`` by ``eps I`` until the Watrous block is verified PSD.

    ``shift0`` is the proposed starting shift. It grows geometrically for
    up to ``max_tries`` attempts, then :class:`VerificationFailure` is
    raised.

    Returns
    -------
    The stored repaired blocks ``(Y0 + eps I, Y1 + eps I)`` and ``eps``; the
    objective must be evaluated on exactly these blocks.
    """
    d = Y0.shape[0]
    eye = np.eye(d)
    u = np.finfo(float).eps / 2.0
    scale = float(np.max(np.abs(J))) if J.size else 1.0
    eps = max(float(shift0), 0.0) * (1.0 + 16 * u)
    floor = max(scale, 1.0) * 8.0 * u
    if eps <= 0.0:
        eps = floor
    for _ in range(max_tries):
        Y0r = Y0 + eps * eye
        Y1r = Y1 + eps * eye
        B = np.block([[Y0r, -J], [-J.conj().T, Y1r]])
        if _verify_psd(B):
            return Y0r, Y1r, float(eps)
        eps = 2.0 * eps + floor
    raise VerificationFailure(
        "no verified positive-semidefinite repair of the SDP iterate was found"
    )


def _partial_trace_specnorm_upper(Y: Array, N: int) -> float:
    """Upper bound on ``||Tr_out Y||_2`` for Hermitian ``Y`` on output kron input.

    Each partial-trace entry sums N complex terms; real and imaginary
    parts bounded separately. Spectral norm bounded by the larger of the
    largest row and column sums of the entry bounds, for any matrix
    (||M||_2 <= sqrt(||M||_1 ||M||_inf)).
    """
    Yr = np.asarray(Y, dtype=complex).reshape(N, N, N, N)
    g = _gamma(N - 1) if N > 1 else 0.0

    def part_upper(X: Array) -> Array:
        s = np.trace(X, axis1=0, axis2=2)
        a = np.trace(np.abs(X), axis1=0, axis2=2)
        a_up = _up_array(a * _up(1.0 + 2.0 * g))
        return _up_array(np.abs(s) + _up_array(g * a_up))

    re = part_upper(Yr.real)
    im = part_upper(Yr.imag)
    ent = _up_array(np.sqrt(_up_array(_up_array(re * re) + _up_array(im * im))))
    return max(
        max(_sum_upward(row) for row in ent), max(_sum_upward(col) for col in ent.T)
    )


def diamond_norm_free(S: Array, iters: int = 600, degtol: float = 1e-6) -> DiamondNorm:
    """Verified diamond-norm upper bound without an external SDP solver.

    Closed-form feasible start of the Watrous program, improved by
    projected subgradient steps, then repaired and verified as in
    :func:`diamond_norm`. May be conservative (not tight) on degenerate
    spectra.

    Parameters
    ----------
    S : (N^2, N^2) superoperator.
    iters : maximum subgradient iterations.
    degtol : relative tolerance for grouping degenerate top eigenvalues.

    Returns
    -------
        DiamondNorm with ``status="solver_free"``. ``value_certified`` is
        a verified upper bound. ``raw`` is the floating objective at the
        repaired point.
    """
    N = int(round(np.sqrt(S.shape[0])))
    if not choi_roundtrip_exact(S):
        raise VerificationFailure("the Choi reindexing does not reproduce S exactly")
    J = choi_matrix(S)
    d = N * N

    def psd_sqrt(A: Array) -> Array:
        A = (A + A.conj().T) / 2
        w, V = np.linalg.eigh(A)
        return (V * np.sqrt(np.clip(w, 0.0, None))) @ V.conj().T

    def tr_out(Y: Array) -> Array:
        return np.einsum("ijik->jk", Y.reshape(N, N, N, N))

    def objective(Y0: Array, Y1: Array) -> float:
        return 0.5 * (
            float(np.linalg.norm(tr_out(Y0), 2)) + float(np.linalg.norm(tr_out(Y1), 2))
        )

    def subgrad(Y: Array) -> Array:
        T = tr_out(Y)
        T = (T + T.conj().T) / 2
        w, V = np.linalg.eigh(T)
        i = int(np.argmax(np.abs(w)))
        lam = abs(w[i])
        sgn = np.sign(w[i]) or 1.0
        sel = np.where(np.abs(np.abs(w) - lam) <= degtol * max(lam, 1.0))[0]
        P = sum(np.outer(V[:, j], V[:, j].conj()) for j in sel) / len(sel)
        return np.kron(np.eye(N), sgn * P)

    def project(Y0: Array, Y1: Array, rounds: int = 30):
        for _ in range(rounds):
            B = np.block([[Y0, -J], [-J.conj().T, Y1]])
            B = (B + B.conj().T) / 2
            w, V = np.linalg.eigh(B)
            if w.min() >= -1e-14:
                break
            B = (V * np.clip(w, 0.0, None)) @ V.conj().T
            Y0, Y1 = B[:d, :d], B[d:, d:]
        return Y0, Y1

    Y0 = psd_sqrt(J @ J.conj().T)
    Y1 = psd_sqrt(J.conj().T @ J)
    a = float(np.linalg.norm(tr_out(Y0), 2))
    b = float(np.linalg.norm(tr_out(Y1), 2))
    scale = np.sqrt(b / a) if a > 0 else 1.0
    Y0, Y1 = scale * Y0, Y1 / (scale if scale > 0 else 1.0)
    start = objective(Y0, Y1)

    best = start
    step = 0.1 * max(best, 1e-12)
    for _ in range(iters):
        n0, n1 = project(Y0 - step * 0.5 * subgrad(Y0), Y1 - step * 0.5 * subgrad(Y1))
        val = objective(n0, n1)
        if val < best - 1e-15:
            Y0, Y1, best = n0, n1, val
        else:
            step *= 0.7
            if step < 1e-13 * max(best, 1.0):
                break

    # The eigensolver only proposes the shift; the stored blocks are verified.
    Y0 = (Y0 + Y0.conj().T) / 2
    Y1 = (Y1 + Y1.conj().T) / 2
    B = np.block([[Y0, -J], [-J.conj().T, Y1]])
    lam_min = float(np.linalg.eigvalsh((B + B.conj().T) / 2).min())
    Y0r, Y1r, shift = _verified_psd_repair(Y0, Y1, J, max(0.0, -lam_min))
    value = objective(Y0r, Y1r)
    certified = 0.5 * _sum_upward(
        [
            _partial_trace_specnorm_upper(Y0r, N),
            _partial_trace_specnorm_upper(Y1r, N),
        ]
    )
    return DiamondNorm(
        value=certified,
        raw=value,
        gap=float(certified - value),
        status="solver_free",
        value_certified=certified,
        feas_shift=shift,
    )


#: Default cvxpy solver for the Watrous SDP. Named explicitly because
#: cvxpy's automatic choice varies by environment and changes ``raw``
#: (not soundness).
DEFAULT_SDP_SOLVER = "CLARABEL"


def diamond_norm(S: Array, solver: Optional[str] = None) -> DiamondNorm:
    """Verified diamond-norm upper bound of ``S`` via the Watrous SDP (needs cvxpy).

    Parameters
    ----------
    S : (N^2, N^2) superoperator (any linear map).
    solver : cvxpy solver name; None uses ``DEFAULT_SDP_SOLVER``, ``""`` lets
        cvxpy choose.

    Returns
    -------
        DiamondNorm. ``value_certified`` is a verified upper bound.
        ``raw`` is the solver optimum. Raises RuntimeError if the SDP
        fails and VerificationFailure if feasibility cannot be verified.
    """
    import cvxpy as cp

    N = int(round(np.sqrt(S.shape[0])))
    if not choi_roundtrip_exact(S):
        raise VerificationFailure("the Choi reindexing does not reproduce S exactly")
    J = choi_matrix(S)
    d = N * N
    Y0 = cp.Variable((d, d), hermitian=True)
    Y1 = cp.Variable((d, d), hermitian=True)
    block = cp.bmat([[Y0, -J], [-J.conj().T, Y1]])
    constraints = [block >> 0]
    tr0 = cp.partial_trace(Y0, [N, N], axis=0)  # trace out the output system
    tr1 = cp.partial_trace(Y1, [N, N], axis=0)
    objective = 0.5 * (cp.norm(tr0, 2) + cp.norm(tr1, 2))
    # norm(., 2) on a Hermitian matrix variable is the spectral norm inside cvxpy
    prob = cp.Problem(cp.Minimize(objective), constraints)
    chosen = DEFAULT_SDP_SOLVER if solver is None else solver
    kwargs = {"solver": chosen} if chosen else {}
    prob.solve(**kwargs)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"diamond norm SDP failed: {prob.status}")
    # The solver number is diagnostic. value and value_certified come from
    # the verified repair below, including when the status is
    # optimal_inaccurate.
    raw = float(prob.value)

    Y0v = np.asarray(Y0.value)
    Y1v = np.asarray(Y1.value)
    Y0v = (Y0v + Y0v.conj().T) / 2
    Y1v = (Y1v + Y1v.conj().T) / 2
    B = np.block([[Y0v, -J], [-J.conj().T, Y1v]])
    B = (B + B.conj().T) / 2
    lam_min = float(np.min(np.linalg.eigvalsh(B)))
    # The eigensolver only proposes the shift; the stored blocks are verified.
    Y0r, Y1r, eps = _verified_psd_repair(Y0v, Y1v, J, max(0.0, -lam_min))

    # Primal objective (upper bound on the minimum), rounded upward.
    up0 = _partial_trace_specnorm_upper(Y0r, N)
    up1 = _partial_trace_specnorm_upper(Y1r, N)
    certified = 0.5 * _sum_upward([up0, up1])
    gap = certified - raw
    return DiamondNorm(
        value=certified,
        raw=raw,
        gap=gap,
        status=prob.status,
        value_certified=certified,
        feas_shift=eps,
        solver=str(prob.solver_stats.solver_name),
    )


def common_rate_local_dnorm(n_qubits: int) -> DiamondNorm:
    """Diamond norm ``2n`` of ``sum_q D[V_q]`` for local dephasing or amplitude damping.

    Exact closed form for ``V_q = sigma_z^(q)`` or ``sigma_-^(q)`` on ``n``
    qubits (see the xQRM paper); no SDP is needed.

    Parameters
    ----------
    n_qubits : number of qubits n >= 1.

    Returns
    -------
    DiamondNorm with ``value = value_certified = 2n`` and ``status="analytic"``.
    """
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    v = float(2 * n_qubits)
    return DiamondNorm(
        value=v,
        raw=v,
        gap=0.0,
        status="analytic",
        value_certified=v,
        feas_shift=0.0,
        solver="closed_form_2n",
    )


def hamiltonian_part(S: Array, rtol: float = 1e-12) -> Optional[Array]:
    """Traceless Hermitian ``B`` with ``S = -1j[B, .]``, or None if there is none.

    Parameters
    ----------
    S : (N^2, N^2) superoperator.
    rtol : relative Frobenius tolerance for accepting ``S`` as Hamiltonian.

    Returns
    -------
    (N, N) matrix ``B``, or None (e.g. for a generator with a dissipative part).
    """
    S = np.asarray(S, dtype=complex)
    n2 = S.shape[0]
    N = int(round(np.sqrt(n2)))
    if N * N != n2 or S.shape != (n2, n2):
        raise ValueError("S must be a square superoperator of size N^2")
    blocksum = sum(S[a * N : (a + 1) * N, a * N : (a + 1) * N] for a in range(N))
    B = 1j * blocksum / N
    B = (B + B.conj().T) / 2
    scale = float(np.linalg.norm(S))
    if scale == 0.0:
        return B
    if float(np.linalg.norm(S - hamiltonian_superop(B))) > rtol * scale:
        return None
    return B


def hamiltonian_dnorm(S: Array, rtol: float = 1e-12) -> DiamondNorm:
    """Verified diamond norm of a Hamiltonian superoperator ``-1j[B, .]``.

    ``||-1j[B, .]||_diamond = lambda_max(B) - lambda_min(B)``, eigenvalue
    bounds verified by the Rump PSD test, plus a term for the difference
    between ``S`` and the superoperator of extracted ``B``.

    Parameters
    ----------
    S : (N^2, N^2) Hamiltonian superoperator.
    rtol : tolerance passed to :func:`hamiltonian_part`.

    Returns
    -------
    DiamondNorm. ``value_certified`` is a verified upper bound. ``raw``
    is the computed spectral spread. Raises ValueError if ``S`` is not
    Hamiltonian and VerificationFailure if the spectral bounds do not
    verify.
    """
    S = np.asarray(S, dtype=complex)
    B = hamiltonian_part(S, rtol)
    if B is None:
        raise ValueError("S is not a Hamiltonian superoperator")
    N = B.shape[0]
    u = np.finfo(float).eps / 2.0
    w = np.linalg.eigvalsh(B)
    raw = float(w[-1] - w[0])
    scale = max(float(np.max(np.abs(w))), np.finfo(float).tiny)
    slack = 64.0 * N * u * scale
    hi = lo = None
    for _ in range(12):
        h_c = _up(float(w[-1]) + slack)
        l_c = float(np.nextafter(float(w[0]) - slack, -np.inf))
        A_hi = -np.array(B, copy=True)
        A_lo = np.array(B, copy=True)
        ok = True
        for i in range(N):
            bii = float(np.real(B[i, i]))
            t_hi = _shift_diag_down(h_c, bii)
            t_lo = _shift_diag_down(bii, l_c)
            if t_hi is None or t_lo is None:
                ok = False
                break
            A_hi[i, i] = t_hi
            A_lo[i, i] = t_lo
        if ok and _verify_psd(A_hi) and _verify_psd(A_lo):
            hi, lo = h_c, l_c
            break
        slack *= 4.0
    if hi is None:
        raise VerificationFailure("spectral bounds of the Hamiltonian did not verify")
    spread = _up(hi - lo)
    # Representation term: N ||S - S_B||_F, upward-bounded.
    SB = hamiltonian_superop(B)
    # Only the N^2 diagonal entries B_aa - B_cc of S_B are rounded, each by at
    # most u |B_aa - B_cc| <= 2u max|B_ii|.
    diag_err = _up(_up(4.0 * u * float(np.max(np.abs(np.real(np.diag(B)))))) * N)
    # fl(S - S_B) has relative error u per entry.
    fro = _fro_upper(S - SB)
    fro = _up(_up(fro * _up(1.0 + 2.0 * u)) + diag_err)
    rep = _up(N * fro)
    v = _up(spread + rep)
    return DiamondNorm(
        value=v,
        raw=raw,
        gap=_up(v - raw) if v >= raw else 0.0,
        status="analytic",
        value_certified=v,
        feas_shift=0.0,
        solver="closed_form_spread",
    )


# --------------------------------------------------------------------------
# Coherence times
# --------------------------------------------------------------------------


def relaxation_time(gamma_minus: float) -> float:
    """``T_1 = 1/gamma_-``; a zero rate gives an infinite time."""
    g = float(gamma_minus)
    if g < 0.0:
        raise ValueError("gamma_minus must be non-negative")
    return float("inf") if g == 0.0 else 1.0 / g


def dephasing_time(gamma_z: float) -> float:
    """Pure-dephasing time ``T_phi = 1/(2 gamma_z)``; infinite for a zero rate.

    This equals ``T_2`` only without amplitude damping; see :func:`coherence_time`.
    """
    g = float(gamma_z)
    if g < 0.0:
        raise ValueError("gamma_z must be non-negative")
    return float("inf") if g == 0.0 else 1.0 / (2.0 * g)


def coherence_time(gamma_z: float, gamma_minus: float = 0.0) -> float:
    """Total coherence time ``T_2`` with ``1/T_2 = 2 gamma_z + gamma_-/2``.

    Parameters
    ----------
    gamma_z : dephasing rate (non-negative).
    gamma_minus : amplitude-damping rate (non-negative).

    Returns
    -------
    ``T_2``; infinite if both rates are zero.
    """
    gz, gm = float(gamma_z), float(gamma_minus)
    if gz < 0.0 or gm < 0.0:
        raise ValueError("rates must be non-negative")
    inv = 2.0 * gz + 0.5 * gm
    return float("inf") if inv == 0.0 else 1.0 / inv


def rates_from_times(T1: float, T2: float) -> Tuple[float, float]:
    """Rates ``(gamma_z, gamma_-)`` from ``T_1``, ``T_2``. Inverts
    :func:`coherence_time`.

    ``gamma_z = 1/(2 T_2) - 1/(4 T_1)``, ``gamma_- = 1/T_1``, for
    ``T_2 <= 2 T_1``. Infinite times give zero rates. A budget on both
    rates is a joint constraint, not two one-dimensional intercepts.

    Parameters
    ----------
    T1, T2 : positive times (may be inf).

    Returns
    -------
    ``(gamma_z, gamma_minus)``.
    """
    t1, t2 = float(T1), float(T2)
    if t1 <= 0.0 or t2 <= 0.0:
        raise ValueError("T1 and T2 must be positive")
    if t2 > 2.0 * t1 * (1.0 + 1e-12):
        raise ValueError("unphysical pair: require T2 <= 2 T1")
    gm = 0.0 if np.isinf(t1) else 1.0 / t1
    gz = (0.0 if np.isinf(t2) else 0.5 / t2) - 0.25 * gm
    return float(max(gz, 0.0)), float(gm)


# --------------------------------------------------------------------------
# Open-system structure constants and margins
# --------------------------------------------------------------------------


def open_structure_constants(
    G_structs: Sequence[Sequence[Array]],
    dt: float,
    solver: Optional[str] = None,
) -> Tuple[Array, List[List[DiamondNorm]]]:
    """Per-parameter constants ``L_j = 0.5 * sum_k Delta * ||G_j^(k)||_diamond``.

    Parameters
    ----------
    G_structs : ``G_structs[j]`` lists the structure generators G_j^(k) of
        parameter j over the intervals.
    dt : interval length Delta (for a single time-independent generator pass
        the gate time t_f, giving ``0.5 * t_f * ||G_j||_diamond``).
    solver : passed to :func:`diamond_norm`.

    Returns
    -------
    L : (p,) array of L_j (from verified diamond-norm upper bounds).
    diags : per-parameter lists of the DiamondNorm results.
    """
    L = []
    diags: List[List[DiamondNorm]] = []
    for structs in G_structs:
        norms = [diamond_norm(G, solver=solver) for G in structs]
        diags.append(norms)
        dts = np.asarray(dt, dtype=float)
        if dts.ndim == 0:
            dts = np.full(len(structs), float(dts))
        if dts.shape != (len(structs),):
            raise ValueError("dt must be a scalar or one length per interval")
        L.append(
            0.5 * float(sum(dk * n.value for dk, n in zip(dts, norms, strict=True)))
        )
    return np.asarray(L, dtype=float), diags


def rate_lipschitz(dnorm_value: float, t_f: float) -> float:
    """Lipschitz constant ``0.5 * t_f * ||G||_diamond`` of F^pro in a constant rate.

    Parameters
    ----------
    dnorm_value : diamond norm of the structure generator (pass
        ``value_certified`` for a certified constant).
    t_f : gate time.

    Returns
    -------
    The constant L.
    """
    return 0.5 * t_f * dnorm_value


def make_open_fidelity_fn(
    build_generators: Callable[[Array], Sequence[Array]],
    dt: float,
    Uf: Array,
) -> Callable[[Array], float]:
    """F^pro as a function of the open-system parameter vector ``mu``.

    Parameters
    ----------
    build_generators : maps ``mu`` to the per-interval generators G^(k)(mu).
    dt : interval length Delta.
    Uf : (N, N) unitary target.

    Returns
    -------
    Callable ``mu -> F^pro``.
    """

    def fn(mu: Array) -> float:
        G_list = build_generators(np.atleast_1d(np.asarray(mu, dtype=float)))
        return process_fidelity(channel(G_list, dt), Uf)

    return fn


def open_margin(
    fidelity_fn: Callable[[float], float],
    L: float,
    FT_pro: float,
    omega: Tuple[float, float] = (0.0, np.inf),
    **kwargs,
) -> MarginResult:
    """Certified margin M of a scalar open-system parameter (e.g. a rate).

    Wrapper over :func:`qrobustness.iterative_margin` with default domain
    ``[0, inf)``.

    Parameters
    ----------
    fidelity_fn : scalar parameter -> F^pro.
    L : Lipschitz constant (e.g. from :func:`rate_lipschitz`).
    FT_pro : threshold F_T on F^pro.
    omega : admissible parameter interval.
    **kwargs : passed to :func:`qrobustness.iterative_margin`.

    Returns
    -------
    MarginResult (see :func:`qrobustness.iterative_margin`).
    """
    return iterative_margin(fidelity_fn, L, FT_pro, omega=omega, **kwargs)


def local_ops(op: Array, n_qubits: int) -> list:
    """Single-qubit ``op`` embedded on each site of an ``n_qubits`` register.

    Returns
    -------
    List of ``2^n x 2^n`` operators ``I x .. x op x .. x I`` in site order.
    """
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    eye = np.eye(2, dtype=complex)
    out = []
    for q in range(n_qubits):
        factors = [eye] * n_qubits
        factors[q] = op
        M = factors[0]
        for f in factors[1:]:
            M = np.kron(M, f)
        out.append(M)
    return out


def local_dephasing_ops(n_qubits: int) -> list:
    """``sigma_z`` on each qubit of an ``n_qubits`` register (see :func:`local_ops`)."""
    return local_ops(np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex), n_qubits)


def integrated_negativity(rates, dt, jump_norms=None) -> float:
    """Integrated negativity ``Gamma = sum_l int (-gamma_l(t))_+ dt``.

    Parameters
    ----------
    rates : array_like, shape (L, tau)
        Signed rate of each fixed ``D[V_l]`` on each interval.
    dt : float or sequence of tau floats
        Interval durations.

    jump_norms : array_like, shape (L,), optional
        Spectral-norm upper bounds for the fixed jumps. If omitted,
        all jumps must have spectral norm at most one.

    Returns
    -------
    float
        ``Gamma``, weighted by the squared jump norms. The time-local
        certificate multiplies a gauge by ``exp(2 Gamma)``
        (:func:`time_local_factor`).
    """
    rates = np.atleast_2d(np.asarray(rates, dtype=float))
    dts = np.broadcast_to(np.asarray(dt, dtype=float), (rates.shape[1],))
    if (
        not np.all(np.isfinite(rates))
        or not np.all(np.isfinite(dts))
        or np.any(dts < 0)
    ):
        raise ValueError("rates and durations must be finite, durations nonnegative")
    norms = (
        np.ones(rates.shape[0])
        if jump_norms is None
        else np.asarray(jump_norms, dtype=float).ravel()
    )
    if (
        norms.shape != (rates.shape[0],)
        or not np.all(np.isfinite(norms))
        or np.any(norms < 0)
    ):
        raise ValueError(
            "give one finite nonnegative spectral-norm upper bound per jump"
        )
    weighted = np.sqrt(np.maximum(0.0, -rates)) * np.sqrt(dts) * norms[:, None]
    negativity = float(np.sum(weighted**2))
    if not np.isfinite(negativity):
        raise ArithmeticError("integrated negativity is not representable")
    return negativity


def time_local_factor(Gamma: float) -> float:
    """Amplification ``exp(2 Gamma)`` of the time-local certificate for signed rates.

    Multiply a static, trajectory or separable diamond gauge by this
    factor for a uniform bound ``Gamma`` on the integrated negativity.
    The same applies to the input-specific gauge with the negativity of
    the perturbed generator.
    """
    if not (np.isfinite(Gamma) and Gamma >= 0):
        raise ValueError("Gamma must be finite and nonnegative")
    with np.errstate(over="ignore"):
        amplification = float(np.exp(2.0 * Gamma))
    if not np.isfinite(amplification):
        raise ArithmeticError("time-local amplification is not representable")
    return amplification


def time_local_mean_factor(Gamma0: float, Gamma_delta: float) -> float:
    """Logarithmic-mean amplification of the time-local certificate.

    Integrating exp(2((1-lambda) Gamma_0 + lambda Gamma_delta)) over the
    interpolation parameter gives (exp(2 Gamma_delta) - exp(2 Gamma_0)) /
    (2 (Gamma_delta - Gamma_0)), and exp(2 Gamma_0) when they are equal.
    It never exceeds :func:`time_local_factor` of max(Gamma_0, Gamma_delta).
    """
    a, b = float(Gamma0), float(Gamma_delta)
    if not (np.isfinite(a) and np.isfinite(b) and a >= 0 and b >= 0):
        raise ValueError("Gamma0 and Gamma_delta must be finite and nonnegative")
    d = b - a
    if d == 0:
        return float(np.exp(2.0 * a))
    # exp(2a) (exp(2d) - 1) / (2d) without cancellation for small d.
    return float(np.exp(2.0 * a) * np.expm1(2.0 * d) / (2.0 * d))


@dataclass
class AmplificationRate:
    """Upper bound on the logarithmic norm of a generator.

    Attributes
    ----------
    value : verified upper bound on ``mu(L)`` for the stored generator.
    raw : solver optimum before verification.
    X : (N^2, N^2) feasible matrix (output kron input) that proves ``value``.
    status : solver status.
    feas_shift : multiple of the identity added to the solver's ``X``.
    """

    value: float
    raw: float
    X: Array
    status: str
    feas_shift: float


def _complement_basis(N: int) -> Array:
    """Integer basis of the complement of ``sum_i |ii>``, one vector per column."""
    B = np.zeros((N * N, N * N - 1))
    column = 0
    for i in range(N):
        for j in range(N):
            if i != j:
                B[i * N + j, column] = 1
                column += 1
    for i in range(N - 1):
        B[i * (N + 1), column] = 1
        B[(i + 1) * (N + 1), column] = -1
        column += 1
    return B


def _row_sum_upper(A: Array) -> float:
    """Upper bound on the spectral norm of a Hermitian matrix with entries
    bounded by the nonnegative ``A``."""
    return max(_sum_upward(row) for row in A)


def _verify_compressed(J: Array, X: Array, B: Array) -> bool:
    """Verify ``B^T (J + X) B >= 0`` for Hermitian ``J`` and ``X``.

    Each column of ``B`` has at most two entries, all of them 1 or -1. An
    entry of the product therefore sums at most eight stored numbers.
    """
    M = B.T @ (J + X) @ B
    M = 0.5 * (M + M.conj().T)
    absB = np.abs(B)
    size = absB.T @ (_abs_upper(J) + _abs_upper(X)) @ absB
    # The factor covers every rounding above, including that of size.
    error = _row_sum_upper(_up_array(size * _gamma(64)))
    for i in range(M.shape[0]):
        t = _shift_diag_down(float(np.real(M[i, i])), error)
        if t is None:
            return False
        M[i, i] = t
    return _verify_psd(M)


def _partial_trace_lambda_upper(Y: Array, N: int) -> float:
    """Upper bound on ``||Tr_out Y||_2`` for ``Y >= 0`` on output kron input.

    Sharper than :func:`_partial_trace_specnorm_upper`, whose row sums
    exceed the norm if the partial trace has off-diagonal entries. The
    eigensolver only proposes the bound.
    """
    Y4 = np.asarray(Y, dtype=complex).reshape(N, N, N, N)
    R = np.trace(Y4, axis1=0, axis2=2)
    R = 0.5 * (R + R.conj().T)
    size = np.trace(_abs_upper(Y).reshape(N, N, N, N), axis1=0, axis2=2)
    error = _row_sum_upper(_up_array(size * _gamma(4 * N + 16)))
    fallback = _partial_trace_specnorm_upper(Y, N)
    bound = float(np.linalg.eigvalsh(R)[-1]) + error
    step = max(error, _gamma(64) * max(bound, 0.0))
    for _ in range(30):
        bound = _up(bound + step)
        if bound >= fallback:
            break
        A = -R
        diagonal = [
            _shift_diag_down(bound, _up(float(np.real(R[i, i])) + error))
            for i in range(N)
        ]
        if all(t is not None for t in diagonal):
            A[np.diag_indices(N)] = diagonal
            if _verify_psd(A):
                return bound
        step *= 2
    return fallback


def amplification_rate(L: Array, solver: Optional[str] = None) -> AmplificationRate:
    """Verified upper bound on the logarithmic norm in the diamond norm.

    ``mu(L) = lim (||id + h L||_diamond - 1) / h`` for ``h -> 0+`` bounds
    the growth of the propagators, ``||Phi(b, a)||_diamond <=
    exp(int_a^b mu(L(t)) dt)``. It is zero for generators of Lindblad
    form and at most ``2 sum_l (-gamma_l)_+ ||V_l||^2``, for every choice
    of the jumps. It is the minimum of ``2 ||Tr_out X||`` over ``X >= 0``
    with ``Pi (J(L) + X) Pi >= 0``, where ``Pi`` projects onto the
    complement of the maximally entangled vector. Every feasible ``X``
    gives an upper bound. Needs cvxpy.

    Parameters
    ----------
    L : (N^2, N^2) superoperator that preserves Hermiticity and
        annihilates the trace. The bound allows for rounding errors in both
        properties.
    solver : cvxpy solver name; None uses ``DEFAULT_SDP_SOLVER``, ``""`` lets
        cvxpy choose.

    Returns
    -------
        AmplificationRate. Raises ValueError if ``L`` is not such a
        generator, RuntimeError if the SDP fails and VerificationFailure
        if feasibility cannot be verified.
    """
    import cvxpy as cp

    L = np.asarray(L, dtype=complex)
    n2 = L.shape[0] if L.ndim == 2 else 0
    N = int(round(np.sqrt(n2)))
    if N < 1 or L.shape != (N * N, N * N) or not np.all(np.isfinite(L)):
        raise ValueError("L must be a finite (N^2, N^2) superoperator")
    if not choi_roundtrip_exact(L):
        raise VerificationFailure("the Choi reindexing does not reproduce L exactly")
    if not np.any(L):
        return AmplificationRate(0.0, 0.0, np.zeros((n2, n2), complex), "zero", 0.0)
    J0 = choi_matrix(L)
    J = 0.5 * (J0 + J0.conj().T)
    # ||S||_diamond <= ||J(S)||_1 <= N ||J(S)||_F for the anti-Hermitian part,
    # and Tr_out J enters the trace of the output.
    skew = _up(N * _up(_fro_upper(J0 - J) * _up(1.0 + _gamma(4))))
    drift = _partial_trace_specnorm_upper(J, N)
    scale = float(np.linalg.norm(J))
    if skew + drift > 1e-8 * scale:
        raise ValueError("L must preserve Hermiticity and annihilate the trace")

    B = _complement_basis(N)
    if N == 1:
        X, raw, status = np.zeros((1, 1), complex), 0.0, "scalar"
    else:
        Q = np.linalg.qr(B)[0]
        # The SDP sees a generator of unit size.
        var = cp.Variable((n2, n2), hermitian=True)
        compressed = Q.T @ (J / scale + var) @ Q
        problem = cp.Problem(
            cp.Minimize(2 * cp.lambda_max(cp.partial_trace(var, [N, N], axis=0))),
            [var >> 0, 0.5 * (compressed + compressed.H) >> 0],
        )
        chosen = DEFAULT_SDP_SOLVER if solver is None else solver
        problem.solve(**({"solver": chosen} if chosen else {}))
        if problem.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"amplification rate SDP failed: {problem.status}")
        raw, status = scale * float(problem.value), problem.status
        X = scale * np.asarray(var.value)
        X = 0.5 * (X + X.conj().T)
    low = min(
        float(np.linalg.eigvalsh(X)[0]),
        float(np.linalg.eigvalsh(B.T @ (J + X) @ B)[0]) if N > 1 else 0.0,
    )
    floor = scale * _gamma(64)
    shift = max(0.0, -low) + floor
    for _ in range(60):
        shifted = X + shift * np.eye(n2)
        if _verify_psd(shifted) and (N == 1 or _verify_compressed(J, shifted, B)):
            top = _partial_trace_lambda_upper(shifted, N)
            value = _sum_upward([2.0 * top, drift, skew])
            return AmplificationRate(value, raw, shifted, status, shift)
        shift = 2.0 * shift + floor
    raise VerificationFailure("no verified feasible point of the rate SDP was found")


def integrated_amplification(L_list, dt, rate=amplification_rate) -> float:
    """``(1/2) int mu(L(t)) dt`` for a piecewise-constant generator.

    An option in place of :func:`integrated_negativity`: pass the result as
    ``Gamma`` to :func:`time_local_factor` or :func:`time_local_mean_factor`,
    which exponentiate ``2 Gamma``. It does not depend on the choice of the
    jumps, which may change from interval to interval. For one fixed traceless
    qubit Pauli jump both agree up to the verification allowance.

    Parameters
    ----------
    L_list : generators, one per interval.
    dt : float or sequence of interval durations.
    rate : function returning an :class:`AmplificationRate`.
    """
    L_list = list(L_list)
    dts = np.broadcast_to(np.asarray(dt, dtype=float), (len(L_list),))
    if not np.all(np.isfinite(dts)) or np.any(dts < 0):
        raise ValueError("durations must be finite and nonnegative")
    return 0.5 * _sum_upward(
        [_up(rate(L).value * h) for L, h in zip(L_list, dts, strict=True) if h > 0]
    )


def _trace_norm(Y: Array) -> float:
    Y = np.asarray(Y)
    return float(np.sum(np.abs(np.linalg.eigvalsh(0.5 * (Y + Y.conj().T)))))


def _choi_trace_norm(S: Array) -> float:
    """``||J(S)||_1``, an upper bound on the diamond norm of ``S``."""
    J = choi_matrix(np.asarray(S))
    return float(np.sum(np.linalg.svd(J, compute_uv=False)))


def _quick_dnorm(S: Array) -> float:
    """Cheap diamond-norm upper bound: closed form for ``-1j[B, .]``, else
    ``||J||_1``."""
    S = np.asarray(S)
    if not np.any(S):
        return 0.0
    if hamiltonian_part(S) is not None:
        try:
            return float(hamiltonian_dnorm(S).value_certified)
        except VerificationFailure:
            pass
    return _choi_trace_norm(S)


@dataclass
class InputGauge:
    """Input-specific Lindblad gauge.

    ``value`` bounds
    ``amplification * (1/2) int ||(G_delta - G_0)(rho_0(t))||_1 dt``
    for the static displacement or the trajectory box. ``rho_0(t)`` is
    the input transported by the nominal propagator (the normalised Choi
    state for process fidelity). ``correction`` is the part added to
    bound the integrand between quadrature nodes.
    """

    value: float
    correction: float


def input_gauge(
    G_list: Sequence[Array],
    Ghat_lists: Sequence[Sequence[Array]],
    dt,
    x=None,
    m=None,
    rho0: Optional[Array] = None,
    q: int = 8,
    amplification: float = 1.0,
    dnorm: Optional[Callable[[Array], float]] = None,
    nominal_amplification: Optional[float] = None,
) -> InputGauge:
    """Input-specific gauge of a static displacement ``x`` or a trajectory box ``m``.

    Fidelity change of a pure target measurement is at most this gauge
    when perturbed backward propagators contract the trace norm (CPTP),
    or are bounded by ``amplification``. Signed rates: use
    :func:`time_local_factor` of the perturbed generator's negativity.
    Diamond-gauge fallback if given a uniform nominal forward bound;
    pass ``nominal_amplification=1`` for a CPTP nominal. The exact
    integral vanishes if the structures annihilate the transported input,
    though the quadrature upper bound can be positive.

    Each interval splits into ``q`` pieces. Integrand at piece midpoints,
    bounded between them by
    ``||K||_diamond ||G_0^(k)||_diamond M |t - t_m|``, ``M`` bounding the
    nominal input trace norm on the piece. ``dnorm`` supplies the
    diamond-norm bound: default closed form for Hamiltonian commutators,
    else Choi-matrix trace norm (valid, looser). Pass
    ``lambda S: diamond_norm_free(S).value_certified`` for a tighter one.
    Box integrand: maximum over the ``2^p`` sign vertices, bounding every
    measurable trajectory with ``|delta_j(t)| <= m_j``.

    Parameters
    ----------
    G_list : sequence of tau (N^2, N^2) arrays
        Nominal generators.
    Ghat_lists : sequence of p sequences of tau (N^2, N^2) arrays
        Structure generators for unit displacement (``-1j[H_j, .]`` or
        ``D[V_j]``).
    dt : float or sequence of tau floats
        Interval durations.
    x : array_like, shape (p,), optional
        Static displacement.
    m : array_like, shape (p,), optional
        Box half-widths; give exactly one of ``x`` and ``m``.
    rho0 : (N, N) array, optional
        Input density operator for a state target; default the normalised
        Choi state (process fidelity).
    q : int
        Pieces per interval.
    amplification : float
        Bound on the perturbed backward factors, 1 for CPTP.
    dnorm : callable, optional
        Superoperator -> diamond-norm upper bound, evaluated once per object.
    nominal_amplification : float, optional
        Uniform bound on nominal forward propagation from t = 0. Use 1
        for CPTP or exp(2 Gamma_0) for a signed nominal. If omitted, bound
        the input norm on each piece from its midpoint and the local
        exponential growth of its velocity. Independent of the perturbed
        backward bound.

    Returns
    -------
    InputGauge
    """
    if (x is None) == (m is None):
        raise ValueError("give exactly one of x and m")
    if not isinstance(q, (int, np.integer)) or q < 1:
        raise ValueError(f"q must be a positive integer, got {q!r}")
    if not (np.isfinite(amplification) and amplification >= 1.0):
        raise ValueError("amplification must be finite and at least 1")
    if nominal_amplification is not None and not (
        np.isfinite(nominal_amplification) and nominal_amplification >= 1
    ):
        raise ValueError("nominal_amplification must be finite and at least 1")
    if dnorm is None:
        dnorm = _quick_dnorm
    cache: dict = {}

    def bound(S):
        if id(S) not in cache:
            value = float(dnorm(S))
            if not np.isfinite(value) or value < 0:
                raise ValueError("dnorm must return a finite nonnegative upper bound")
            cache[id(S)] = (S, value)
        return cache[id(S)][1]

    tau = len(G_list)
    p = len(Ghat_lists)
    if tau == 0 or p == 0 or any(len(lst) != tau for lst in Ghat_lists):
        raise ValueError("require structures on every nominal interval")
    dts = np.broadcast_to(np.asarray(dt, dtype=float), (tau,))
    if not np.all(np.isfinite(dts)) or np.any(dts < 0):
        raise ValueError("durations must be finite and nonnegative")
    if x is not None:
        weights = np.atleast_2d(np.asarray(x, dtype=float).ravel())
        bound_weights = np.abs(weights[0])
    else:
        mm = np.asarray(m, dtype=float).ravel()
        if np.any(mm < 0):
            raise ValueError("box half-widths must be nonnegative")
        signs = np.array(
            [[1 if (v >> j) & 1 else -1 for j in range(p)] for v in range(2**p)],
            dtype=float,
        )
        weights = signs * mm
        bound_weights = mm
    if weights.shape[1] != p or not np.all(np.isfinite(weights)):
        raise ValueError("one finite weight per structure")
    N2 = np.asarray(G_list[0]).shape[0]
    N = int(round(np.sqrt(N2)))
    if rho0 is None:
        state = None
    else:
        rho = np.asarray(rho0, dtype=complex)
        if rho.shape != (N, N):
            raise ValueError("rho0 must be N x N")
        state = rho.reshape(-1, order="F")
    S = np.eye(N2, dtype=complex)
    total = correction = 0.0
    for k in range(tau):
        Gk = np.asarray(G_list[k], dtype=complex)
        Ks = [np.asarray(lst[k], dtype=complex) for lst in Ghat_lists]
        h = dts[k] / q
        if h == 0:
            continue
        step_half = expm(0.5 * h * Gk)
        step = expm(h * Gk)
        k_bound = sum(
            w * bound(lst[k]) for w, lst in zip(bound_weights, Ghat_lists, strict=True)
        )
        g_bound = bound(G_list[k])
        for _ in range(q):
            S_mid = step_half @ S
            best = 0.0
            for w in weights:
                K = sum(wj * Kj for wj, Kj in zip(w, Ks, strict=True))
                if state is None:
                    Y = choi_matrix(K @ S_mid) / N
                else:
                    Y = (K @ S_mid @ state).reshape(N, N, order="F")
                best = max(best, _trace_norm(Y))
            if k_bound == 0:
                S = step @ S
                continue
            if nominal_amplification is None:
                if state is None:
                    rho_mid = choi_matrix(S_mid) / N
                    velocity = choi_matrix(Gk @ S_mid) / N
                else:
                    evolved = S_mid @ state
                    rho_mid = evolved.reshape(N, N, order="F")
                    velocity = (Gk @ evolved).reshape(N, N, order="F")
                # Both rho and its velocity evolve under Gk on this piece.
                # Bound the velocity by propagating it from the midpoint.
                speed = _trace_norm(velocity)
                if speed:
                    speed *= time_local_factor(g_bound * (h / 4))
                local_amp = _trace_norm(rho_mid) + (h / 2) * speed
            else:
                local_amp = nominal_amplification
                speed = g_bound * local_amp
            diamond = h * k_bound * local_amp
            slack = (h * k_bound) * (speed * (h / 4))
            sampled = h * best + slack
            if not np.isfinite(diamond):
                raise ArithmeticError("input gauge is not representable")
            if sampled <= diamond:
                total += sampled
                correction += slack
            else:
                total += diamond
            S = step @ S
    value = 0.5 * amplification * total
    error = 0.5 * amplification * correction
    if not (np.isfinite(value) and np.isfinite(error)):
        raise ArithmeticError("input gauge is not representable")
    return InputGauge(value=float(value), correction=float(error))


def input_radius_fn(
    build_G_list: Callable[[Array], Sequence[Array]],
    Ghat_lists: Sequence[Sequence[Array]],
    dt,
    mu0,
    d,
    FT: float,
    rho0: Optional[Array] = None,
    q: int = 8,
    amplification: float = 1.0,
    dnorm: Optional[Callable[[Array], float]] = None,
    nominal_amplification: Optional[float] = None,
) -> Callable[[float, float], float]:
    """Safe radius on the ray ``mu0 + s d`` from the input-specific gauge
    at each centre.

    At centre ``s`` with fidelity ``F`` the radius is
    ``(F - F_T) / input_gauge(build_G_list(mu0 + s d), ..., x=d).value``.
    ``F``: process fidelity (Choi input) or ``<chi|rho|chi>`` (``rho0``).
    Gauge even in ``d``, so the radius covers both sides. Admissible ray
    must keep perturbed propagators CPTP, or ``amplification`` must bound
    them. Pass ``nominal_amplification`` for a separate uniform bound on
    nominal forward propagation.

    Returns
    -------
    callable
        ``radius(F, s)`` for ``iterative_margin(safe_radius_at_fn=...)``.
    """
    mu0 = np.asarray(mu0, dtype=float)
    d = np.asarray(d, dtype=float)

    def radius(F: float, s: float) -> float:
        if not F > FT:
            return 0.0
        gauge = input_gauge(
            build_G_list(mu0 + s * d),
            Ghat_lists,
            dt,
            x=d,
            rho0=rho0,
            q=q,
            amplification=amplification,
            dnorm=dnorm,
            nominal_amplification=nominal_amplification,
        ).value
        return (F - FT) / gauge if gauge > 0 else float("inf")

    return radius

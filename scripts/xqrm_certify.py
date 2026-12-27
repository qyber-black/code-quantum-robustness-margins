# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ball-arithmetic margins for average-case and worst-case gate fidelity.

Reported values are Arb endpoints rounded outward to rationals. Floating
point only proposes Schur bases, probes and witness states; a poor
candidate can loosen a bound or lose a witness, never make one wrong.

Hamiltonians, structures and controls are exact rationals, with Arb pi
where needed. Stored float target ``U_s`` is its exact binary rational,
unitary only to rounding; the model target is polar factor ``Y``.
``eps = ||U_s' U_s - I||_F`` bounds ``||U_s - Y||_2`` and ``||U_s - Y||_F``:
for ``P = (U_s' U_s)^(1/2)``, ``|p - 1| <= |p^2 - 1|`` on the spectrum.
Exact unitarity gives ``eps = 0``.

Fidelities, with ``W = Y' U``:
    average case   F = |Tr W| / N;
    worst case     F_wc = min_psi |<psi|W|psi>|, cos(L/2) if shortest
                   spectral arc L < pi, else 0;
    process        F_pro = Re Tr(S_f' S) / N^2 for Liouville propagator S.
arccos F and arccos F_wc obey the triangle inequality along a path, speeds
||Hbar||_F / sqrt(N) (traceless) and ||H||_c = (lambda_max - lambda_min)/2.

Ray margins x = s d, s >= 0, follow Algorithm 1: march by certified
angular radii, search outward for an enclosed unsafe witness, bisect. A
safe probe extends the prefix only if its radius reaches back to it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite

import numpy as np
from flint import acb, acb_mat, arb
from scipy.linalg import eigh, schur

from xqrm_enclosures import angular_budget, ball, bounds

#: Working precision in bits of every enclosure (the least one used).
PRECISION = 128
#: Dyadic grid for ray coordinates and radii: 2^-52.
GRID = 1 << 52
#: Relative tolerance of the march stall and of the bracket.
REL_TOL = Fraction(1, 1 << 30)
#: Enclosures allowed per ray.
MAX_ENCLOSURES = 20000
#: Doublings tried by the witness search.
WITNESS_DOUBLINGS = 64


def precision_for(n, steps):
    """Bits for a product of ``steps`` ball matrices of size ``n``.

    Entrywise-absolute spectral norm of an n x n unitary is at most sqrt(n),
    so ball radii can grow by about n^(steps/2) (wrapping). Keep 64 bits
    beyond that, rounded up to a multiple of 64, at least PRECISION.
    """
    bits = 64 + (steps * (n - 1).bit_length() + 1) // 2
    return max(PRECISION, 64 * -(-bits // 64))


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------


def lower(value):
    """Rational lower endpoint of an arb ball."""
    return bounds(value)[0]


def upper(value):
    """Rational upper endpoint of an arb ball."""
    return bounds(value)[1]


def floor_grid(value):
    value = Fraction(value)
    return Fraction((value * GRID).__floor__(), GRID)


def ceil_grid(value):
    value = Fraction(value)
    return Fraction((value * GRID).__ceil__(), GRID)


def cball(value):
    """Exact acb for a Python complex (binary rationals) or a rational."""
    if isinstance(value, Fraction | int):
        return acb(ball(value))
    z = complex(value)
    return acb(ball(Fraction(z.real)), ball(Fraction(z.imag)))


def exact_matrix(array):
    """acb_mat with the exact binary-rational entries of a numpy array."""
    a = np.asarray(array, dtype=complex)
    return acb_mat([[cball(v) for v in row] for row in a])


def rational_matrix(rows):
    """acb_mat from nested lists of rationals or (re, im) rational pairs."""
    out = []
    for row in rows:
        line = []
        for v in row:
            if isinstance(v, tuple):
                line.append(acb(ball(v[0]), ball(v[1])))
            else:
                line.append(acb(ball(v)))
        out.append(line)
    return acb_mat(out)


def midpoint(matrix):
    """Floating midpoint of an acb_mat, as a complex ndarray."""
    n, m = matrix.nrows(), matrix.ncols()
    return np.array(
        [[complex(matrix[i, j].mid()) for j in range(m)] for i in range(n)],
        dtype=complex,
    )


def identity(n):
    return acb_mat([[int(i == j) for j in range(n)] for i in range(n)])


def adjoint(matrix):
    return matrix.conjugate().transpose()


def kron(a, b):
    """Kronecker product of two acb_mat."""
    n, m = a.nrows(), b.nrows()
    out = acb_mat(n * m, n * m)
    for i in range(n):
        for j in range(n):
            aij = a[i, j]
            if aij.is_zero():
                continue
            for k in range(m):
                for el in range(m):
                    out[i * m + k, j * m + el] = aij * b[k, el]
    return out


def frobenius_up(matrix):
    """Rational upper bound on the Frobenius norm."""
    total = sum(upper(abs(v)) ** 2 for v in matrix.entries())
    return upper(ball(total).sqrt())


def decimal_down(value, digits=16):
    """Decimal string not above ``value`` (directed rounding)."""
    return _decimal(Fraction(value), digits, floor=True)


def decimal_up(value, digits=16):
    """Decimal string not below ``value`` (directed rounding)."""
    return _decimal(Fraction(value), digits, floor=False)


def _decimal(q, digits, floor):
    """Scientific notation of q to ``digits`` significant digits."""
    if q == 0:
        return "0"
    a = abs(q)
    e = len(str(a.numerator)) - len(str(a.denominator))
    while Fraction(10) ** e > a:
        e -= 1
    while Fraction(10) ** (e + 1) <= a:
        e += 1
    k = digits - 1 - e
    scaled = q * Fraction(10) ** k
    n = scaled.__floor__() if floor else scaled.__ceil__()
    if n == 0:
        return "0"
    s = str(abs(n))
    sign = "-" if n < 0 else ""
    mantissa = s[0] + ("." + s[1:] if len(s) > 1 else "")
    return f"{sign}{mantissa}e{len(s) - 1 - k:+03d}"


# ---------------------------------------------------------------------------
# Propagators and fidelities
# ---------------------------------------------------------------------------


def unitary(hamiltonians, durations):
    """Enclosure of exp(-i dt_K H_K) ... exp(-i dt_1 H_1); the first acts first."""
    n = hamiltonians[0].nrows()
    result = identity(n)
    minus_i = acb(0, -1)
    for h, dt in zip(hamiltonians, durations, strict=True):
        result = (minus_i * ball(dt) * h).exp() * result
    return result


def liouville(generators, durations):
    """Enclosure of exp(dt_K G_K) ... exp(dt_1 G_1) for Liouville generators."""
    n = generators[0].nrows()
    result = identity(n)
    for g, dt in zip(generators, durations, strict=True):
        result = (ball(dt) * g).exp() * result
    return result


def hamiltonian_superop(h):
    """-i[H, .] in column stacking: -i (I kron H - H^T kron I)."""
    n = h.nrows()
    eye = identity(n)
    return acb(0, -1) * (kron(eye, h) - kron(h.transpose(), eye))


def dissipator(v):
    """D[V] at unit rate in column stacking."""
    n = v.nrows()
    eye = identity(n)
    vdv = adjoint(v) * v
    return kron(v.conjugate(), v) - (kron(eye, vdv) + kron(vdv.transpose(), eye)) / 2


@dataclass
class Target:
    """Target gate: stored rational matrix and its unitarity defect.

    ``eps`` bounds ||U_s - Y||_2 and ||U_s - Y||_F for the polar factor Y.
    """

    stored: acb_mat
    n: int = field(init=False)
    dag: acb_mat = field(init=False)
    eps: Fraction = field(init=False)

    def __post_init__(self):
        self.n = self.stored.nrows()
        self.dag = adjoint(self.stored)
        defect = self.dag * self.stored - identity(self.n)
        self.eps = (
            Fraction(0)
            if all(v.is_zero() for v in defect.entries())
            else frobenius_up(defect)
        )


def clamp_interval(lo, hi):
    lo, hi = max(Fraction(0), lo), min(Fraction(1), hi)
    if lo > hi:
        raise ArithmeticError("enclosure misses the physical fidelity range")
    return lo, hi


def amplitude_interval(target, u):
    """Rational enclosure of |Tr(Y' U)| / N."""
    n = target.n
    w = target.dag * u
    value = abs(w.trace()) / n
    lo, hi = bounds(value)
    if target.eps:
        widen = upper(ball(target.eps) / arb(n).sqrt())
        lo, hi = lo - widen, hi + widen
    return clamp_interval(lo, hi)


def process_interval(target, s):
    """Rational enclosure of Re Tr(S_Y' S) / N^2, S_Y = conj(Y) kron Y."""
    n = target.n
    sf = kron(target.stored.conjugate(), target.stored)
    value = (adjoint(sf) * s).trace().real / (n * n)
    lo, hi = bounds(value)
    if target.eps:
        # ||S_f - S_Y||_F <= eps (||U_s||_F + sqrt N), Cauchy-Schwarz with ||S||_F.
        fro_u = ball(frobenius_up(target.stored))
        widen = upper(
            ball(target.eps) * (fro_u + arb(n).sqrt()) * ball(frobenius_up(s)) / (n * n)
        )
        lo, hi = lo - widen, hi + widen
    return clamp_interval(lo, hi)


# ---------------------------------------------------------------------------
# Worst-case amplitude
# ---------------------------------------------------------------------------


def _arc(angles):
    """Floating shortest arc holding ``angles``: (length, centre, i_lo, i_hi)."""
    order = np.argsort(angles)
    a = angles[order]
    n = len(a)
    if n == 1:
        return 0.0, float(a[0]), int(order[0]), int(order[0])
    gaps = np.append(np.diff(a), a[0] + 2 * np.pi - a[-1])
    g = int(np.argmax(gaps))
    start, end = (g + 1) % n, g
    length = 2 * np.pi - float(gaps[g])
    centre = float(a[start]) + length / 2
    return length, centre, int(order[start]), int(order[end])


@dataclass
class WorstCase:
    lower: Fraction
    upper: Fraction
    arc_upper: Fraction | None


def worst_case_interval(target, u, average_upper=Fraction(1)):
    """Rational enclosure of F_wc = min_psi |<psi|Y' U|psi>|.

    Lower bound: Gershgorin discs of B = Q^-1 (e^{-i alpha} W) Q (Q floating
    Schur basis read exactly, Q^-1 enclosed) plus target defect eps localise
    the spectrum of unitary Y' U. Each disc meets the unit circle in an
    angle interval; union in an arc L < pi gives F_wc >= cos(L/2). Upper
    bound: Rayleigh quotient at the sum of the two extreme Schur vectors,
    and F_wc <= F.
    """
    n = target.n
    w = target.dag * u
    wf = midpoint(w)
    t, q = schur(wf, output="complex")
    angles = np.angle(np.diag(t))
    length, centre, i_lo, i_hi = _arc(angles)
    hi = min(Fraction(1), Fraction(average_upper))
    hi = min(hi, _witness_upper(w, q[:, i_lo] + q[:, i_hi], target.eps))
    if not (isfinite(length) and length < np.pi * (1 - 1e-9)):
        return WorstCase(Fraction(0), hi, None)
    alpha = Fraction(centre)
    rotation = acb(0, -ball(alpha)).exp()
    qm = exact_matrix(q)
    try:
        qinv = qm.inv()
    except (ZeroDivisionError, ValueError, ArithmeticError):
        return WorstCase(Fraction(0), hi, None)
    b = qinv * (rotation * w) * qm
    extra = Fraction(0)
    if target.eps:
        extra = n * upper(
            ball(frobenius_up(qinv)) * ball(target.eps) * ball(frobenius_up(qm))
        )
    pi_lo = lower(arb.pi())
    lows, highs = [], []
    for i in range(n):
        z = b[i, i]
        zc = acb(z.mid())
        rho = sum(upper(abs(b[i, j])) for j in range(n) if j != i)
        rho += upper(abs(z - zc)) + extra
        m = abs(zc)
        if not lower(m) > 0:
            return WorstCase(Fraction(0), hi, None)
        a_lo = lower((1 + m * m - ball(rho) ** 2) / (2 * m))
        if a_lo > 1:
            continue  # the disc misses the unit circle
        if a_lo <= -1:
            return WorstCase(Fraction(0), hi, None)
        # a_lo = 1 allows a tangent eigenvalue at the centre angle.
        half = Fraction(0) if a_lo == 1 else upper(ball(a_lo).acos())
        phi = zc.arg()
        if not phi.is_finite():
            return WorstCase(Fraction(0), hi, None)
        lows.append(lower(phi) - half)
        highs.append(upper(phi) + half)
    if not lows:
        raise ArithmeticError("no Gershgorin disc meets the unit circle")
    if min(lows) <= -pi_lo or max(highs) >= pi_lo:
        return WorstCase(Fraction(0), hi, None)
    arc = max(highs) - min(lows)
    if arc >= pi_lo:
        return WorstCase(Fraction(0), hi, arc)
    lo = max(Fraction(0), lower((ball(arc) / 2).cos()))
    if lo > hi:
        raise ArithmeticError("worst-case bounds cross")
    return WorstCase(lo, hi, arc)


def _witness_upper(w, vector, eps):
    p = acb_mat([[cball(v)] for v in np.asarray(vector, dtype=complex)])
    pd = adjoint(p)
    norm = (pd * p)[0, 0].real
    value = abs((pd * w * p)[0, 0]) / norm
    return upper(value + ball(eps))


# ---------------------------------------------------------------------------
# Speeds
# ---------------------------------------------------------------------------


def frobenius_interval(matrix):
    """Rational enclosure of the Frobenius norm."""
    # Arb abs of a ball straddling 0 keeps a negative lower end; squaring
    # it would give a positive Frobenius lower end for an exact zero matrix.
    los = sum(max(Fraction(0), lower(abs(v))) ** 2 for v in matrix.entries())
    his = sum(upper(abs(v)) ** 2 for v in matrix.entries())
    return lower(ball(los).sqrt()), upper(ball(his).sqrt())


def traceless_frobenius_interval(h):
    n = h.nrows()
    return frobenius_interval(h - (h.trace() / n) * identity(n))


def _is_diagonal(h):
    n = h.nrows()
    return all(h[i, j].is_zero() for i in range(n) for j in range(n) if i != j)


def _rayleigh(h, vector):
    p = acb_mat([[cball(v)] for v in np.asarray(vector, dtype=complex)])
    pd = adjoint(p)
    return (pd * h * p)[0, 0].real / (pd * p)[0, 0].real


def half_spread_interval(h):
    """Rational enclosure of ||H||_c = (lambda_max - lambda_min) / 2, H Hermitian.

    Diagonal H: from the diagonal. Otherwise the upper end is the smallest
    of the Gershgorin spread of Q^-1 H Q (Q floating eigenbasis),
    ||H - cI||_F and sqrt(||H - cI||_1 ||H - cI||_inf) for rational c; the
    lower end is half the difference of two Rayleigh quotients.
    """
    n = h.nrows()
    if all(v.is_zero() for v in h.entries()):
        return Fraction(0), Fraction(0)
    if _is_diagonal(h):
        diag = [h[i, i].real for i in range(n)]
        hi = (max(upper(d) for d in diag) - min(lower(d) for d in diag)) / 2
        lo = (max(lower(d) for d in diag) - min(upper(d) for d in diag)) / 2
        return max(Fraction(0), lo), hi
    hf = midpoint(h)
    hf = 0.5 * (hf + hf.conj().T)
    w, q = eigh(hf)
    c = Fraction(float(0.5 * (w[0] + w[-1])))
    shifted = h - ball(c) * identity(n)
    rows = [sum(upper(abs(shifted[i, j])) for j in range(n)) for i in range(n)]
    cols = [sum(upper(abs(shifted[i, j])) for i in range(n)) for j in range(n)]
    candidates = [
        frobenius_interval(shifted)[1],
        upper(ball(max(rows) * max(cols)).sqrt()),
    ]
    qm = exact_matrix(q)
    try:
        b = qm.inv() * h * qm
        los, his = [], []
        for i in range(n):
            radius = sum(upper(abs(b[i, j])) for j in range(n) if j != i)
            d = b[i, i].real
            los.append(lower(d) - radius)
            his.append(upper(d) + radius)
        candidates.append((max(his) - min(los)) / 2)
    except (ZeroDivisionError, ValueError, ArithmeticError):
        pass
    lo = (lower(_rayleigh(h, q[:, -1])) - upper(_rayleigh(h, q[:, 0]))) / 2
    return max(Fraction(0), lo), min(candidates)


def path_speeds(structures, durations):
    """Enclosures of the average and worst-case path speeds of a static ray.

    Average: sum_k dt_k ||Sbar_k||_F / sqrt(N). Worst case: sum_k dt_k
    ||S_k||_c. Also C = sum_k dt_k ||Sbar_k||_F, the structure constant.
    Keys "C", "avg", "wc" hold upper bounds (used by the continuation);
    "C_lo", "avg_lo", "wc_lo" hold lower bounds.
    """
    n = structures[0].nrows()
    cache = {}
    c_lo = c_hi = wc_lo = wc_hi = Fraction(0)
    for s, dt in zip(structures, durations, strict=True):
        key = id(s)
        if key not in cache:
            cache[key] = (traceless_frobenius_interval(s), half_spread_interval(s))
        (f_lo, f_hi), (h_lo, h_hi) = cache[key]
        dt = Fraction(dt)
        c_lo += dt * f_lo
        c_hi += dt * f_hi
        wc_lo += dt * h_lo
        wc_hi += dt * h_hi
    root = arb(n).sqrt()
    return {
        "C": c_hi,
        "C_lo": c_lo,
        "avg": upper(ball(c_hi) / root),
        "avg_lo": lower(ball(c_lo) / root),
        "wc": wc_hi,
        "wc_lo": wc_lo,
    }


# ---------------------------------------------------------------------------
# One-step radii
# ---------------------------------------------------------------------------


def one_step_radii(fidelity, speed, threshold):
    """Enclosures of r_0 and r_FS from fidelity and speed enclosures.

    ``fidelity`` and ``speed`` are rational (lo, hi) pairs.
    r_0 = (F - F_T) / (sqrt(1 - F_T^2) speed) is the threshold-local
    Lipschitz radius; r_FS = (arccos F_T - arccos F) / speed the angular
    one. Returns ((r0_lo, r0_hi), (rfs_lo, rfs_hi)). Lower ends are zero
    when F_lo <= F_T. Upper ends use F_hi when F_lo <= F_T < F_hi, and are
    None when the speed lower bound vanishes.
    """
    (f_lo, f_hi), (s_lo, s_hi) = fidelity, speed
    threshold = Fraction(threshold)
    root = ball(1 - threshold * threshold).sqrt()
    r0_lo = rfs_lo = Fraction(0)
    if f_lo > threshold and s_hi > 0:
        r0_lo = max(Fraction(0), lower(ball(f_lo - threshold) / (root * ball(s_hi))))
        rfs_lo = max(Fraction(0), lower(angular_budget(f_lo, threshold) / ball(s_hi)))
    if s_lo > 0 and f_hi > threshold:
        r0_hi = upper(ball(f_hi - threshold) / (root * ball(s_lo)))
        rfs_hi = upper(angular_budget(f_hi, threshold) / ball(s_lo))
    elif s_lo == 0:
        r0_hi = rfs_hi = None
    else:
        r0_hi = rfs_hi = Fraction(0)
    return (r0_lo, r0_hi), (rfs_lo, rfs_hi)


# ---------------------------------------------------------------------------
# Directional continuation
# ---------------------------------------------------------------------------


@dataclass
class RayResult:
    lower: Fraction
    upper: Fraction | None
    enclosures: int
    status: str


def angular_radius(f_lower, threshold, speed):
    if f_lower <= threshold:
        return Fraction(0)
    if speed == 0:
        return None
    return max(
        Fraction(0),
        floor_grid(lower(angular_budget(f_lower, threshold) / ball(speed))),
    )


def lipschitz_radius(f_lower, threshold, constant):
    if f_lower <= threshold:
        return Fraction(0)
    if constant == 0:
        return None
    return max(
        Fraction(0),
        floor_grid(lower(ball(Fraction(f_lower) - threshold) / ball(constant))),
    )


def continue_ray(
    evaluate,
    radius,
    threshold,
    *,
    cap,
    rel_tol=REL_TOL,
    max_enclosures=MAX_ENCLOSURES,
):
    """Certified prefix and enclosed unsafe witness along a ray s >= 0.

    ``evaluate(s)`` returns rational fidelity enclosure (lo, hi);
    ``radius(lo)`` rational r with F >= F_T on [s - r, s + r] (``None`` if
    unbounded). Prefix [0, P] covered by certified radii; ``upper`` is s
    with hi < F_T (or None), so connected margin M satisfies
    lower <= M < upper. Statuses: 'bracketed'; 'unresolved_midpoint'
    (bisection midpoint straddled F_T; bracket still valid); 'stalled'
    (march stall, no witness in the doublings or below ``cap``); 'cap'
    (prefix reached ``cap``); 'unsafe_origin' (F_lo <= F_T at 0);
    'zero_radius' (F_lo > F_T at 0 but radius rounds to 0);
    'enclosure_limit'.
    """
    threshold = Fraction(threshold)
    cap = Fraction(cap)
    count = 0

    def ev(s):
        nonlocal count
        count += 1
        return evaluate(s)

    lo0, _ = ev(Fraction(0))
    r = radius(lo0)
    if r is None:
        return RayResult(cap, None, count, "cap")
    if r == 0:
        status = "unsafe_origin" if lo0 <= threshold else "zero_radius"
        return RayResult(Fraction(0), None, count, status)
    prefix = min(cap, r)

    def march(prefix, limit):
        """Step from the prefix end by certified radii until a stall."""
        while count < max_enclosures and prefix < limit:
            lo, _ = ev(prefix)
            r = radius(lo)
            if r is None:
                return limit, "cap"
            new = min(limit, prefix + r)
            stalled = r < rel_tol * prefix
            prefix = new
            if stalled:
                return prefix, "stalled"
        if prefix >= limit:
            return prefix, "limit"
        return prefix, "enclosure_limit"

    prefix, state = march(prefix, cap)
    if state == "cap" or prefix >= cap:
        return RayResult(cap, None, count, "cap")
    if state == "enclosure_limit":
        return RayResult(prefix, None, count, "enclosure_limit")

    # Outward witness search with geometric growth from the stall point.
    witness = None
    safe_probe = prefix
    step = ceil_grid(prefix * rel_tol)
    for _ in range(WITNESS_DOUBLINGS):
        if count >= max_enclosures:
            break
        t = min(cap, prefix + step)
        lo, hi = ev(t)
        if hi < threshold:
            witness = t
            break
        if lo > threshold:
            r = radius(lo)
            if r is None or t - r <= prefix:
                prefix = cap if r is None else max(prefix, min(cap, t + r))
            safe_probe = max(safe_probe, t)
        if t >= cap:
            break
        step *= 2
    if witness is None:
        status = "cap" if prefix >= cap else "stalled"
        if count >= max_enclosures:
            status = "enclosure_limit"
        return RayResult(prefix, None, count, status)

    # Bisection between the best safe probe and the witness.
    status = "bracketed"
    left = max(prefix, safe_probe)
    while witness - left > rel_tol * prefix:
        if count >= max_enclosures:
            status = "enclosure_limit"
            break
        t = floor_grid((left + witness) / 2)
        if t <= left:
            break
        lo, hi = ev(t)
        if hi < threshold:
            witness = t
        elif lo > threshold:
            r = radius(lo)
            if r is not None and t - r <= prefix:
                prefix = max(prefix, min(witness, t + r))
            left = max(t, prefix)
        else:
            status = "unresolved_midpoint"
            break
    return RayResult(prefix, witness, count, status)


def signed_rays(evaluate_signed, radius, threshold, **kwargs):
    """Run :func:`continue_ray` for s d and -s d; returns {+1: ..., -1: ...}."""
    return {
        sign: continue_ray(
            lambda s, sign=sign: evaluate_signed(sign * s), radius, threshold, **kwargs
        )
        for sign in (1, -1)
    }


# ---------------------------------------------------------------------------
# Static rays of a piecewise-constant Hamiltonian
# ---------------------------------------------------------------------------


class StaticRay:
    """U(x) for H_k + x S_k with exact rational x, both fidelities cached."""

    def __init__(self, target, hamiltonians, structures, durations):
        self.target = target
        self.hamiltonians = list(hamiltonians)
        self.structures = list(structures)
        self.durations = [Fraction(dt) for dt in durations]
        self._cache = {}

    def unitary(self, x):
        x = Fraction(x)
        xb = ball(x)
        hs = [
            h + xb * s for h, s in zip(self.hamiltonians, self.structures, strict=True)
        ]
        return unitary(hs, self.durations)

    def _entry(self, x):
        x = Fraction(x)
        if x not in self._cache:
            self._cache[x] = {"U": self.unitary(x)}
        return self._cache[x]

    def average(self, x):
        e = self._entry(x)
        if "avg" not in e:
            e["avg"] = amplitude_interval(self.target, e["U"])
        return e["avg"]

    def worst(self, x):
        e = self._entry(x)
        if "wc" not in e:
            avg_hi = self.average(x)[1]
            wc = worst_case_interval(self.target, e["U"], avg_hi)
            e["wc"] = (wc.lower, wc.upper)
        return e["wc"]

    def clear(self):
        self._cache.clear()


def ray_margins(ray, speeds, threshold, *, cap, kinds=("avg", "wc"), **kwargs):
    """Signed continuation for each fidelity kind on a StaticRay.

    Returns {kind: {+1: RayResult, -1: RayResult}}.
    """
    out = {}
    for kind in kinds:
        speed = speeds[kind]
        fn = ray.average if kind == "avg" else ray.worst
        out[kind] = signed_rays(
            fn,
            lambda lo, speed=speed: angular_radius(lo, threshold, speed),
            threshold,
            cap=cap,
            **kwargs,
        )
        ray.clear()
    return out

#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Enclose the comparison margins and remaining tables of the xQRM paper.

Arb (python-flint) enclosures follow xqrm_certify: written values are ball
endpoints rounded outward to decimals; "_lo" is a lower bound, "_hi" an
upper bound. Floating point only proposes eigenbases and sample grids; a
candidate can loosen a bound, never make it wrong.

Kosut-Lidar-Rabitz margins (qrobustness.kosut, closed-system scalar
structure H_unc = delta Hhat, angular absorption of the nominal error)
use Hhat_k - d I, or Hhat_k - c_k I - d I when spectral centres c_k
differ between intervals. Any real shift is a global phase, so the bound
holds for every d. Each margin (constant and trajectory class, average
and worst-case nominal) uses the d that maximises it on the floating
model of qrobustness.kosut.shifted_rates (never worse than d = 0 or
mid-spectrum centring), read exactly and recorded (klr_shift*,
klr_family*). A constant shift leaves Htil(t) - <Htil> unchanged, so one
w_dev sweep covers every d:
    w_unc      max_k ||Hhat_k||_2, enclosed exactly (Hermitian norm below);
    w_avg      ||<Htil>||_2, <Htil> = T^-1 sum_k P_k' G_k P_k,
               G_k = int_0^dt e^{i H_k s} Hhat_k e^{-i H_k s} ds, enclosed
               by the Van Loan block exponential (no sampling);
    w_dev      sup_t ||Htil(t) - <Htil>||_2, the one sampled supremum.
               Grid samples of spacing h give a lower bound; the upper
               bound adds h^2/8 ||[H_k, [H_k, Hhat_k]]||_2 to the largest
               sample. Linear interpolation has norm at most the larger
               endpoint norm (convexity) and error at most h^2/8 sup ||g''||,
               ||g''|| = ||[H_k, [H_k, Hhat_k]]||_2 by unitary invariance.
    trajectory w_avg_traj = smallest of three upper bounds on
               sup_{|delta| <= 1} ||T^-1 int delta Htil||_2: triangle bound
               mean_k ||Hhat_k||_2 (w_mean); Gram bound of
               qrobustness.kosut.trajectory_gram_bound (midpoint
               interaction-picture structures, 8 pieces per interval, Gram
               matrix by acb_mat product, slope term from enclosed
               Frobenius norms); and, for a qubit, dual-grid bound of
               qrobustness.kosut.trajectory_dual_bound, each int |a(t).n|
               enclosed piece by piece between enclosed zeros (a zero not
               proved inside or outside an interval is dropped and
               2 d (|alpha| + R) added; unordered zeros use
               |int f| + 2 dt (R - |alpha|)).
               w_dev_traj = w_unc + w_avg_traj (closed form).
M^K increases in arccos F_T - arccos F_0 and decreases in each w, so its
lower end uses F_0_lo and the w upper ends, and conversely. M^K absorbs
the nominal error of trace amplitude F (as the floating drivers);
M^K_wc absorbs that of F_wc = min_psi |<psi|Y' U_0|psi>|, the
like-for-like target of a bound on the worst state overlap.

Berberich et al. (qrobustness.berberich, Theorem 2.1, interval-wise):
closed-form margins with enclosed spectral norms of the same centred
structures (w_mean, w_max) and, for the systematic class, the enclosed
w_avg above. Principal-logarithm condition m Delta w_max < pi is checked
on the upper end of m.

Hermitian spectral norms: floating eigenbasis Q read exactly, B = Q' A Q,
E = Q' Q - I. Eigenvalues of B are theta_i lambda_i(A) with
theta_i >= 1 - ||E||_F (Ostrowski), so
||A||_2 <= ||B||_inf / (1 - ||E||_F). Lower end: Rayleigh quotient at the
floating top eigenvector.

TFIM preparation: ground-state eigenvalues from Gershgorin discs of
Q^-1 H Q (ground disc isolated), eigenvector angle from Davis-Kahan,
state fidelity from the Fubini-Study triangle inequality, and
gapped-preparation radius beta g / (s (1 + 2 beta)) re-centred along each
ray (xqrm_certify.continue_ray).

Open-system worst case: F_wcch(Phi) = min over pure psi on system and
ancilla of <psi|(Y (x) I)'(Phi (x) id)(psi psi')(Y (x) I)|psi>, against
F_T^2. Unitary nominal: F_wcch = F_wc^2. Theorem 2 with Duhamel gives
Lipschitz constant t_f ||D||_dia / 2 per unit rate, one-step radius
(F_wc^2 - F_T^2) / L and, at each centre g, continuation lower bound
F_wc(U_0)^2 - ||Phi_g o U_0^-1 - id||_dia / 2. Diamond norm: Watrous dual
at a floating candidate (solver-free iteration of qrobustness.lindblad),
feasibility proved in ball arithmetic. Upper end: enclosed witness, an
explicit input with ancilla from a floating search, channel fidelity
enclosed below F_T^2 at a rational rate.

Subcommands (optional survey names; none means all):
    kosut [cnot threeq scaling duration singlequbit]   (threeq adds Berberich)
    tfim
    open [cnot threeq]       (one-step and continued; --onestep: one-step only)
    tables [multiparam crosstalk rays audit coherent state_variance
            closed_limit sweep]
Options: --workers (at most 24), --controllers N (first N only),
--rel-tol (target relative w_dev correction), --onestep, --results DIR
(same relative paths; default results/).

Writes (new files only), each with check_<name>.json (floating values
against enclosures, enclosed ratios, statistics):
    cnot-enclosed/kosut_cnot_0.999.csv, kosut_duration_0.999.csv,
        cnot_dephasing_worst_0.999.csv
    multiparameter-margin-enclosed/kosut_threeq_0.999.csv (with Berberich),
        multiparam_gauge_0.999.csv, crosstalk_0.999.csv,
        algorithm_rays_0.999.csv, check_bracket_audit_0.999.json
    scaling-enclosed/kosut_scaling4q_0.999.csv
    single-qubit-enclosed/kosut_single_qubit_0.999.csv
    state-examples-enclosed/tfim_preparation_0.999.csv,
        state_variance_0.999.csv, closed_limit.csv
    lindblad-margin-enclosed/open_rates_worst_0.999.csv and
        open_rates_worst_onestep_0.999.csv, open_coherent_0.999.csv,
        open_threshold_sweep.csv
    cnot-enclosed/cnot_dephasing_worst_onestep_0.999.csv
(under results/, or --results DIR). Needs python-flint; the repository
venv has none.
"""

from __future__ import annotations

import os

# One BLAS thread per worker keeps the floating candidates deterministic.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/src")]

import numpy as np  # noqa: E402
from flint import acb, acb_mat, arb, ctx  # noqa: E402
from scipy.linalg import eigh, expm  # noqa: E402

import certify_surveys as cs  # noqa: E402
import xqrm_certify as xc  # noqa: E402
from qrobustness import berberich as bbl  # noqa: E402
from qrobustness import kosut as kol  # noqa: E402
from qrobustness import worstcase as wcl  # noqa: E402
from xqrm_enclosures import ball  # noqa: E402

ctx.prec = xc.PRECISION

THRESHOLD = Fraction(999, 1000)
DIGITS = 17
#: Default target of h^2/8 ||[H,[H,Hhat]]|| relative to the sampled w_dev.
REL_TOL = Fraction(1, 10**5)
#: Grid points per interval of the first (coarse) w_dev pass.
COARSE_POINTS = 16
#: Most grid points per interval of the fine pass.
MAX_POINTS = 1 << 14
RES = ROOT / "results"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def lo(value):
    return "" if value is None else xc.decimal_down(value, DIGITS)


def hi(value):
    return "" if value is None else xc.decimal_up(value, DIGITS)


def _f(text):
    return None if text in ("", None) else Fraction(text)


def hermitian_norm_interval(a):
    """Rational enclosure (lo, hi) of ||A||_2 for a Hermitian ball matrix A."""
    n = a.nrows()
    if all(v.is_zero() for v in a.entries()):
        return Fraction(0), Fraction(0)
    if xc._is_diagonal(a):
        vals = [abs(a[i, i]) for i in range(n)]
        return max(xc.lower(v) for v in vals), max(xc.upper(v) for v in vals)
    fro = xc.frobenius_interval(a)[1]
    af = xc.midpoint(a)
    af = 0.5 * (af + af.conj().T)
    w, q = eigh(af)
    top = int(np.argmax(np.abs(w)))
    qm = xc.exact_matrix(q)
    qh = xc.adjoint(qm)
    b = qh * a * qm
    e = qh * qm - xc.identity(n)
    e_up = xc.frobenius_up(e)
    upper = fro
    if e_up < Fraction(1, 2):
        rows = max(sum(xc.upper(abs(b[i, j])) for j in range(n)) for i in range(n))
        upper = min(upper, xc.upper(ball(rows) / (1 - ball(e_up))))
    rayleigh = abs(b[top, top]) / (1 + e[top, top].real)
    return max(Fraction(0), xc.lower(rayleigh)), upper


def block(a, rows, cols):
    """Sub-matrix of an acb_mat (ranges of indices)."""
    out = acb_mat(len(rows), len(cols))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            out[i, j] = a[r, c]
    return out


def time_average(h, a, dt):
    """Enclosure of int_0^dt e^{i H s} A e^{-i H s} ds (Van Loan).

    The top-right block of exp(dt [[iH, A], [0, iH]]) is
    int_0^dt e^{iH(dt-s)} A e^{iHs} ds = (int_0^dt e^{iHu} A e^{-iHu} du) e^{iH dt}.
    """
    n = h.nrows()
    ih = acb(0, 1) * h
    big = acb_mat(2 * n, 2 * n)
    for i in range(n):
        for j in range(n):
            big[i, j] = ih[i, j]
            big[i, n + j] = a[i, j]
            big[n + i, n + j] = ih[i, j]
    top_right = block((ball(dt) * big).exp(), range(n), range(n, 2 * n))
    return top_right * (acb(0, -1) * ball(dt) * h).exp()


def commutator(a, b):
    return a * b - b * a


# ---------------------------------------------------------------------------
# Kosut measures and margins
# ---------------------------------------------------------------------------


def _norm_cache(structs):
    cache = {}
    out = []
    for s in structs:
        key = id(s)
        if key not in cache:
            cache[key] = hermitian_norm_interval(s)
        out.append(cache[key])
    return out


def centred_structs(structs):
    """Hhat_k - c_k I, c_k the floating spectral centre read exactly (cached by id)."""
    cache = {}
    out = []
    for s in structs:
        key = id(s)
        if key not in cache:
            c = kol.spectral_centre(xc.midpoint(s))
            cache[key] = s if c == 0 else s - ball(Fraction(c)) * xc.identity(s.nrows())
        out.append(cache[key])
    return out


def _sqrt_nonneg(x):
    """Ball containing sqrt(y) for every y >= 0 in the ball x."""
    if xc.lower(x) > 0:
        return x.sqrt()
    up = xc.upper(x)
    if up <= 0:
        return arb(0)
    rad = xc.upper(ball(up).sqrt())
    half = ball(rad) / 2
    return half + arb(0, ball(xc.upper(half)))


def _fro_ball(a):
    """Ball of the Frobenius norm of an acb_mat."""
    return _sqrt_nonneg(sum(v.real * v.real + v.imag * v.imag for v in a.entries()))


def _min_pair(*balls):
    """Rational (lo, hi) enclosure of the minimum of several arb balls."""
    return min(xc.lower(b) for b in balls), min(xc.upper(b) for b in balls)


def trajectory_gram_data(hams, structs, dt, prefix, q=kol.GRAM_PIECES):
    """Enclosed data of qrobustness.kosut.trajectory_gram_bound.

    Midpoints P_k' e^{i H_k s} B_k e^{-i H_k s} P_k of q pieces per interval
    (B_k traceless part, tau_k = tr Hhat_k / N), Gram matrix by one acb_mat
    product, slope term from Frobenius norm balls. Constant shift
    Hhat_k - d I changes only tau_k; gram_eval evaluates the bound at d.
    """
    tau = len(hams)
    n = hams[0].nrows()
    dt = Fraction(dt)
    h = dt / q
    eye = xc.identity(n)
    rows, taus = [], []
    slope = norms = arb(0)
    for k in range(tau):
        a, hk = structs[k], hams[k]
        t_k = (a.trace() / n).real
        b = a - acb(t_k) * eye
        e_half = (acb(0, 1) * ball(h / 2) * hk).exp()
        e_step = (acb(0, 1) * ball(h) * hk).exp()
        deriv = _fro_ball(commutator(hk, a))
        fro = _fro_ball(b)
        pk, pk_h = prefix[k], xc.adjoint(prefix[k])
        e = e_half
        for i in range(q):
            if i:
                e = e_step * e
            rows.append((pk_h * (e * b * xc.adjoint(e)) * pk).entries())
            taus.append(t_k)
        slope += q * deriv * ball(h * h)
        norms += q * fro * ball(h)
    x = acb_mat(rows)
    full = x.conjugate() * x.transpose()
    m = len(rows)
    gram = [[full[i, j].real for j in range(m)] for i in range(m)]
    s_b = arb(0)
    for i in range(m):
        for j in range(i, m):
            s_b += (1 if i == j else 2) * abs(gram[i][j])
    return {
        "gram": gram,
        "taus": taus,
        "corr": slope * norms / 2,
        "s_b": s_b,
        "h": h,
        "q": q,
        "n": n,
        "tau": tau,
        "dt": dt,
    }


def gram_eval(data, d=Fraction(0)):
    """Arb balls (b1, b2) of the Gram bound for the structures Hhat_k - d I."""
    n, q, h, dt = data["n"], data["q"], data["h"], data["dt"]
    taus = [t - ball(d) for t in data["taus"]]
    gram = data["gram"]
    s_a = arb(0)
    m = len(taus)
    for i in range(m):
        for j in range(i, m):
            s_a += (1 if i == j else 2) * abs(gram[i][j] + n * taus[i] * taus[j])
    tau_abs = ball(dt / q) * sum((abs(t) for t in taus), arb(0))
    hh = ball(h * h)
    kappa = (arb(n - 1) / n).sqrt()
    big_t = ball(data["tau"] * dt)
    b1 = (kappa * _sqrt_nonneg(hh * data["s_b"] + data["corr"]) + tau_abs) / big_t
    b2 = _sqrt_nonneg(hh * s_a + data["corr"]) / big_t
    return b1, b2


def gram_float_model(data):
    """The floating qrobustness.kosut.GramModel at the midpoints of the data."""
    gram = np.array([[float(g.mid()) for g in row] for row in data["gram"]])
    return kol.GramModel(
        gram=gram,
        taus=np.array([float(t.mid()) for t in data["taus"]]),
        corr=float(data["corr"].mid()),
        h=float(data["h"]),
        q=data["q"],
        N=data["n"],
        dt=float(data["dt"]),
        T=float(data["tau"] * data["dt"]),
        s_b=float(np.sum(np.abs(gram))),
    )


def _bloch_arb(x):
    """Bloch vector (Re tr(X sigma_i) / 2) of a 2 x 2 acb_mat, as three arbs."""
    return (
        (x[0, 1] + x[1, 0]).real / 2,
        ((x[0, 1] - x[1, 0]) * acb(0, 1)).real / 2,
        (x[0, 0] - x[1, 1]).real / 2,
    )


def _abs_integral_arb(alpha, beta, gamma, omega, dt):
    """Ball containing int_0^dt |alpha + beta cos(omega s) + gamma sin(omega s)| ds.

    Caller proves omega > 0. Zeros enclosed from acos and atan2; a zero not
    proved inside or outside (0, dt) is dropped and 2 d sup|f| added (d its
    possible distance to the endpoint). If zeros cannot be ordered, or
    |alpha| < R is not proved, use |int f| + 2 dt max(R - |alpha|, 0).
    """
    dtb = ball(dt)

    def prim(s):
        return (
            alpha * s
            + (beta * (omega * s).sin() + 2 * gamma * ((omega * s / 2).sin()) ** 2)
            / omega
        )

    whole = prim(dtb)
    r = _sqrt_nonneg(beta * beta + gamma * gamma)
    gap = r - abs(alpha)
    if xc.upper(gap) <= 0:
        return abs(whole)
    fallback = abs(whole) + 2 * dtb * ball(max(Fraction(0), xc.upper(gap)))
    if xc.lower(gap) <= 0 or xc.lower(r) <= 0:
        return fallback
    theta = (-alpha / r).acos()
    # Keep psi off the atan2 branch cut (beta < 0, gamma ~ 0); psi in (-pi, 2 pi).
    if xc.upper(beta) < 0:
        psi = arb.atan2(-gamma, -beta) + arb.pi()
    else:
        psi = arb.atan2(gamma, beta)
    jmax = math.ceil(float(omega.mid()) * float(dt) / (2 * math.pi)) + 2
    two_pi = 2 * arb.pi()
    sup_f = abs(alpha) + r
    zeros, err = [], arb(0)
    for j in range(-1, jmax + 1):
        for sign in (1, -1):
            z = (psi + sign * theta + j * two_pi) / omega
            z_lo, z_hi = xc.lower(z), xc.upper(z)
            if z_hi <= 0 or z_lo >= dt:
                continue
            if z_lo > 0 and z_hi < dt:
                zeros.append(z)
            elif z_lo <= 0:
                err += 2 * ball(z_hi) * sup_f
            else:
                err += 2 * ball(dt - z_lo) * sup_f
    zeros.sort(key=lambda z: float(z.mid()))
    for a, b in zip(zeros[:-1], zeros[1:], strict=True):
        if not xc.upper(a) < xc.lower(b):
            return fallback
    vals = [arb(0)] + [prim(z) for z in zeros] + [whole]
    total = sum(
        (abs(v2 - v1) for v1, v2 in zip(vals[:-1], vals[1:], strict=True)), arb(0)
    )
    return total + err


def qubit_dual_interval(hams, structs, dt, prefix, n=kol.DUAL_GRID):
    """Enclosure of qrobustness.kosut.trajectory_dual_bound.

    Same cube-face grid; g(c) = sum_k int |a_k(s).c| enclosed per interval
    by _abs_integral_arb, divided by |c| (homogeneity). Returns rationals
    (grid, lo, hi): grid a lower bound on the traceless-part supremum
    (grid maximum), [lo, hi] enclosing max_grid / cos(rho) + mean |tau|.
    """
    tau = len(hams)
    dt = Fraction(dt)
    parts = []
    traces = []
    for k in range(tau):
        pk, pk_h = prefix[k], xc.adjoint(prefix[k])
        a = structs[k]
        traces.append((a.trace() / 2).real)
        b = _bloch_arb(pk_h * a * pk)
        hv = _bloch_arb(pk_h * hams[k] * pk)
        hn = _sqrt_nonneg(hv[0] * hv[0] + hv[1] * hv[1] + hv[2] * hv[2])
        if xc.lower(hn) > 0:
            u = tuple(v / hn for v in hv)
            bu = b[0] * u[0] + b[1] * u[1] + b[2] * u[2]
            u0 = tuple(bu * v for v in u)
            u1 = tuple(bv - v for bv, v in zip(b, u0, strict=True))
            u2 = (
                -(u[1] * u1[2] - u[2] * u1[1]),
                -(u[2] * u1[0] - u[0] * u1[2]),
                -(u[0] * u1[1] - u[1] * u1[0]),
            )
            parts.append(("rot", u0, u1, u2, 2 * hn))
        else:
            # No proved rotation: int |a.c| <= dt |b| |c| (valid, crude).
            parts.append(
                ("flat", _sqrt_nonneg(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]))
            )
    centres = [Fraction(2 * i + 1 - n, n) for i in range(n)]
    best_lo = best_hi = None
    for axis in range(3):
        for c1 in centres:
            for c2 in centres:
                cq = [c1, c2]
                cq.insert(axis, Fraction(1))
                norm_c = ball(cq[0] ** 2 + cq[1] ** 2 + cq[2] ** 2).sqrt()
                c = [ball(v) for v in cq]
                total = arb(0)
                for part in parts:
                    if part[0] == "flat":
                        total += ball(dt) * part[1] * norm_c
                        continue
                    _, u0, u1, u2, omega = part
                    al = c[0] * u0[0] + c[1] * u0[1] + c[2] * u0[2]
                    be = c[0] * u1[0] + c[1] * u1[1] + c[2] * u1[2]
                    ga = c[0] * u2[0] + c[1] * u2[1] + c[2] * u2[2]
                    total += _abs_integral_arb(al, be, ga, omega, dt)
                v = total / norm_c
                lo_v, hi_v = xc.lower(v), xc.upper(v)
                best_lo = lo_v if best_lo is None else max(best_lo, lo_v)
                best_hi = hi_v if best_hi is None else max(best_hi, hi_v)
    return {
        "best_lo": best_lo,
        "best_hi": best_hi,
        "n": n,
        "traces": traces,
        "tau": tau,
        "dt": dt,
    }


def dual_eval(data, d=Fraction(0)):
    """Rationals (grid, lo, hi) of the qubit dual bound for Hhat_k - d I.

    Only the trace parts tau_k change with d; grid is the lower bound on the
    supremum of the traceless part, [lo, hi] encloses max_grid / cos(rho) +
    mean |tau_k - d|.
    """
    n, dt = data["n"], data["dt"]
    big_t = ball(data["tau"] * dt)
    tau_abs = sum((ball(dt) * abs(t - ball(d)) for t in data["traces"]), arb(0))
    cos_rho = (1 - arb(2) / (n * n)).sqrt()
    grid = xc.lower(ball(data["best_lo"]) / big_t)
    lo = xc.lower(ball(data["best_lo"]) / big_t / cos_rho + tau_abs / big_t)
    hi = xc.upper(ball(data["best_hi"]) / big_t / cos_rho + tau_abs / big_t)
    return grid, lo, hi


def dual_float_model(data):
    """The floating qrobustness.kosut.DualModel at the midpoints of the data."""
    n, dt = data["n"], data["dt"]
    big_t = data["tau"] * dt
    return kol.DualModel(
        lo=float(data["best_lo"] / big_t),
        cos_rho=float(np.sqrt(1.0 - 2.0 / (n * n))),
        traces=np.array([float(t.mid()) for t in data["traces"]]),
        dt=float(dt),
        T=float(big_t),
    )


def kosut_family(hams, structs, dt, *, rel_tol=REL_TOL):
    """Enclosed shift-independent Kosut data of the structures ``structs``.

    Constant shift Hhat_k - d I is a global phase and leaves Htil(t) -
    <Htil> and w_dev unchanged, so one w_dev sweep covers every d. Returns
    structures, hams, dt, T (exact), propagator U (acb_mat), havg (ball
    <Htil>), w_dev (lo, hi), Gram data, (qubit) dual data, and w_dev
    diagnostics points (grid points used), corr (largest interpolation
    correction), rel (corr over w_dev_lo). rates_at evaluates measures at d.
    """
    tau = len(hams)
    n = hams[0].nrows()
    dt = Fraction(dt)
    big_t = tau * dt

    minus_i = acb(0, -1)
    prefix = [xc.identity(n)]
    for h in hams:
        prefix.append((minus_i * ball(dt) * h).exp() * prefix[-1])

    gram = trajectory_gram_data(hams, structs, dt, prefix)
    dual = qubit_dual_interval(hams, structs, dt, prefix) if n == 2 else None

    acc = acb_mat(n, n)
    for k in range(tau):
        g = time_average(hams[k], structs[k], dt)
        acc += xc.adjoint(prefix[k]) * g * prefix[k]
    havg = acc / ball(big_t)
    havg = (havg + xc.adjoint(havg)) / 2  # Hermitian by construction
    w_avg = hermitian_norm_interval(havg)

    # Second derivative norms and the interval-local centres P_k <Htil> P_k'.
    ad2, centre = [], []
    for k in range(tau):
        c1 = commutator(hams[k], structs[k])
        ad2.append(hermitian_norm_interval(commutator(hams[k], c1))[1])
        centre.append(prefix[k] * havg * xc.adjoint(prefix[k]))

    def sweep(points):
        best_lo = Fraction(0)
        best_hi = Fraction(0)
        corr_max = Fraction(0)
        for k in range(tau):
            m = points[k]
            step = dt / m
            e_step = (acb(0, 1) * ball(step) * hams[k]).exp()
            e = xc.identity(n)
            a = structs[k]
            local_hi = Fraction(0)
            for j in range(m + 1):
                if j:
                    e = e_step * e
                g = e * a * xc.adjoint(e) - centre[k]
                g = (g + xc.adjoint(g)) / 2
                v_lo, v_hi = hermitian_norm_interval(g)
                best_lo = max(best_lo, v_lo)
                local_hi = max(local_hi, v_hi)
            corr = xc.upper(ball(step) ** 2 / 8 * ball(ad2[k]))
            corr_max = max(corr_max, corr)
            best_hi = max(best_hi, local_hi + corr)
        return best_lo, best_hi, corr_max

    coarse = [COARSE_POINTS] * tau
    w_lo, w_hi, corr = sweep(coarse)
    points = coarse
    if w_lo > 0 and corr > rel_tol * w_lo:
        # h^2/8 ad2 <= rel_tol w_lo  <=>  m >= dt sqrt(ad2 / (8 rel_tol w_lo)).
        points = [
            min(
                MAX_POINTS,
                max(
                    COARSE_POINTS,
                    math.ceil(
                        float(dt)
                        * math.sqrt(float(ad2[k]) / (8 * float(rel_tol * w_lo)))
                        * (1 + 1e-9)
                    ),
                ),
            )
            for k in range(tau)
        ]
        w_lo, w_hi, corr = sweep(points)
    return {
        "structs": structs,
        "hams": hams,
        "dt": dt,
        "havg": havg,
        "w_avg0": w_avg,
        "w_dev": (w_lo, w_hi),
        "gram": gram,
        "dual": dual,
        "T": big_t,
        "U": prefix[-1],
        "points": sum(p + 1 for p in points),
        "corr": corr,
        "rel": (corr / w_lo) if w_lo else None,
        "cache": {},
    }


def _shifted(structs, d):
    """Hhat_k - d I (cached by id, so repeated structures share one matrix)."""
    if d == 0:
        return list(structs)
    cache, out = {}, []
    for s in structs:
        key = id(s)
        if key not in cache:
            cache[key] = s - ball(d) * xc.identity(s.nrows())
        out.append(cache[key])
    return out


def rates_at(fam, d):
    """Enclosed Kosut measures of the family structures shifted by -d I.

    Returns a dict of rational (lo, hi) pairs: w_unc, w_avg, w_dev,
    w_avg_traj (the smallest trajectory bound), w_dev_traj, w_mean (the
    triangle bound, also Berberich's mean norm), w_avg_traj_gram,
    w_avg_traj_dual (qubit; else None), w_avg_traj_dual_grid (a lower bound
    on the qubit supremum), w_max, w_sq_sum; T, U and the w_dev
    diagnostics from the family; shift d.
    """
    d = Fraction(d)
    if d in fam["cache"]:
        return fam["cache"][d]
    structs = _shifted(fam["structs"], d)
    tau = len(structs)
    norms = _norm_cache(structs)
    w_unc = (max(v[0] for v in norms), max(v[1] for v in norms))
    w_mean = (sum(v[0] for v in norms) / tau, sum(v[1] for v in norms) / tau)
    if d == 0:
        w_avg = fam["w_avg0"]
    else:
        havg = fam["havg"] - ball(d) * xc.identity(fam["havg"].nrows())
        w_avg = hermitian_norm_interval(havg)
    w_gram = _min_pair(*gram_eval(fam["gram"], d))
    cands = [w_mean, w_gram]
    w_dual = dual_grid = None
    if fam["dual"] is not None:
        dual_grid, lo_d, hi_d = dual_eval(fam["dual"], d)
        w_dual = (lo_d, hi_d)
        cands.append(w_dual)
    w_avg_traj = (min(c[0] for c in cands), min(c[1] for c in cands))
    out = {
        "w_unc": w_unc,
        "w_avg": w_avg,
        "w_dev": fam["w_dev"],
        "w_avg_traj": w_avg_traj,
        "w_dev_traj": (w_unc[0] + w_avg_traj[0], w_unc[1] + w_avg_traj[1]),
        "w_mean": w_mean,
        "w_avg_traj_gram": w_gram,
        "w_avg_traj_dual": w_dual,
        "w_avg_traj_dual_grid": dual_grid,
        "w_max": w_unc,
        "w_sq_sum": (sum(v[0] ** 2 for v in norms), sum(v[1] ** 2 for v in norms)),
        "T": fam["T"],
        "U": fam["U"],
        "points": fam["points"],
        "corr": fam["corr"],
        "rel": fam["rel"],
        "shift": d,
    }
    fam["cache"][d] = out
    return out


def family_model(fam):
    """Floating qrobustness.kosut.ShiftModel of a family (midpoints).

    It only selects the shift. The margins are enclosed at that shift.
    """
    ranges = [kol._eig_range(xc.midpoint(s)) for s in fam["structs"]]
    avg_lo, avg_hi = kol._eig_range(xc.midpoint(fam["havg"]))
    return kol.ShiftModel(
        T=float(fam["T"]),
        lo=np.array([r[0] for r in ranges]),
        hi=np.array([r[1] for r in ranges]),
        avg_lo=avg_lo,
        avg_hi=avg_hi,
        w_dev=float((fam["w_dev"][0] + fam["w_dev"][1]) / 2),
        gram=gram_float_model(fam["gram"]),
        dual=None if fam["dual"] is None else dual_float_model(fam["dual"]),
    )


def kosut_families(hams, structs, dt, *, rel_tol=REL_TOL):
    """The shift families of qrobustness.kosut.shifted_rates, enclosed.

    'const' (the structures, shifts d) always; 'mid' (centred_structs, then
    d) when the floating spectral centres differ between intervals. Returns
    (families, models, extras): extras are the candidate shifts that put
    the mid-spectrum centring into the 'const' family when the centres agree.
    """
    mids = [kol.spectral_centre(xc.midpoint(s)) for s in structs]
    uniform = len(set(mids)) == 1
    fams = {"const": kosut_family(hams, structs, dt, rel_tol=rel_tol)}
    extras = {"const": (mids[0],) if uniform else ()}
    if not uniform:
        fams["mid"] = kosut_family(hams, centred_structs(structs), dt, rel_tol=rel_tol)
        extras["mid"] = ()
    models = {name: family_model(fam) for name, fam in fams.items()}
    return fams, models, extras


def choose_family_shift(models, extras, y, uncertainty):
    """(family, d) with the largest floating margin (kosut.choose_shift)."""
    best = None
    for name, model in models.items():
        d, m = kol.choose_shift(model, y, uncertainty, extras[name])
        if best is None or m > best[2]:
            best = (name, d, m)
    return best[0], Fraction(best[1])


def kosut_rates(hams, structs, dt, *, rel_tol=REL_TOL, centred=False, shift=0):
    """Enclosed measures of ``structs`` (centred first if asked) shifted by -shift I."""
    base = centred_structs(structs) if centred else structs
    return rates_at(kosut_family(hams, base, dt, rel_tol=rel_tol), Fraction(shift))


def _budget(fidelity, threshold):
    """Ball of arccos F_T - arccos F (F a rational in (0, 1])."""
    fidelity = Fraction(fidelity)
    centre = arb(0) if fidelity >= 1 else ball(fidelity).acos()
    return ball(threshold).acos() - centre


def _kosut_value(budget, big_t, w_unc, w_avg, w_dev):
    """Ball of M^K for a rational angular budget and rational rates.

    F_eff = cos(budget), y = 2 sqrt(ln(1 + sqrt(2 (1 - F_eff)))),
    M = 2 y^2 / (b + sqrt(b^2 + 4 a y^2)), a = T^2 w_unc w_dev, b = 4 T w_avg.
    Returns None when a = b = 0 (the structure does not enter the bound).
    """
    if budget <= 0:
        return arb(0)
    eps = 1 - ball(budget).cos()
    y = 2 * (1 + (2 * eps).sqrt()).log().sqrt()
    tb = ball(big_t)
    a = tb * tb * ball(w_unc) * ball(w_dev)
    b = 4 * tb * ball(w_avg)
    if w_avg == 0 and (w_unc == 0 or w_dev == 0):
        return None
    y2 = y * y
    return 2 * y2 / (b + (b * b + 4 * a * y2).sqrt())


def kosut_margin_interval(rates, fidelity, threshold, uncertainty="constant"):
    """Rational enclosure (lo, hi) of M^K; hi is None if unbounded."""
    if uncertainty == "constant":
        w_avg, w_dev = rates["w_avg"], rates["w_dev"]
    else:
        w_avg, w_dev = rates["w_avg_traj"], rates["w_dev_traj"]
    w_unc = rates["w_unc"]
    f_lo, f_hi = fidelity
    b_lo = Fraction(0)
    if f_lo > 0:
        b_lo = max(Fraction(0), xc.lower(_budget(f_lo, threshold)))
    b_hi = max(Fraction(0), xc.upper(_budget(f_hi, threshold)))
    v_lo = _kosut_value(b_lo, rates["T"], w_unc[1], w_avg[1], w_dev[1])
    v_hi = _kosut_value(b_hi, rates["T"], w_unc[0], w_avg[0], w_dev[0])
    m_lo = Fraction(0) if v_lo is None else max(Fraction(0), xc.lower(v_lo))
    m_hi = None if v_hi is None else xc.upper(v_hi)
    return m_lo, m_hi


def berberich_margin_interval(rates, fidelity, threshold, tau, dt, uncertainty):
    """Rational enclosure (lo, hi) of M^B and the principal-log check.

    X(m) = a m^2 + b m, a_depth = tau (tau - 1)/2 (dt w_max)^2.
    'independent': a = a_depth, b = tau dt w_mean. 'systematic':
    a = a_depth + dt^2 sum_k w_k^2 / 2, b = T w_avg.
    m = 2 s_T / (b + sqrt(b^2 + 4 a s_T)), s_T = sin(arccos F_T - arccos F_0).
    Returns (lo, hi, log_ok); log_ok True when hi dt w_max < pi is proved.
    """
    dt = Fraction(dt)
    f_lo, f_hi = fidelity

    def value(budget, w_max, w_mean, w_sq, w_avg):
        if budget <= 0:
            return arb(0)
        s = ball(budget).sin()
        db = ball(dt)
        a = ball(Fraction(tau * (tau - 1), 2)) * (db * ball(w_max)) ** 2
        if uncertainty == "independent":
            b = tau * db * ball(w_mean)
        else:
            a = a + db * db * ball(w_sq) / 2
            b = ball(tau * dt) * ball(w_avg)
        return 2 * s / (b + (b * b + 4 * a * s).sqrt())

    b_lo = Fraction(0)
    if f_lo > 0:
        b_lo = max(Fraction(0), xc.lower(_budget(f_lo, threshold)))
    b_hi = max(Fraction(0), xc.upper(_budget(f_hi, threshold)))
    w_max, w_mean = rates["w_max"], rates["w_mean"]
    w_sq, w_avg = rates["w_sq_sum"], rates["w_avg"]
    m_lo = max(
        Fraction(0), xc.lower(value(b_lo, w_max[1], w_mean[1], w_sq[1], w_avg[1]))
    )
    m_hi = xc.upper(value(b_hi, w_max[0], w_mean[0], w_sq[0], w_avg[0]))
    log_ok = xc.upper(ball(m_hi) * ball(dt) * ball(w_max[1])) < xc.lower(arb.pi())
    return m_lo, m_hi, log_ok


# ---------------------------------------------------------------------------
# Kosut rows per controller and structure
# ---------------------------------------------------------------------------


def _float_budget_y(fidelity):
    """Floating T Omega_bnd threshold for a fidelity enclosure (selection only)."""
    f = float((fidelity[0] + fidelity[1]) / 2)
    eps = min(1.0, max(0.0, 1.0 - f))
    return kol.threshold_time_bandwidth(float(THRESHOLD), eps, "angular")


def kosut_row(target, hams, structs, dt, *, rel_tol, precision=None):
    """Enclosures of the Kosut measures and margins for one structure.

    Each margin (constant and trajectory class, average and worst-case
    nominal) uses its own scalar shift, chosen on the floating shift model
    as in qrobustness.kosut.shifted_rates (never worse than the raw
    structure or mid-spectrum centring) and read exactly; klr_shift* and
    klr_family* are recorded. The w columns are constant-class (wunc,
    wavg, wdev) and trajectory-class (wunctv, wavgtraj*, wdevtraj),
    average nominal.
    """
    with ctx.workprec(precision or xc.PRECISION):
        fams, models, extras = kosut_families(hams, structs, dt, rel_tol=rel_tol)
        u = fams["const"]["U"]
        f_avg = xc.amplitude_interval(target, u)
        wc = xc.worst_case_interval(target, u, f_avg[1])
        f_wc = (wc.lower, wc.upper)
        row = {"F_lo": lo(f_avg[0]), "F_hi": hi(f_avg[1])}
        row["Fwc_lo"] = lo(f_wc[0])
        row["Fwc_hi"] = hi(f_wc[1])
        chosen = {}
        for tag, fid in (("", f_avg), ("wc", f_wc)):
            y = _float_budget_y(fid)
            for cls, name, suffix in (
                ("constant", "KM", ""),
                ("trajectory", "KMtv", "_tv"),
            ):
                fam, d = choose_family_shift(models, extras, y, cls)
                rates = rates_at(fams[fam], d)
                chosen[(cls, tag)] = rates
                m_lo, m_hi = kosut_margin_interval(rates, fid, THRESHOLD, cls)
                row[f"{name}{tag}_lo"] = lo(m_lo)
                row[f"{name}{tag}_hi"] = hi(m_hi)
                key = suffix + ("_wc" if tag else "")
                row[f"klr_shift{key}"] = repr(float(d))
                row[f"klr_family{key}"] = fam
        r_c, r_t = chosen[("constant", "")], chosen[("trajectory", "")]
        for key, rates in (("w_unc", r_c), ("w_avg", r_c), ("w_dev", r_c)):
            name = key.replace("_", "")
            row[f"{name}_lo"] = lo(rates[key][0])
            row[f"{name}_hi"] = hi(rates[key][1])
        row["wunctv_lo"] = lo(r_t["w_unc"][0])
        row["wunctv_hi"] = hi(r_t["w_unc"][1])
        for key in ("w_avg_traj", "w_dev_traj"):
            name = key.replace("_", "")
            row[f"{name}_lo"] = lo(r_t[key][0])
            row[f"{name}_hi"] = hi(r_t[key][1])
        # The trajectory bounds behind w_avg_traj, at the trajectory shift.
        for key, name in (
            ("w_mean", "wavgtrajtri"),
            ("w_avg_traj_gram", "wavgtrajgram"),
            ("w_avg_traj_dual", "wavgtrajdual"),
        ):
            pair = r_t[key]
            row[f"{name}_lo"] = "" if pair is None else lo(pair[0])
            row[f"{name}_hi"] = "" if pair is None else hi(pair[1])
        row["wavgtrajdualgrid_lo"] = lo(r_t["w_avg_traj_dual_grid"])
        row["wdev_points"] = r_c["points"]
        row["wdev_corr"] = hi(r_c["corr"])
    info = {"fams": fams, "models": models, "extras": extras, "f_avg": f_avg}
    return row, info, f_avg


def berberich_row(info, tau, dt):
    """Enclosed Berberich margins at their best shifts (berberich.best_shift_margin).

    'independent' at the mid-spectrum centring (it minimises every w_k).
    'systematic' at the floating maximiser of its margin over each family.
    """
    fams, models, extras, f_avg = (
        info["fams"],
        info["models"],
        info["extras"],
        info["f_avg"],
    )
    row = {}
    if "mid" in fams:
        r_ind = rates_at(fams["mid"], Fraction(0))
    else:
        r_ind = rates_at(fams["const"], Fraction(extras["const"][0]))
    f = float((f_avg[0] + f_avg[1]) / 2)
    budget = float(np.arccos(float(THRESHOLD))) - float(np.arccos(min(1.0, f)))
    best = None
    for name, model in models.items():
        lo_d, hi_d = model.interval()
        d, m = kol.maximise_scalar(
            lambda x, model=model: bbl.systematic_margin_value(
                model, x, budget, tau, float(dt)
            ),
            lo_d,
            hi_d,
            extra=(0.0,) + tuple(extras[name]),
        )
        if best is None or m > best[2]:
            best = (name, d, m)
    r_sys = rates_at(fams[best[0]], Fraction(best[1]))
    for cls, key, rates in (
        ("independent", "MB_ind", r_ind),
        ("systematic", "MB_sys", r_sys),
    ):
        m_lo, m_hi, ok = berberich_margin_interval(
            rates, f_avg, THRESHOLD, tau, dt, cls
        )
        row[f"{key}_lo"] = lo(m_lo)
        row[f"{key}_hi"] = hi(m_hi)
        row[f"{key}_log_ok"] = int(ok)
    row["mb_shift_sys"] = repr(float(best[1]))
    row["mb_family_sys"] = best[0]
    return row


# ---------------------------------------------------------------------------
# Survey tasks
# ---------------------------------------------------------------------------

REL = {"value": REL_TOL}


def _rel():
    return REL["value"]


def task_kosut_cnot(index):
    h0, x1, x2, cnot = cs.cnot_model()
    c = cs.read_cnot_controllers()[index]
    target = xc.Target(cnot)
    u1 = [ball(v) for v in c["u"][0]]
    u2 = [ball(v) for v in c["u"][1]]
    hams = [h0 + a * x1 + b * x2 for a, b in zip(u1, u2, strict=True)]
    rows = []
    for name, structs in (
        ("H0", [h0] * 20),
        ("X1", [a * x1 for a in u1]),
        ("X2", [b * x2 for b in u2]),
    ):
        t = time.time()
        row = {"controller": index + 1, "seed": c["seed"], "structure": name}
        row.update(kosut_row(target, hams, structs, Fraction(1, 5), rel_tol=_rel())[0])
        row["seconds"] = f"{time.time() - t:.1f}"
        rows.append(row)
    return rows


def task_kosut_threeq(index):
    """Kosut measures and both Berberich margins for H0, H1, H2."""
    h, stored, ctrls = cs.threeq_model()
    c = ctrls[index]
    precision = xc.precision_for(8, c["tau"])
    rows = []
    with ctx.workprec(precision):
        target = xc.Target(stored)
        hams, structs = cs._threeq_hams(h, c)
        for j, name in enumerate(("H0", "H1", "H2")):
            t = time.time()
            row = {"controller": index + 1, "structure": name}
            data, info, _ = kosut_row(
                target, hams, structs[j], c["dt"], rel_tol=_rel(), precision=precision
            )
            row.update(data)
            row.update(berberich_row(info, c["tau"], c["dt"]))
            row["seconds"] = f"{time.time() - t:.1f}"
            rows.append(row)
    return rows


def task_kosut_threeq_float(index):
    """Floating Kosut references (kosut.shifted_rates) for H0, H1, H2."""
    from qrobustness.core import gate_fidelity, propagator

    h, stored, ctrls = cs.threeq_model()
    c = ctrls[index]
    hams, structs = cs._threeq_hams(h, c)
    hf = [xc.midpoint(m) for m in hams]
    dt = float(c["dt"])
    f0 = gate_fidelity(propagator(hf, dt), xc.midpoint(stored))
    out = {}
    for j, name in enumerate(("H0", "H1", "H2")):
        klr = kol.shifted_rates(
            hf, [xc.midpoint(m) for m in structs[j]], dt, 0.999, nominal_error=1.0 - f0
        )
        rc, rt = klr["constant"], klr["trajectory"]
        out[(str(index + 1), name)] = {
            "KM": repr(kol.margin(rc, 0.999, nominal_error=1.0 - f0)),
            "KMtv": repr(
                kol.margin(rt, 0.999, nominal_error=1.0 - f0, uncertainty="trajectory")
            ),
            "wunc": repr(rc.w_unc),
            "wavg": repr(rc.w_avg),
            "wdev": repr(rc.w_dev),
            "wavgtraj": repr(rt.w_avg_traj),
            "wavgtrajtri": repr(rt.w_avg_traj_tri),
            "wavgtrajgram": repr(rt.w_avg_traj_gram),
        }
    return out


def task_kosut_scaling(item):
    index, name = item
    precision = cs.SCALING_PRECISION
    with ctx.workprec(precision):
        h0, xs, stored = cs.scaling_model()
        c = cs.read_scaling_controllers()[index]
        target = xc.Target(stored)
        us = [[ball(v) for v in row] for row in c["u"]]
        hams = []
        for k in range(96):
            hk = h0
            for j in range(4):
                hk = hk + us[j][k] * xs[j]
            hams.append(hk)
        if name == "H0":
            structs = [h0] * 96
        else:
            j = int(name[1]) - 1
            structs = [us[j][k] * xs[j] for k in range(96)]
    t = time.time()
    row = {"controller": index + 1, "seed": c["seed"], "structure": name}
    row.update(
        kosut_row(
            target, hams, structs, Fraction(1, 4), rel_tol=_rel(), precision=precision
        )[0]
    )
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


def task_kosut_duration(item):
    tf, tau, seed, u = item
    precision = xc.precision_for(4, tau)
    with ctx.workprec(precision):
        h0, x1, x2, cnot = cs.cnot_model()
        target = xc.Target(cnot)
        u1 = [ball(Fraction(v)) for v in u[0]]
        u2 = [ball(Fraction(v)) for v in u[1]]
        hams = [h0 + a * x1 + b * x2 for a, b in zip(u1, u2, strict=True)]
    t = time.time()
    row = {"tf": f"{tf:g}", "tau": tau, "seed": seed, "structure": "X1"}
    row.update(
        kosut_row(
            target,
            hams,
            [a * x1 for a in u1],
            Fraction(tf) / tau,
            rel_tol=_rel(),
            precision=precision,
        )[0]
    )
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


def task_kosut_singlequbit(index):
    pi = arb.pi()
    x = acb_mat(cs.PAULI["X"])
    z = acb_mat(cs.PAULI["Z"])
    h = (pi / 2) * x
    target = xc.Target(acb_mat([[0, -1j], [-1j, 0]]))
    name, structure = (("amplitude", h), ("detuning", z / 2))[index]
    t = time.time()
    row = {"structure": name}
    row.update(
        kosut_row(target, [h] * 8, [structure] * 8, Fraction(1, 8), rel_tol=_rel())[0]
    )
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------


def classify(value, low, high):
    if low is not None and value < low:
        return "below"
    if high is not None and value > high:
        return "above"
    return "inside"


def compare(pairs):
    """``pairs``: (label, float value, lo, hi, key); counts and disagreements."""
    summary, disagreements = {}, []
    for label, value, low, high, key in pairs:
        if value is None or not np.isfinite(value):
            continue
        q = Fraction(value)
        where = classify(q, low, high)
        s = summary.setdefault(
            label, {"n": 0, "inside": 0, "below": 0, "above": 0, "ratios": []}
        )
        s["n"] += 1
        s[where] += 1
        if low is not None and low > 0:
            s["ratios"].append(float(q / low))
        if where != "inside":
            ref = low if where == "below" else high
            disagreements.append(
                {
                    "quantity": label,
                    "key": key,
                    "float": repr(value),
                    "lo": None if low is None else float(low),
                    "hi": None if high is None else float(high),
                    "side": where,
                    "rel": float((q - ref) / q) if q else None,
                }
            )
    for s in summary.values():
        r = np.array(s.pop("ratios"))
        if r.size:
            s["float_over_lo_median"] = float(np.median(r))
            s["float_over_lo_min"] = float(r.min())
            s["float_over_lo_max"] = float(r.max())
    return {"summary": summary, "disagreements": disagreements}


def stats(values):
    v = np.array([float(x) for x in values if x is not None])
    if not v.size:
        return None
    return {
        "n": int(v.size),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def ratio_pair(num_lo, num_hi, den_lo, den_hi):
    """Enclosure of num/den from enclosures of a positive numerator and denominator."""
    if num_lo is None or den_hi is None or den_hi <= 0:
        return None, None
    r_lo = num_lo / den_hi
    r_hi = None if (num_hi is None or not den_lo) else num_hi / den_lo
    return r_lo, r_hi


def enclosed_ratios(rows, margins, key_of, specs):
    """Ratios of enclosed margins to enclosed comparison margins.

    ``margins``: {key: margin row}; ``specs``: (name, margin column,
    comparison column). For each spec the certified-ratio enclosure
    M_lo / M^K (M_lo a certified lower bound, M^K in [lo, hi]) gives
    [M_lo / M^K_hi, M_lo / M^K_lo]; the true-margin ratio adds M_hi / M^K_lo.
    """
    out = {}
    for row in rows:
        m = margins.get(key_of(row))
        if m is None:
            continue
        for name, mcol, kcol in specs:
            k_lo, k_hi = _f(row[f"{kcol}_lo"]), _f(row[f"{kcol}_hi"])
            m_lo, m_hi = _f(m[f"{mcol}_lo"]), _f(m.get(f"{mcol}_hi"))
            c_lo, c_hi = ratio_pair(m_lo, m_lo, k_lo, k_hi)
            t_lo, t_hi = ratio_pair(m_lo, m_hi, k_lo, k_hi)
            row[f"{name}_lo"] = lo(c_lo)
            row[f"{name}_hi"] = hi(c_hi)
            row[f"{name}_true_hi"] = hi(t_hi)
            s = out.setdefault(name, {"lo": [], "hi": [], "gt1": 0, "lt1": 0, "n": 0})
            s["n"] += 1
            s["lo"].append(c_lo)
            s["hi"].append(c_hi)
            if c_lo is not None and c_lo > 1:
                s["gt1"] += 1
            if c_hi is not None and c_hi < 1:
                s["lt1"] += 1
    return {
        name: {
            "n": s["n"],
            "certified_ratio_lo": stats(s["lo"]),
            "certified_ratio_hi": stats(s["hi"]),
            "proved_above_1": s["gt1"],
            "proved_below_1": s["lt1"],
        }
        for name, s in out.items()
    }


def by_group(rows, group, columns):
    """Per-group median and range of the lower ends of ratio columns."""
    out = {}
    for g in sorted({r[group] for r in rows}):
        sel = [r for r in rows if r[group] == g]
        out[g] = {c: stats([_f(r[f"{c}_lo"]) for r in sel]) for c in columns}
    return out


def kosut_float_pairs(rows, floats, key_of, cols):
    """Floating M^K values against their enclosures (closed formulas: inside)."""
    pairs = []
    for r in rows:
        f = floats.get(key_of(r))
        if f is None:
            continue
        for label, fcol, ecol in cols(r):
            if fcol in f and f[fcol] not in ("", "nan"):
                pairs.append(
                    (
                        label,
                        float(f[fcol]),
                        _f(r[f"{ecol}_lo"]),
                        _f(r[f"{ecol}_hi"]),
                        key_of(r),
                    )
                )
    return pairs


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def write_csv(path, rows):
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="ascii") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}", flush=True)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="ascii")
    print(f"Wrote {path}", flush=True)


def run(pool, fn, items):
    rows = []
    for part in pool.imap(fn, items):
        rows.extend(part)
        last = part[-1]
        ident = {
            k: last[k]
            for k in ("controller", "n", "tf", "seed", "structure", "case")
            if k in last
        }
        print(f"  {fn.__name__}: {ident} ({last.get('seconds', '')} s)", flush=True)
    for row in rows:
        row.pop("seconds", None)
    return rows


# ---------------------------------------------------------------------------
# Kosut and Berberich surveys
# ---------------------------------------------------------------------------

KOSUT_SPECS = (
    ("M_over_KM", "M", "KM"),
    ("rfs_over_KMtv", "rfs", "KMtv"),
    ("Mwc_over_KMwc", "Mwc", "KMwc"),
    ("rfswc_over_KMtvwc", "rfswc", "KMtvwc"),
    ("Mwc_over_KM", "Mwc", "KM"),
)


def _kosut_check(rows, margins, key_of, floats, float_cols, group):
    check = compare(kosut_float_pairs(rows, floats, key_of, float_cols))
    check["enclosed_ratios"] = enclosed_ratios(rows, margins, key_of, KOSUT_SPECS)
    check["by_" + group] = by_group(rows, group, [s[0] for s in KOSUT_SPECS])
    check["wdev_relative_correction"] = stats(
        [_f(r["wdev_corr"]) / _f(r["wdev_lo"]) for r in rows if _f(r["wdev_lo"])]
    )
    check["KMwc_over_KM"] = stats(
        [_f(r["KMwc_lo"]) / _f(r["KM_hi"]) for r in rows if _f(r["KM_hi"])]
    )
    return check


def survey_kosut_cnot(pool, limit):
    n = len(cs.read_cnot_controllers())
    n = min(n, limit) if limit else n
    out = RES / "cnot-enclosed"
    rows = run(pool, task_kosut_cnot, range(n))
    margins = {
        (r["controller"], r["structure"]): r
        for r in cs.read_rows(out / "cnot_margins_0.999.csv")
    }
    floats = {
        (r["controller"], s): r
        for r in cs.read_rows(RES / "cnot-python/cnot_margins_0.999.csv")
        for s in ("H0", "X1", "X2")
    }

    def key_of(r):
        return (str(r["controller"]), r["structure"])

    def cols(r):
        s = r["structure"]
        return [(f"KM_{s}", f"KM_{s}", "KM"), (f"KMtv_{s}", f"KMtv_{s}", "KMtv")]

    check = _kosut_check(rows, margins, key_of, floats, cols, "structure")
    write_csv(out / "kosut_cnot_0.999.csv", rows)
    write_json(out / "check_kosut_cnot_0.999.json", check)


def survey_kosut_threeq(pool, limit):
    _, _, ctrls = cs.threeq_model()
    n = min(len(ctrls), limit) if limit else len(ctrls)
    out = RES / "multiparameter-margin-enclosed"
    rows = run(pool, task_kosut_threeq, range(n))
    ray = {"H0": "e0", "H1": "e1", "H2": "e2"}
    margins = {
        (r["controller"], s): r
        for r in cs.read_rows(out / "rays_0.999.csv")
        for s, e in ray.items()
        if r["ray"] == e
    }
    # Floating references: M^B from the Berberich file; the Kosut values at
    # the margin-maximising shift from kosut.shifted_rates (the QRM
    # kosut_comparison files keep the raw structure).
    tb = RES / "time-bandwidth-bound-python"
    floats = {
        (r["controller"], r["structure"]): dict(r)
        for r in cs.read_rows(tb / "berberich_comparison_0.999.csv")
    }
    for part in pool.imap(task_kosut_threeq_float, range(n)):
        for key, values in part.items():
            floats.setdefault(key, {}).update(values)

    def key_of(r):
        return (str(r["controller"]), r["structure"])

    def cols(r):
        return [
            ("KM", "KM", "KM"),
            ("KMtv", "KMtv", "KMtv"),
            ("w_unc", "wunc", "wunc"),
            ("w_avg", "wavg", "wavg"),
            ("w_dev", "wdev", "wdev"),
            ("w_avg_traj", "wavgtraj", "wavgtraj"),
            ("w_avg_traj_tri", "wavgtrajtri", "wavgtrajtri"),
            ("w_avg_traj_gram", "wavgtrajgram", "wavgtrajgram"),
            ("MB_ind", "MB_ind", "MB_ind"),
            ("MB_sys", "MB_sys", "MB_sys"),
        ]

    check = _kosut_check(rows, margins, key_of, floats, cols, "structure")
    # Berberich: r_FS / M^B_ind and M^K_tv / M^B_ind (both enclosed).
    rb, kb = [], []
    for r in rows:
        m = margins.get(key_of(r))
        mb_lo, mb_hi = _f(r["MB_ind_lo"]), _f(r["MB_ind_hi"])
        if m is not None:
            c_lo, c_hi = ratio_pair(_f(m["rfs_lo"]), _f(m["rfs_lo"]), mb_lo, mb_hi)
            r["rfs_over_MBind_lo"], r["rfs_over_MBind_hi"] = lo(c_lo), hi(c_hi)
            rb.append((c_lo, c_hi))
        k_lo, k_hi = ratio_pair(_f(r["KMtv_lo"]), _f(r["KMtv_hi"]), mb_lo, mb_hi)
        r["KMtv_over_MBind_lo"], r["KMtv_over_MBind_hi"] = lo(k_lo), hi(k_hi)
        kb.append((k_lo, k_hi))
    check["berberich"] = {
        "log_condition_proved": sum(
            int(r["MB_ind_log_ok"]) and int(r["MB_sys_log_ok"]) for r in rows
        ),
        "n": len(rows),
        "rfs_over_MBind_lo": stats([a for a, _ in rb]),
        "rfs_over_MBind_hi": stats([b for _, b in rb]),
        "KMtv_over_MBind_lo": stats([a for a, _ in kb]),
        "KMtv_over_MBind_hi": stats([b for _, b in kb]),
    }
    write_csv(out / "kosut_threeq_0.999.csv", rows)
    write_json(out / "check_kosut_threeq_0.999.json", check)


def survey_kosut_scaling(pool, limit):
    n = len(cs.read_scaling_controllers())
    n = min(n, limit) if limit else n
    out = RES / "scaling-enclosed"
    items = [(i, s) for i in range(n) for s in cs.SCALING_STRUCTURES]
    rows = run(pool, task_kosut_scaling, items)
    margins = {
        (r["controller"], r["structure"]): r
        for r in cs.read_rows(out / "scaling4q_margins_0.999.csv")
    }
    floats = {
        (r["controller"], s): r
        for r in cs.read_rows(RES / "scaling-python/scaling4q_margins_0.999.csv")
        for s in cs.SCALING_STRUCTURES
    }

    def key_of(r):
        return (str(r["controller"]), r["structure"])

    def cols(r):
        s = r["structure"]
        return [(f"KM_{s}", f"KM_{s}", "KM"), (f"KMtv_{s}", f"KMtv_{s}", "KMtv")]

    check = _kosut_check(rows, margins, key_of, floats, cols, "structure")
    write_csv(out / "kosut_scaling4q_0.999.csv", rows)
    write_json(out / "check_kosut_scaling4q_0.999.json", check)


def survey_kosut_duration(pool, limit):
    stored = cs.read_rows(RES / "cnot-python/duration_sweep_0.999.csv")
    fids = {(float(r["tf"]), int(r["seed"])): float(r["fid"]) for r in stored}
    items = []
    for c in json.loads(cs.DURATION_CONTROLLERS.read_text()):
        key = (float(c["tf"]), int(c["seed"]))
        if fids.get(key) == float.fromhex(c["fid"]):
            u = [[float.fromhex(v) for v in row] for row in c["u"]]
            items.append((key[0], int(c["tau"]), key[1], u))
    if limit:
        items = items[:limit]
    out = RES / "cnot-enclosed"
    rows = run(pool, task_kosut_duration, items)
    margins = {
        (r["tf"], r["seed"]): r for r in cs.read_rows(out / "duration_sweep_0.999.csv")
    }
    floats = {(f"{float(r['tf']):g}", r["seed"]): r for r in stored}

    def key_of(r):
        return (str(r["tf"]), str(r["seed"]))

    def cols(r):
        return [("KM", "KM", "KM"), ("KMtv", "KMtv", "KMtv")]

    check = _kosut_check(rows, margins, key_of, floats, cols, "tf")
    write_csv(out / "kosut_duration_0.999.csv", rows)
    write_json(out / "check_kosut_duration_0.999.json", check)


def survey_kosut_singlequbit(pool, limit):
    out = RES / "single-qubit-enclosed"
    rows = run(pool, task_kosut_singlequbit, range(2))
    margins = {r["structure"]: r for r in cs.read_rows(out / "single_qubit_0.999.csv")}
    floats = {
        r["structure"]: r
        for r in cs.read_rows(RES / "single-qubit-python/single_qubit_0.999.csv")
    }

    def key_of(r):
        return r["structure"]

    def cols(r):
        return [
            ("KM", "KM", "KM"),
            ("KM_tv", "KM_tv", "KMtv"),
            ("w_avg_traj_dual", "wavgtraj_dual", "wavgtrajdual"),
        ]

    check = _kosut_check(rows, margins, key_of, floats, cols, "structure")
    write_csv(out / "kosut_single_qubit_0.999.csv", rows)
    write_json(out / "check_kosut_single_qubit_0.999.json", check)


KOSUT_SURVEYS = {
    "cnot": survey_kosut_cnot,
    "threeq": survey_kosut_threeq,
    "scaling": survey_kosut_scaling,
    "duration": survey_kosut_duration,
    "singlequbit": survey_kosut_singlequbit,
}


# ---------------------------------------------------------------------------
# TFIM ground-state preparation
# ---------------------------------------------------------------------------

TFIM_SITES = (2, 3, 4)
TFIM_FIELDS = (Fraction(1), Fraction(1, 2), Fraction(1, 4))
#: Ray cap for the relative field error.
TFIM_CAP = Fraction(4)


def tfim_model(sites, field):
    """H0 = -sum Z_i Z_{i+1} - h0 sum X_i and dH = -h0 sum X_i (exact)."""
    dim = 2**sites
    zz = acb_mat(dim, dim)
    for i in range(sites - 1):
        zz += cs.local("Z", i, sites) * cs.local("Z", i + 1, sites)
    xs = acb_mat(dim, dim)
    for i in range(sites):
        xs += cs.local("X", i, sites)
    dh = -ball(field) * xs
    return -zz + dh, dh


def tfim_parity(sites):
    """Parity P = prod_i X_i (exact): |b> -> |b xor 1...1>."""
    p = cs.local("X", 0, sites)
    for i in range(1, sites):
        p = p * cs.local("X", i, sites)
    return p


def _is_zero(m):
    return all(v.is_zero() for v in m.entries())


def parity_sector(sites, parity, ops):
    """Exact restrictions of ``ops`` to the parity sector P = ``parity``.

    Columns e_b + parity e_{b xor 1...1}, b < 2^(sites - 1), are orthogonal
    with squared norm 2 and span the parity eigenspace (P involution with
    zero trace, so each eigenspace has dimension 2^(sites - 1)); with
    W = B / sqrt(2), W' A W = B' A B / 2 is exact. Checked: P B = parity B,
    B' B = 2 I, and each operator commutes with P (sector invariant).
    """
    dim, half = 2**sites, 2 ** (sites - 1)
    b = acb_mat(dim, half)
    for j in range(half):
        b[j, j] = 1
        b[dim - 1 - j, j] = parity
    p = tfim_parity(sites)
    if not _is_zero(p * b - parity * b):
        raise ArithmeticError("sector basis is not in the parity eigenspace")
    if not _is_zero(xc.adjoint(b) * b - 2 * xc.identity(half)):
        raise ArithmeticError("sector basis is not orthogonal")
    out = []
    for a in ops:
        if not _is_zero(a * p - p * a):
            raise ArithmeticError("operator does not commute with the parity")
        out.append(xc.adjoint(b) * a * b / 2)
    return out


def _vector(column):
    return acb_mat([[xc.cball(v)] for v in np.asarray(column, dtype=complex)])


def ground_enclosure(h):
    """Enclosures for the ground state of a Hermitian ball matrix H.

    Returns lam0 (lo, hi), lam1_lo (lower bound on the rest of the
    spectrum), lam1_hi (upper bound on the second eigenvalue, or None),
    v (floating candidate, exact acb column) and theta (upper bound on the
    Fubini-Study angle between v and the ground state).

    Gershgorin discs of Q^-1 H Q (Q floating eigenbasis read exactly):
    eigenvalues are real, so each disc gives an interval; the ground disc
    must lie strictly below all others, hence holds exactly one eigenvalue,
    the smallest. Angle: Davis-Kahan, sin theta <= ||H v - rho v|| /
    (||v|| (lam1 - rho)), rho the Rayleigh quotient.
    """
    n = h.nrows()
    hf = xc.midpoint(h)
    hf = 0.5 * (hf + hf.conj().T)
    w, q = eigh(hf)
    qm = xc.exact_matrix(q)
    b = qm.inv() * h * qm
    los, his = [], []
    for i in range(n):
        radius = sum(xc.upper(abs(b[i, j])) for j in range(n) if j != i)
        radius += xc.upper(abs(b[i, i].imag))
        d = b[i, i].real
        los.append(xc.lower(d) - radius)
        his.append(xc.upper(d) + radius)
    rest_lo = min(los[1:])
    if not his[0] < rest_lo:
        raise ArithmeticError("ground-state Gershgorin disc is not isolated")
    lam1_hi = None
    if n > 2 and his[1] < min(los[2:]):
        lam1_hi = his[1]
    elif n == 2:
        lam1_hi = his[1]
    v = _vector(q[:, 0])
    vh = xc.adjoint(v)
    norm2 = (vh * v)[0, 0].real
    hv = h * v
    rho = (vh * hv)[0, 0].real / norm2
    res = hv - rho * v
    res_norm = ((xc.adjoint(res) * res)[0, 0].real).sqrt()
    delta = ball(rest_lo) - rho
    if not xc.lower(delta) > 0:
        raise ArithmeticError("Rayleigh quotient not below the excited spectrum")
    sin_up = xc.upper(res_norm / (norm2.sqrt() * delta))
    theta = xc.upper(ball(min(Fraction(1), sin_up)).asin())
    return {
        "lam0": (los[0], his[0]),
        "lam1_lo": rest_lo,
        "lam1_hi": lam1_hi,
        "v": v,
        "theta": theta,
    }


def fs_angle_interval(u, v):
    """Enclosure (lo, hi) of the Fubini-Study angle between two acb columns."""
    uh = xc.adjoint(u)
    nu2 = (uh * u)[0, 0].real
    ov = (uh * v)[0, 0]
    perp = v - (ov / nu2) * u
    s = ((xc.adjoint(perp) * perp)[0, 0].real).sqrt()
    c = abs(ov) / nu2.sqrt()
    angle = arb.atan2(s, c)
    return max(Fraction(0), xc.lower(angle)), xc.upper(angle)


def sigma_interval(b, v, theta, spread_hi):
    """Enclosure of the standard deviation of B in the state within theta of v.

    sigma(psi) = min_c ||(B - c) psi|| changes by at most
    ||B - c||_2 ||psi - phi|| <= 2 s * 2 sin(theta/2) <= 2 s theta between
    unit vectors at angle theta (phases aligned), s = ||B||_c.
    """
    vh = xc.adjoint(v)
    norm2 = (vh * v)[0, 0].real
    bv = b * v
    mean = (vh * bv)[0, 0].real / norm2
    second = (xc.adjoint(bv) * bv)[0, 0].real / norm2
    var = second - mean * mean
    lo_var = max(Fraction(0), xc.lower(var))
    hi_var = xc.upper(var)
    widen = 2 * spread_hi * theta
    lo_s = max(Fraction(0), xc.lower(ball(lo_var).sqrt()) - widen)
    hi_s = xc.upper(ball(hi_var).sqrt()) + widen
    return lo_s, hi_s


def task_tfim(item):
    """Enclosures of one TFIM row: gap, s, sigma/gap, r_1, r_1^int, M_-+.

    H and dH commute with parity P = prod X_i, so the ground state stays in
    its parity sector along the ray. Gap, s, sigma/gap and the radii are
    those of the exact restriction to that sector (enclosed ground energy
    below the other's); global gap and s are reported too. Continuation
    (M_-+) keeps the global gap and s, which are smaller and so also valid.
    """
    sites, field = item
    t = time.time()
    h0, dh = tfim_model(sites, field)
    spread = xc.half_spread_interval(dh)
    if not spread[0] <= sites * field <= spread[1]:
        raise ArithmeticError("half-spread enclosure misses L h0")
    sg_lo, sg_hi = spread
    g0 = ground_enclosure(h0)
    chi, theta0 = g0["v"], g0["theta"]
    ggap_lo = g0["lam1_lo"] - g0["lam0"][1]
    ggap_hi = None if g0["lam1_hi"] is None else g0["lam1_hi"] - g0["lam0"][0]
    # Parity sectors: the ground state lies in the one with the lower ground
    # energy (enclosures disjoint), and the gap is that sector's.
    sectors = {p: parity_sector(sites, p, (h0, dh)) for p in (1, -1)}
    ground = {p: ground_enclosure(sectors[p][0]) for p in (1, -1)}
    if ground[1]["lam0"][1] < ground[-1]["lam0"][0]:
        parity = 1
    elif ground[-1]["lam0"][1] < ground[1]["lam0"][0]:
        parity = -1
    else:
        raise ArithmeticError("ground-state parity sector not resolved")
    h_sec, dh_sec = sectors[parity]
    gs = ground[parity]
    s_lo, s_hi = xc.half_spread_interval(dh_sec)
    # Sector spectrum of sum X_i: L - 2k, k = 0..L with (-1)^k = parity.
    ks = [k for k in range(sites + 1) if (-1) ** k == parity]
    if not s_lo <= field * (max(ks) - min(ks)) <= s_hi or s_lo > sg_hi:
        raise ArithmeticError("sector half-spread enclosure misses its value")
    gap_lo = gs["lam1_lo"] - gs["lam0"][1]
    gap_hi = None if gs["lam1_hi"] is None else gs["lam1_hi"] - gs["lam0"][0]
    sig_lo, sig_hi = sigma_interval(dh_sec, gs["v"], gs["theta"], s_hi)
    beta = ball(THRESHOLD).acos()
    row = {
        "L": sites,
        "h0": f"{float(field):g}",
        "parity": parity,
        "theta_chi_hi": hi(theta0),
        "gap_lo": lo(gap_lo),
        "gap_hi": hi(gap_hi),
        "gap_global_lo": lo(ggap_lo),
        "gap_global_hi": hi(ggap_hi),
        "s_lo": lo(s_lo),
        "s_hi": hi(s_hi),
        "s_global_lo": lo(sg_lo),
        "s_global_hi": hi(sg_hi),
        "sigma_over_gap_lo": lo(xc.lower(ball(sig_lo) / ball(gap_hi)))
        if gap_hi
        else "0",
        "sigma_over_gap_hi": hi(xc.upper(ball(sig_hi) / ball(gap_lo))),
        "s_over_gap_hi": hi(xc.upper(ball(s_hi) / ball(gap_lo))),
    }

    def r_one(g, s):
        return ball(g) * beta / (ball(s) * (1 + 2 * beta))

    def r_int(g, s):
        return ball(g) * (1 - (-2 * beta).exp()) / (2 * ball(s))

    row["r_one_step_lo"] = lo(xc.lower(r_one(gap_lo, s_hi)))
    row["r_one_step_hi"] = hi(None if gap_hi is None else xc.upper(r_one(gap_hi, s_lo)))
    row["r_integrated_lo"] = lo(xc.lower(r_int(gap_lo, s_hi)))
    row["r_integrated_hi"] = hi(
        None if gap_hi is None else xc.upper(r_int(gap_hi, s_lo))
    )

    state = {}

    def evaluate(mu):
        mu = Fraction(mu)
        if mu == 0:
            state["gap"] = ggap_lo
            return Fraction(1), Fraction(1)
        g = ground_enclosure(h0 + ball(mu) * dh)
        state["gap"] = g["lam1_lo"] - g["lam0"][1]
        a_lo, a_hi = fs_angle_interval(chi, g["v"])
        spread_angle = theta0 + g["theta"]
        lo_angle = max(Fraction(0), a_lo - spread_angle)
        hi_angle = a_hi + spread_angle
        f_lo = Fraction(0)
        if hi_angle < xc.lower(arb.pi()) / 2:
            f_lo = max(Fraction(0), xc.lower(ball(hi_angle).cos()))
        f_hi = min(Fraction(1), xc.upper(ball(lo_angle).cos()))
        return f_lo, f_hi

    def radius(f_lo):
        gap = state["gap"]
        if f_lo <= THRESHOLD or gap <= 0:
            return Fraction(0)
        budget = xc.angular_budget(f_lo, THRESHOLD)
        r = ball(gap) * budget / (ball(sg_hi) * (1 + 2 * budget))
        return max(Fraction(0), xc.floor_grid(xc.lower(r)))

    for sign, name in ((-1, "minus"), (1, "plus")):
        res = xc.continue_ray(
            lambda m, sign=sign: evaluate(sign * m), radius, THRESHOLD, cap=TFIM_CAP
        )
        row[f"M_{name}_lo"] = lo(res.lower)
        row[f"M_{name}_hi"] = hi(res.upper)
        row[f"M_{name}_status"] = res.status
        row[f"M_{name}_n"] = res.enclosures
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


def survey_tfim(pool, limit):
    items = [(n, h) for n in TFIM_SITES for h in TFIM_FIELDS]
    out = RES / "state-examples-enclosed"
    rows = run(pool, task_tfim, items)
    fl = {
        (r["L"], f"{float(r['h0']):g}"): r
        for r in cs.read_rows(RES / "state-examples-python/tfim_preparation_0.999.csv")
    }
    pairs = []
    for r in rows:
        f = fl[(str(r["L"]), r["h0"])]
        key = f"L={r['L']}/h0={r['h0']}"

        def add(label, value, col, upper_only=False, r=r, key=key):
            low = None if upper_only else _f(r[f"{col}_lo"])
            pairs.append((label, float(value), low, _f(r[f"{col}_hi"]), key))

        if int(f["parity"]) != r["parity"]:
            raise ArithmeticError(f"{key}: floating and enclosed parity differ")
        add("gap", f["gap"], "gap")
        add("gap_global", f["gap_global"], "gap_global")
        add("spread", f["spread"], "s")
        add("spread_global", f["spread_global"], "s_global")
        add("C_prep_sigma", f["C_prep_sigma"], "sigma_over_gap")
        add("C_prep_spread", f["C_prep_spread"], "s_over_gap", upper_only=True)
        add("r_one_step", f["r_one_step"], "r_one_step")
        add("r_integrated", f["r_integrated"], "r_integrated")
        for name in ("minus", "plus"):
            add(f"M_{name}", f[f"M_{name}"], f"M_{name}")
            add(f"crossing_lo_{name}", f[f"crossing_lo_{name}"], f"M_{name}")
            pairs.append(
                (
                    f"crossing_hi_{name}_vs_M_lo",
                    float(f[f"crossing_hi_{name}"]),
                    _f(r[f"M_{name}_lo"]),
                    None,
                    key,
                )
            )
    check = compare(pairs)
    check["evaluations"] = {
        f"L={r['L']}/h0={r['h0']}": {
            "enclosed_minus": r["M_minus_n"],
            "enclosed_plus": r["M_plus_n"],
            "float_minus": int(fl[(str(r["L"]), r["h0"])]["evals_minus"]),
            "float_plus": int(fl[(str(r["L"]), r["h0"])]["evals_plus"]),
        }
        for r in rows
    }
    # Sector radii against the continued margin: lower <= M < upper, so a
    # certified radius must stay below upper (ratio > 1); lower / radius is
    # the reach of the one-step certificate.
    reach = {}
    for col in ("r_one_step", "r_integrated"):
        for name in ("minus", "plus"):
            below = [float(_f(r[f"M_{name}_lo"]) / _f(r[f"{col}_hi"])) for r in rows]
            above = [
                float(_f(r[f"M_{name}_hi"]) / _f(r[f"{col}_hi"]))
                for r in rows
                if r[f"M_{name}_hi"]
            ]
            reach[f"M_{name}_lo_over_{col}_hi"] = stats(below)
            reach[f"M_{name}_hi_over_{col}_hi"] = stats(above)
            if above and min(above) <= 1:
                raise ArithmeticError(f"{col} reaches an enclosed unsafe point")
    check["radius_vs_margin"] = reach
    write_csv(out / "tfim_preparation_0.999.csv", rows)
    write_json(out / "check_tfim_preparation_0.999.json", check)


# ---------------------------------------------------------------------------
# Open-system worst case: half diamond distance to the target
# ---------------------------------------------------------------------------

#: Ray cap for the worst-case rate margins (as the process-fidelity survey).
RATE_CAP = Fraction(1, 10)
#: Subgradient iterations of the floating Watrous candidate.
SDP_ITERS = 400


def choi(s):
    """Choi matrix (output kron input) of a column-stacking superoperator.

    Exact reindexing as qrobustness.lindblad.choi_matrix:
    J[a2 N + b2, a1 N + b1] = S[a1 N + a2, b1 N + b2].
    """
    d = s.nrows()
    n = math.isqrt(d)
    out = acb_mat(d, d)
    for a1 in range(n):
        for a2 in range(n):
            for b1 in range(n):
                for b2 in range(n):
                    out[a2 * n + b2, a1 * n + b1] = s[a1 * n + a2, b1 * n + b2]
    return out


def partial_trace_out(y, n):
    """Tr_out of an acb_mat on output kron input.

    T[j, k] = sum_i Y[i n + j, i n + k].
    """
    out = acb_mat(n, n)
    for j in range(n):
        for k in range(n):
            total = acb(0)
            for i in range(n):
                total += y[i * n + j, i * n + k]
            out[j, k] = total
    return out


def _watrous_candidate(jf, n, iters=SDP_ITERS):
    """Floating feasible-ish point (Y0, Y1) of the Watrous program for Choi J.

    The closed-form start and projected subgradient steps of
    qrobustness.lindblad.diamond_norm_free. Only a candidate: the bound is
    proved by :func:`diamond_upper` in ball arithmetic.
    """
    d = n * n

    def psd_sqrt(a):
        a = (a + a.conj().T) / 2
        w, v = np.linalg.eigh(a)
        return (v * np.sqrt(np.clip(w, 0.0, None))) @ v.conj().T

    def tr_out(y):
        return np.einsum("ijik->jk", y.reshape(n, n, n, n))

    def objective(y0, y1):
        return 0.5 * (
            float(np.linalg.norm(tr_out(y0), 2)) + float(np.linalg.norm(tr_out(y1), 2))
        )

    def subgrad(y):
        t = tr_out(y)
        t = (t + t.conj().T) / 2
        w, v = np.linalg.eigh(t)
        i = int(np.argmax(np.abs(w)))
        lam = abs(w[i])
        sgn = np.sign(w[i]) or 1.0
        sel = np.where(np.abs(np.abs(w) - lam) <= 1e-6 * max(lam, 1.0))[0]
        p = sum(np.outer(v[:, j], v[:, j].conj()) for j in sel) / len(sel)
        return np.kron(np.eye(n), sgn * p)

    def project(y0, y1, rounds=30):
        for _ in range(rounds):
            b = np.block([[y0, -jf], [-jf.conj().T, y1]])
            b = (b + b.conj().T) / 2
            w, v = np.linalg.eigh(b)
            if w.min() >= -1e-14:
                break
            b = (v * np.clip(w, 0.0, None)) @ v.conj().T
            y0, y1 = b[:d, :d], b[d:, d:]
        return y0, y1

    y0 = psd_sqrt(jf @ jf.conj().T)
    y1 = psd_sqrt(jf.conj().T @ jf)
    a = float(np.linalg.norm(tr_out(y0), 2))
    b = float(np.linalg.norm(tr_out(y1), 2))
    scale = np.sqrt(b / a) if a > 0 else 1.0
    y0, y1 = scale * y0, y1 / (scale if scale > 0 else 1.0)
    best = objective(y0, y1)
    step = 0.1 * max(best, 1e-12)
    for _ in range(iters):
        n0, n1 = project(y0 - step * 0.5 * subgrad(y0), y1 - step * 0.5 * subgrad(y1))
        val = objective(n0, n1)
        if val < best - 1e-15:
            y0, y1, best = n0, n1, val
        else:
            step *= 0.7
            if step < 1e-13 * max(best, 1.0):
                break
    y0 = (y0 + y0.conj().T) / 2
    y1 = (y1 + y1.conj().T) / 2
    return y0, y1, best


def min_eigenvalue_lower(b):
    """Rational lower bound on lambda_min of a Hermitian ball matrix B.

    Q floating eigenbasis read exactly, C = Q' B Q, E = Q' Q - I.
    Eigenvalues of C are theta_i lambda_i(B) with theta_i in
    [1 - ||E||_F, 1 + ||E||_F] (Ostrowski). Gershgorin gives mu >= mu_lo
    for C, hence lambda_min(B) >= min(0, mu_lo) / (1 - ||E||_F).
    """
    n = b.nrows()
    bf = xc.midpoint(b)
    bf = 0.5 * (bf + bf.conj().T)
    _, q = eigh(bf)
    qm = xc.exact_matrix(q)
    qh = xc.adjoint(qm)
    c = qh * b * qm
    e_up = xc.frobenius_up(qh * qm - xc.identity(n))
    if not e_up < Fraction(1, 2):
        raise ArithmeticError("eigenbasis too far from orthonormal")
    mu = min(
        xc.lower(c[i, i].real)
        - sum(xc.upper(abs(c[i, j])) for j in range(n) if j != i)
        - xc.upper(abs(c[i, i].imag))
        for i in range(n)
    )
    if mu >= 0:
        return Fraction(0)
    return xc.lower(ball(mu) / (1 - ball(e_up)))


def diamond_upper(j, n, iters=SDP_ITERS):
    """Rational upper bound on ||Delta||_dia from the Choi ball J of Delta.

    Watrous: ||Delta||_dia <= (||Tr_out Y0||_2 + ||Tr_out Y1||_2) / 2 for
    any Y0, Y1 with [[Y0, -J], [-J', Y1]] >= 0. Floating candidate read
    exactly; block least eigenvalue bounded below in ball arithmetic; a
    negative bound -s is repaired by Y + s I, adding s N to the objective.
    Returns (upper, floating objective, shift).
    """
    jf = xc.midpoint(j)
    y0, y1, raw = _watrous_candidate(jf, n, iters)
    d = n * n
    y0m, y1m = xc.exact_matrix(y0), xc.exact_matrix(y1)
    big = acb_mat(2 * d, 2 * d)
    for r in range(d):
        for c in range(d):
            big[r, c] = y0m[r, c]
            big[d + r, d + c] = y1m[r, c]
            big[r, d + c] = -j[r, c]
            big[d + r, c] = -j[c, r].conjugate()
    shift = -min_eigenvalue_lower(big)
    t0 = hermitian_norm_interval(partial_trace_out(y0m, n))[1]
    t1 = hermitian_norm_interval(partial_trace_out(y1m, n))[1]
    value = (ball(t0) + ball(t1)) / 2 + ball(shift) * n
    return xc.upper(value), raw, shift


def trace_norm_lower(a):
    """Rational lower bound on ||A||_1 for a Hermitian ball matrix A.

    ||A||_1 >= |Tr(A S)| / ||S||_2 with S = V sign(Lambda) V' from a floating
    eigendecomposition, read exactly.
    """
    af = xc.midpoint(a)
    af = 0.5 * (af + af.conj().T)
    w, v = eigh(af)
    sf = (v * np.sign(w)) @ v.conj().T
    sf = 0.5 * (sf + sf.conj().T)
    sm = xc.exact_matrix(sf)
    s_hi = hermitian_norm_interval(sm)[1]
    if s_hi == 0:
        return Fraction(0)
    value = abs((a * sm).trace()) / ball(s_hi)
    return max(Fraction(0), xc.lower(value))


def unitary_superop(u):
    """conj(U) kron U, the column-stacking superoperator of U . U'."""
    return xc.kron(u.conjugate(), u)


def half_diamond_interval(channel, target):
    """Enclosure (lo, hi) of e = ||Phi - Y . Y'||_dia / 2, Y the polar target.

    Upper: verified Watrous dual (diamond_upper). Lower: ||J||_1 / (2 N),
    maximally entangled input. Stored-target defect eps widens both by
    ||U_s . U_s' - Y . Y'||_dia / 2 <= eps (2 + eps) / 2.
    """
    n = target.n
    delta = channel - unitary_superop(target.stored)
    j = choi(delta)
    j = (j + xc.adjoint(j)) / 2
    upper, raw, shift = diamond_upper(j, n)
    lower_v = trace_norm_lower(j) / (2 * n)
    widen = Fraction(0)
    if target.eps:
        widen = xc.upper(ball(target.eps) * (2 + ball(target.eps)) / 2)
    return (
        max(Fraction(0), lower_v - widen),
        xc.upper(ball(upper) / 2) + widen,
        raw / 2,
        shift,
    )


def unitary_half_diamond(fwc):
    """e = sqrt(1 - F_wc^2) for a unitary channel, from an F_wc enclosure."""
    f_lo, f_hi = fwc
    e_hi = xc.upper((1 - ball(f_lo) ** 2).sqrt())
    e_lo = max(Fraction(0), xc.lower((1 - ball(f_hi) ** 2).sqrt()))
    return e_lo, e_hi


#: Channel threshold on F_wcch, F_T^2 (the threshold of the process fidelity).
CHANNEL_THRESHOLD = THRESHOLD * THRESHOLD
#: Stall test of the worst-case march: stop once a radius falls below this
#: fraction of the certified prefix.
WC_REL_TOL = Fraction(1, 1 << 20)
#: Most continuation centres (diamond enclosures) along one rate ray.
WC_MAX_CENTRES = 400
#: Floating witness search: first relative step beyond the prefix,
#: relative bisection tolerance, and enclosure attempts above it.
WITNESS_FIRST_STEP = 1e-3
WITNESS_REL = 1e-7
WITNESS_TRIES = 12


def channel_value_upper(s, target, psi):
    """Rational upper bound on
    F(psi) = <psi|(Y (x) I)'(Phi (x) id)(psi psi')(Y (x) I)|psi>.

    ``psi`` (N x k, floating) read exactly; R = X X' / ||X||_F^2 in ball
    arithmetic; F = Re Tr(S_s' S kron(conj R, R)), S_s the stored target's
    superoperator. Polar target Y differs by
    |Tr((S_Y - S_s)' S Q)| <= ||S_Y - S_s||_F ||S||_F ||Q||_F, with
    ||Q||_F = ||R||_F^2 <= 1 and ||S_Y - S_s||_F <= eps (||U_s||_F + sqrt N).
    Any input bounds F_wcch(Phi) above.
    """
    n = target.n
    xm = xc.exact_matrix(np.asarray(psi, dtype=complex).reshape(n, -1))
    r = xm * xc.adjoint(xm)
    r = r * (1 / r.trace().real)
    q = xc.kron(r.conjugate(), r)
    sf = unitary_superop(target.stored)
    value = (xc.adjoint(sf) * s * q).trace().real
    if target.eps:
        fro_u = ball(xc.frobenius_up(target.stored))
        value = value + ball(target.eps) * (fro_u + arb(n).sqrt()) * ball(
            xc.frobenius_up(s)
        )
    return xc.upper(value)


def _float_channel(gens, structure, dts, g):
    """Floating superoperator prod_k exp(dt_k (G_k + g D)) (candidate only)."""
    out = np.eye(gens[0].shape[0], dtype=complex)
    for gk, dt in zip(gens, dts, strict=True):
        out = expm(float(dt) * (gk + g * structure)) @ out
    return out


def _rank(psi, tol=1e-6):
    sv = np.linalg.svd(np.asarray(psi), compute_uv=False)
    return int(np.sum(sv > tol * sv[0])) if sv.size and sv[0] > 0 else 0


def worst_channel_witness(target, gh, structure, dts, prefix, cap, threshold_hi):
    """Enclosed witness rate above ``prefix``: F_wcch(Phi_g) < F_T^2 at some g <= cap.

    Floating search (qrobustness.worstcase.worst_case_channel_witness on
    the midpoint channel, warm-started) for the first rate past ``prefix``
    whose best input falls below F_T^2: geometric steps, then bisection to
    WITNESS_REL. That input is enclosed at a rational rate on or above the
    floating crossing (channel_value_upper); the enclosure must fall below
    rational ``threshold_hi``. Returns a dict; ``rate`` None if none found.
    """
    gf = [xc.midpoint(g) for g in gh]
    df = xc.midpoint(structure)
    yf = xc.midpoint(target.stored)
    t2 = float(CHANNEL_THRESHOLD)
    info = {"searches": 0}
    psi = [None]

    def best(g):
        info["searches"] += 1
        w = wcl.worst_case_channel_witness(
            _float_channel(gf, df, dts, g), yf, psi0=psi[0]
        )
        psi[0] = w.psi
        return w

    base = float(prefix)
    step = max(base, 1e-12) * WITNESS_FIRST_STEP
    safe, found, w_found = base, None, None
    while True:
        g = min(float(cap), base + step)
        w = best(g)
        if w.value < t2:
            found, w_found = g, w
            break
        safe = g
        if g >= float(cap):
            break
        step *= 2
    out = {
        "rate": None,
        "float_crossing": None,
        "F_hi": None,
        "rank": None,
        "searches": 0,
        "tries": 0,
    }
    if found is None:
        out["searches"] = info["searches"]
        return out
    while found - safe > WITNESS_REL * found:
        mid = 0.5 * (safe + found)
        w = best(mid)
        if w.value < t2:
            found, w_found = mid, w
        else:
            safe = mid
    out["float_crossing"] = found
    rel = WITNESS_REL
    for tries in range(1, WITNESS_TRIES + 1):
        rate = xc.ceil_grid(Fraction(found) * (1 + Fraction(rel)))
        if rate > Fraction(cap):
            break
        chan = xc.liouville([h + ball(rate) * structure for h in gh], dts)
        psi_w = w_found.psi
        if tries > 1:
            psi_w = best(float(rate)).psi
        upper_value = channel_value_upper(chan, target, psi_w)
        out["tries"] = tries
        if upper_value < threshold_hi:
            out.update({"rate": rate, "F_hi": upper_value, "rank": _rank(psi_w)})
            break
        rel *= 4
    out["searches"] = info["searches"]
    return out


def worst_rate_row(target, hams, structure, dts, lipschitz, *, follow=True):
    """Worst-case rate margin on F_wcch >= F_T^2 along G_k + g D, g >= 0.

    F_wcch(Phi) = min over pure psi on system and ancilla of
    <psi|(Y (x) I)'(Phi (x) id)(psi psi')(Y (x) I)|psi>; unitary nominal
    F_wcch(Phi_0) = F_wc^2 from worst_case_interval. Theorem 2 with Duhamel
    (every propagator CPTP for g >= 0) gives
    F_wcch(Phi_g') >= F_wcch(Phi_g) - L |g' - g|, L = (1/2) t_f ||D||_dia
    (``lipschitz``), one-step radius (F_wc^2 - F_T^2) / L and, at centre g,
    continuation lower bound
    F_wcch(Phi_g) >= F_wc(U_0)^2 - (1/2) ||Phi_g o U_0^-1 - id||_dia,
    diamond norm equal to ||Phi_g - U_0 . U_0'||_dia, bounded by the
    verified Watrous dual. March steps by (lower - F_T^2) / L until a
    radius falls below WC_REL_TOL of the prefix. Upper end: enclosed
    witness whose channel fidelity is enclosed below F_T^2
    (worst_channel_witness).
    """
    t2 = CHANNEL_THRESHOLD
    u0 = xc.unitary(hams, dts)
    f_avg = xc.amplitude_interval(target, u0)
    wc = xc.worst_case_interval(target, u0, f_avg[1])
    f0_lo = xc.lower(ball(wc.lower) ** 2)
    f0_hi = xc.upper(ball(wc.upper) ** 2)
    lip = ball(lipschitz)
    r_lo = max(Fraction(0), xc.lower((ball(f0_lo) - ball(t2)) / lip))
    r_hi = max(Fraction(0), xc.upper((ball(f0_hi) - ball(t2)) / lip))
    row = {
        "Fwc_lo": lo(wc.lower),
        "Fwc_hi": hi(wc.upper),
        "Fwcch0_lo": lo(f0_lo),
        "Fwcch0_hi": hi(f0_hi),
        "L": str(lipschitz),
        "r0wc_lo": lo(r_lo),
        "r0wc_hi": hi(r_hi),
    }
    if not follow:
        return row

    gh = [xc.hamiltonian_superop(h) for h in hams]
    s_u0 = unitary_superop(u0)
    info = {"centres": 0, "max_shift": Fraction(0), "max_gap": 0.0}

    def lower_at(g):
        """Rational lower bound on F_wcch(Phi_g) (continuation bound)."""
        if g == 0:
            return f0_lo
        chan = xc.liouville([h + ball(g) * structure for h in gh], dts)
        j = choi(chan - s_u0)
        j = (j + xc.adjoint(j)) / 2
        upper, raw, shift = diamond_upper(j, target.n)
        info["centres"] += 1
        info["max_shift"] = max(info["max_shift"], shift)
        info["max_gap"] = max(info["max_gap"], float(upper) - raw)
        return xc.lower(ball(f0_lo) - ball(upper) / 2)

    def radius(value):
        if value <= t2:
            return Fraction(0)
        return max(Fraction(0), xc.floor_grid(xc.lower((ball(value) - ball(t2)) / lip)))

    cap = RATE_CAP
    status = "stalled"
    prefix = min(cap, radius(f0_lo))
    last = f0_lo
    if f0_lo <= t2:
        status, prefix = "unsafe_origin", Fraction(0)
    elif prefix == 0:
        status = "zero_radius"
    else:
        while True:
            if prefix >= cap:
                status, prefix = "cap", cap
                break
            if info["centres"] >= WC_MAX_CENTRES:
                status = "centre_limit"
                break
            last = lower_at(prefix)
            r = radius(last)
            stalled = r < WC_REL_TOL * prefix
            prefix = min(cap, prefix + r)
            if stalled:
                break
    row.update(
        {
            "Mwc_lo": lo(prefix),
            "Mwc_status": status,
            "Mwc_n": info["centres"],
            "lower_at_end": lo(last),
        }
    )
    # Upper end: an enclosed witness above the prefix (or at the origin).
    t2_hi = t2
    if status == "unsafe_origin":
        hi_at_0 = f0_hi < t2
        row.update(
            {
                "Mwc_hi": hi(Fraction(0)) if hi_at_0 else "",
                "witness_float": "0" if hi_at_0 else "",
                "witness_F_hi": hi(f0_hi),
                "witness_rank": 1 if hi_at_0 else "",
                "witness_searches": 0,
            }
        )
    elif status == "cap":
        row.update(
            {
                "Mwc_hi": "",
                "witness_float": "",
                "witness_F_hi": "",
                "witness_rank": "",
                "witness_searches": 0,
            }
        )
    else:
        w = worst_channel_witness(target, gh, structure, dts, prefix, cap, t2_hi)
        if w["rate"] is not None:
            row["Mwc_status"] = "bracketed" if status == "stalled" else status
        else:
            row["Mwc_status"] = "no_witness" if status == "stalled" else status
        row.update(
            {
                "Mwc_hi": hi(w["rate"]) if w["rate"] is not None else "",
                "witness_float": (
                    f"{w['float_crossing']:.10e}" if w["float_crossing"] else ""
                ),
                "witness_F_hi": hi(w["F_hi"]) if w["F_hi"] is not None else "",
                "witness_rank": w["rank"] if w["rank"] is not None else "",
                "witness_searches": w["searches"],
            }
        )
    row.update(
        {
            "sdp_max_shift": hi(info["max_shift"]),
            "sdp_max_gap": f"{info['max_gap']:.3e}",
        }
    )
    return row


def task_open_wc_cnot(index):
    h0, x1, x2, cnot = cs.cnot_model()
    c = cs.read_cnot_controllers()[index]
    t = time.time()
    with ctx.workprec(xc.PRECISION):
        target = xc.Target(cnot)
        u1 = [ball(v) for v in c["u"][0]]
        u2 = [ball(v) for v in c["u"][1]]
        hams = [h0 + a * x1 + b * x2 for a, b in zip(u1, u2, strict=True)]
        deph = xc.dissipator(cs.local("Z", 0, 2)) + xc.dissipator(cs.local("Z", 1, 2))
        row = {"controller": index + 1, "seed": c["seed"], "structure": "dephasing"}
        # L = t_f ||sum_q D[Z_q]||_dia / 2 = 4 * 4 / 2.
        row.update(
            worst_rate_row(target, hams, deph, [Fraction(1, 5)] * 20, Fraction(8))
        )
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


OPEN = {"follow": True}


def task_open_wc_threeq(item):
    index, name = item
    h, stored, ctrls = cs.threeq_model()
    c = ctrls[index]
    t = time.time()
    with ctx.workprec(cs.OPEN_PRECISION):
        target = xc.Target(stored)
        hams, _ = cs._threeq_hams(h, c)
        deph = sum(
            (xc.dissipator(cs.local("Z", q, 3)) for q in range(3)), acb_mat(64, 64)
        )
        amp = sum(
            (xc.dissipator(cs.local("SM", q, 3)) for q in range(3)),
            acb_mat(64, 64),
        )
        structure = {"dephasing": deph, "amp_damping": amp, "diagonal": deph + amp}[
            name
        ]
        # L = t_f ||sum_q D[V_q]||_dia / 2 = t_f n per common rate, n = 3.
        lip = c["tf"] * 3 * (2 if name == "diagonal" else 1)
        row = {"controller": index + 1, "structure": name}
        row.update(
            worst_rate_row(
                target,
                hams,
                structure,
                [c["dt"]] * c["tau"],
                lip,
                follow=OPEN["follow"],
            )
        )
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


def _open_compare(rows, process, key_of):
    """Worst-case against process-fidelity (average-case) rate margins.

    Lower ends throughout (both margins are certified lower bounds); rows
    without a worst-case certificate (unsafe origin) are counted, not
    divided. ``Mwc_hi_over_Mwc_lo`` is the relative width of the worst-case
    bracket (continuation lower bound against the enclosed witness).
    """
    out = {
        "r0wc_over_r0": [],
        "Mwc_over_M": [],
        "Mwc_over_r0wc": [],
        "Mwc_hi_over_Mwc_lo": [],
        "Mwc_hi_over_M_hi": [],
    }
    for r in rows:
        p = process.get(key_of(r))
        r0wc = _f(r["r0wc_lo"])
        mwc = _f(r["Mwc_lo"]) if r.get("Mwc_lo") else None
        if mwc and r.get("Mwc_hi"):
            out["Mwc_hi_over_Mwc_lo"].append(_f(r["Mwc_hi"]) / mwc)
        if r0wc and mwc:
            out["Mwc_over_r0wc"].append(mwc / r0wc)
        if p is None:
            continue
        r0, m = _f(p["r0_lo"]), _f(p["M_lo"])
        if r0 and r0wc:
            out["r0wc_over_r0"].append(r0wc / r0)
        if m and mwc:
            out["Mwc_over_M"].append(mwc / m)
        if r.get("Mwc_hi") and p.get("M_hi"):
            out["Mwc_hi_over_M_hi"].append(_f(r["Mwc_hi"]) / _f(p["M_hi"]))
    res = {k: stats(v) for k, v in out.items()}
    res["rows"] = len(rows)
    res["no_certificate"] = sum(not _f(r["r0wc_lo"]) for r in rows)
    if rows and "Mwc_status" in rows[0]:
        res["statuses"] = {
            s: sum(r["Mwc_status"] == s for r in rows)
            for s in sorted({r["Mwc_status"] for r in rows})
        }
    return res


ONESTEP_COLUMNS = (
    "controller",
    "seed",
    "structure",
    "Fwc_lo",
    "Fwc_hi",
    "Fwcch0_lo",
    "Fwcch0_hi",
    "L",
    "r0wc_lo",
    "r0wc_hi",
)


def _onestep(rows):
    return [{k: r[k] for k in ONESTEP_COLUMNS if k in r} for r in rows]


def _wc_check(rows, process, key_of):
    shifts = [float(_f(r["sdp_max_shift"])) for r in rows if "sdp_max_shift" in r]
    return {
        "threshold": f"F_wcch >= F_T^2, F_T = {THRESHOLD}",
        "worst_vs_process": _open_compare(rows, process, key_of),
        "sdp_max_shift": max(shifts) if shifts else None,
    }


def survey_open_wc_cnot(pool, limit):
    n = len(cs.read_cnot_controllers())
    n = min(n, limit) if limit else n
    out = RES / "cnot-enclosed"
    rows = run(pool, task_open_wc_cnot, range(n))
    process = {
        r["controller"]: r for r in cs.read_rows(out / "cnot_dephasing_0.999.csv")
    }
    key = lambda r: str(r["controller"])  # noqa: E731
    if OPEN["follow"]:
        write_csv(out / "cnot_dephasing_worst_0.999.csv", rows)
        write_json(
            out / "check_cnot_dephasing_worst_0.999.json", _wc_check(rows, process, key)
        )
    one = _onestep(rows)
    write_csv(out / "cnot_dephasing_worst_onestep_0.999.csv", one)
    write_json(
        out / "check_cnot_dephasing_worst_onestep_0.999.json",
        _wc_check(one, process, key),
    )


def survey_open_wc_threeq(pool, limit):
    _, _, ctrls = cs.threeq_model()
    n = min(len(ctrls), limit) if limit else len(ctrls)
    out = RES / "lindblad-margin-enclosed"
    names = ("dephasing", "amp_damping", "diagonal")
    items = [(i, s) for i in range(n) for s in names]
    rows = run(pool, task_open_wc_threeq, items)
    process = {
        (r["controller"], r["structure"]): r
        for r in cs.read_rows(out / "open_rates_0.999.csv")
    }

    def key(r):
        return (str(r["controller"]), r["structure"])

    def check(rs):
        return {
            s: _wc_check([r for r in rs if r["structure"] == s], process, key)
            for s in names
        }

    if OPEN["follow"]:
        write_csv(out / "open_rates_worst_0.999.csv", rows)
        write_json(out / "check_open_rates_worst_0.999.json", check(rows))
    one = _onestep(rows)
    write_csv(out / "open_rates_worst_onestep_0.999.csv", one)
    write_json(out / "check_open_rates_worst_onestep_0.999.json", check(one))


# ---------------------------------------------------------------------------
# Multiparameter geometry (tab_multiparam, tab_gauge) and crosstalk
# ---------------------------------------------------------------------------

#: Sampled directions of the floating joint-gauge driver (estimate only).
GAUGE_SPHERE = (200, 0)
#: Crosstalk: kappas, sphere directions, diagonal (as run_algorithm_tests).
KAPPAS = (1.0, 0.3, 0.1, 0.03, 0.01)
CROSSTALK_SPHERE = (64, 0)


def _traceless_rational(m, n):
    """Exact traceless part of a matrix with binary-rational entries.

    Entries are (real, imaginary) Fraction pairs.
    """
    arr = np.asarray(m, dtype=complex)
    a = [[(Fraction(v.real), Fraction(v.imag)) for v in row] for row in arr]
    tr_re = sum(a[i][i][0] for i in range(n)) / n
    tr_im = sum(a[i][i][1] for i in range(n)) / n
    for i in range(n):
        a[i][i] = (a[i][i][0] - tr_re, a[i][i][1] - tr_im)
    return a


def _gram(a, b):
    """Re Tr(A' B) = sum_ij Re(conj(a_ij) b_ij), exact."""
    n = len(a)
    return sum(
        a[i][j][0] * b[i][j][0] + a[i][j][1] * b[i][j][1]
        for i in range(n)
        for j in range(n)
    )


def _quad(z, p):
    return sum(z[i] * p[i][j] * z[j] for i in range(len(z)) for j in range(len(z)))


def _sqrt_interval(q):
    """Rational enclosure of sqrt(q) for a rational q >= 0."""
    if q <= 0:
        return Fraction(0), Fraction(0)
    v = ball(q).sqrt()
    return xc.lower(v), xc.upper(v)


class GaugeData:
    """Exact interval Grams P^(k) = c_k c_k^T o G of p structures c_jk A_j.

    ``coeffs[j][k]`` are exact rationals, ``grams[i][j] = Re Tr(Abar_i'
    Abar_j)`` exact; P^(k)_ij = coeffs[i][k] coeffs[j][k] grams[i][j].
    """

    def __init__(self, coeffs, grams, dt):
        self.coeffs = coeffs
        self.grams = grams
        self.dt = Fraction(dt)
        self.p = len(coeffs)
        self.tau = len(coeffs[0])

    def p_k(self, k):
        c = [self.coeffs[j][k] for j in range(self.p)]
        return [
            [c[i] * c[j] * self.grams[i][j] for j in range(self.p)]
            for i in range(self.p)
        ]

    def gauge(self, d):
        """Enclosure of C(d) = dt sum_k sqrt(d^T P^(k) d), d rational."""
        lo_sum = hi_sum = Fraction(0)
        for k in range(self.tau):
            a, b = _sqrt_interval(_quad(d, self.p_k(k)))
            lo_sum += a
            hi_sum += b
        return self.dt * lo_sum, self.dt * hi_sum

    def axis(self, j):
        e = [Fraction(int(i == j)) for i in range(self.p)]
        return self.gauge(e)

    def box(self, m):
        """Enclosure of C_box(m): per interval the largest sign vertex."""
        lo_sum = hi_sum = Fraction(0)
        for k in range(self.tau):
            pk = self.p_k(k)
            best = max(
                _quad([m[j] * (1 if (v >> j) & 1 else -1) for j in range(self.p)], pk)
                for v in range(2**self.p)
            )
            a, b = _sqrt_interval(best)
            lo_sum += a
            hi_sum += b
        return self.dt * lo_sum, self.dt * hi_sum

    def alpha_cs(self):
        """Enclosure of sqrt(t_f lambda_max(dt sum_k P^(k)))."""
        total = [[Fraction(0)] * self.p for _ in range(self.p)]
        for k in range(self.tau):
            pk = self.p_k(k)
            for i in range(self.p):
                for j in range(self.p):
                    total[i][j] += pk[i][j]
        tf = self.dt * self.tau
        lam = hermitian_norm_interval(xc.rational_matrix(total))
        return (
            xc.lower((ball(tf * self.dt) * ball(lam[0])).sqrt()),
            xc.upper((ball(tf * self.dt) * ball(lam[1])).sqrt()),
        )


def _ratio(num, den):
    """Enclosure of num/den from positive enclosures (lo, hi)."""
    if den[0] <= 0:
        return (xc.lower(ball(num[0]) / ball(den[1])), None)
    return (
        xc.lower(ball(num[0]) / ball(den[1])),
        xc.upper(ball(num[1]) / ball(den[0])),
    )


def _mul(a, b):
    return (a[0] * b[0], None if a[1] is None or b[1] is None else a[1] * b[1])


def _surplus_budget(f):
    """Enclosures of F - F_T, arccos F_T - arccos F, and their ratio
    g(F) = budget sqrt(1 - F_T^2) / surplus (increasing in F)."""
    surplus = (f[0] - THRESHOLD, f[1] - THRESHOLD)
    root = (1 - ball(THRESHOLD) ** 2).sqrt()
    b_lo = xc.lower(_budget(f[0], THRESHOLD))
    b_hi = xc.upper(_budget(f[1], THRESHOLD))

    def g(x):
        return _budget(x, THRESHOLD) * root / (ball(x) - ball(THRESHOLD))

    return surplus, (b_lo, b_hi), (xc.lower(g(f[0])), xc.upper(g(f[1])))


def _threeq_gauge_data(index):
    from _drivers import load_ensemble

    problem, controllers = load_ensemble()
    c = controllers[index]
    n = int(problem["dim"])
    hbar = [_traceless_rational(problem[k], n) for k in ("H0", "H1", "H2")]
    tau = int(c["tau"])
    coeffs = [
        [Fraction(1)] * tau,
        [Fraction(float(v)) for v in c["u1"]],
        [Fraction(float(v)) for v in c["u2"]],
    ]
    return problem, c, n, hbar, coeffs, Fraction(c["tf"]) / tau


def task_multiparam(index):
    t = time.time()
    problem, c, n, hbar, coeffs, dt = _threeq_gauge_data(index)
    grams = [[_gram(a, b) for b in hbar] for a in hbar]
    data = GaugeData(coeffs, grams, dt)
    rays = {
        r["ray"]: r
        for r in cs.read_rows(RES / "multiparameter-margin-enclosed/rays_0.999.csv")
        if int(r["controller"]) == index + 1
    }
    f = (_f(rays["e0"]["F_lo"]), _f(rays["e0"]["F_hi"]))
    surplus, budget, g_ang = _surplus_budget(f)
    b_t = (1 - ball(THRESHOLD) ** 2) / n  # B_T^2
    bt = (xc.lower(b_t.sqrt()), xc.upper(b_t.sqrt()))
    c_ax = [data.axis(j) for j in range(3)]
    lsum = (sum(v[0] for v in c_ax), sum(v[1] for v in c_ax))
    l2 = (
        _sqrt_interval(sum(v[0] ** 2 for v in c_ax))[0],
        _sqrt_interval(sum(v[1] ** 2 for v in c_ax))[1],
    )
    alpha = data.alpha_cs()
    root_n = (xc.lower(arb(n).sqrt()), xc.upper(arb(n).sqrt()))
    row = {"controller": index + 1}

    def put(name, pair):
        row[f"{name}_lo"] = lo(pair[0])
        row[f"{name}_hi"] = hi(pair[1])

    # tab_multiparam: inradii (Euclidean and box) and directional margins.
    put("ang_inradius", _ratio(_mul(budget, root_n), alpha))
    put("inradius_l2", _ratio(surplus, _mul(bt, l2)))
    put("inradius_linf", _ratio(surplus, _mul(bt, lsum)))
    for tag in ("", "wc"):
        lows = []
        highs = []
        for r in rays.values():
            for side in ("plus", "minus"):
                lows.append(_f(r[f"M{tag}_{side}_lo"]))
                highs.append(_f(r[f"M{tag}_{side}_hi"]))
        worst = (min(lows), min(h for h in highs if h is not None))
        best = (max(lows), max(highs) if None not in highs else None)
        put(f"M{tag}_worst", worst)
        put(f"M{tag}_best", best)
        # Ratios of certified lower bounds (as reported).
        row[f"anisotropy{tag}_cert"] = hi(best[0] / worst[0]) if worst[0] else ""
        # Enclosure of the true-margin ratio.
        put(
            f"anisotropy{tag}",
            (best[0] / worst[1], None if best[1] is None else best[1] / worst[0]),
        )
        ang = (_f(row["ang_inradius_lo"]), _f(row["ang_inradius_hi"]))
        l2r = (_f(row["inradius_l2_lo"]), _f(row["inradius_l2_hi"]))
        put(f"gain{tag}_ang", (worst[0] / ang[1], worst[0] / ang[0]))
        put(f"gain{tag}_poly", (worst[0] / l2r[1], worst[0] / l2r[0]))

    # tab_gauge: gauge / polytope along the eight diagonals (C_joint(-d) =
    # C_joint(d), so four values, each twice). Ratio sum|d_j| C_j / C_joint(d).
    gains = []
    for sgn in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)):
        d = [Fraction(x) for x in sgn]
        cj = data.gauge(d)
        gains.append(_ratio(lsum, cj))
    los = sorted(v[0] for v in gains for _ in range(2))
    his = sorted(v[1] for v in gains for _ in range(2))
    put("diag_gain_med", ((los[3] + los[4]) / 2, (his[3] + his[4]) / 2))
    put("diag_gain_min", (los[0], his[0]))
    put("diag_gain_max", (los[-1], his[-1]))
    gauge_in = _ratio(surplus, _mul(bt, alpha))
    put("inradius_gauge_cert", gauge_in)
    # Gauge over polytope inradius: exact surplus/||L||_2 (ratio ||C||_2 /
    # alpha_cs) and, as the floating driver, polytope inradius sampled over
    # the GAUGE_SPHERE directions.
    put("inradius_gain_cert_exact", _ratio(l2, alpha))
    from qrobustness import multiparam as mp

    sphere = mp.sphere_directions(3, GAUGE_SPHERE[0], seed=GAUGE_SPHERE[1])
    poly_max = (Fraction(0), Fraction(0))
    gauge_max = (Fraction(0), Fraction(0))
    for dvec in sphere:
        d = [Fraction(float(x)) for x in dvec]
        dl = (
            sum(abs(d[j]) * c_ax[j][0] for j in range(3)),
            sum(abs(d[j]) * c_ax[j][1] for j in range(3)),
        )
        poly_max = (max(poly_max[0], dl[0]), max(poly_max[1], dl[1]))
        cj = data.gauge(d)
        gauge_max = (max(gauge_max[0], cj[0]), max(gauge_max[1], cj[1]))
    put("inradius_gain_cert", _ratio(poly_max, alpha))
    put("inradius_gain_est", _ratio(poly_max, gauge_max))
    # Trajectory box: sum_j C_j over C_box(1, 1, 1) (Q = P / N cancels).
    put("traj_gain", _ratio(lsum, data.box([Fraction(1)] * 3)))
    put("ang_diag_gain", g_ang)
    put("ang_inradius_gain", g_ang)
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


def survey_multiparam(pool, limit):
    _, _, ctrls = cs.threeq_model()
    n = min(len(ctrls), limit) if limit else len(ctrls)
    out = RES / "multiparameter-margin-enclosed"
    rows = run(pool, task_multiparam, range(n))
    mpf = {
        r["controller"]: r
        for r in cs.read_rows(
            RES / "multiparameter-margin-python/multiparam_0.999_angular.csv"
        )
    }
    jg = {
        r["controller"]: r
        for r in cs.read_rows(
            RES / "multiparameter-margin-python/joint_gauge_0.999.csv"
        )
    }
    pairs = []
    for r in rows:
        key = str(r["controller"])
        f, g = mpf[key], jg[key]
        names = [c[2:] for c in f if c.startswith("M_")]
        ms = [float(f[f"M_{x}"]) for x in names]
        for label, value, col in (
            ("ang_inradius", g["ang_inradius_cert"], "ang_inradius"),
            ("inradius_l2", f["inradius_l2"], "inradius_l2"),
            ("inradius_linf", f["inradius_linf"], "inradius_linf"),
            ("M_worst", min(ms), "M_worst"),
            ("M_best", max(ms), "M_best"),
            ("diag_gain_med", g["diag_gain_med"], "diag_gain_med"),
            ("inradius_gain_cert", g["inradius_gain_cert"], "inradius_gain_cert"),
            ("inradius_gain_est", g["inradius_gain_est"], "inradius_gain_est"),
            ("inradius_gauge_cert", g["inradius_gauge_cert"], "inradius_gauge_cert"),
            ("traj_gain", g["traj_gain"], "traj_gain"),
            ("ang_diag_gain", g["ang_diag_gain"], "ang_diag_gain"),
            ("ang_inradius_gain", g["ang_inradius_gain"], "ang_inradius_gain"),
        ):
            pairs.append(
                (label, float(value), _f(r[f"{col}_lo"]), _f(r[f"{col}_hi"]), key)
            )
    check = compare(pairs)
    check["tables"] = {
        c: stats([_f(r[f"{c}_lo"]) for r in rows])
        for c in (
            "ang_inradius",
            "inradius_l2",
            "inradius_linf",
            "M_worst",
            "M_best",
            "Mwc_worst",
            "Mwc_best",
            "gain_ang",
            "gain_poly",
            "gainwc_ang",
            "gainwc_poly",
            "diag_gain_med",
            "inradius_gain_cert",
            "inradius_gain_cert_exact",
            "inradius_gain_est",
            "inradius_gauge_cert",
            "traj_gain",
            "ang_diag_gain",
        )
    }
    check["tables"]["anisotropy_cert"] = stats([_f(r["anisotropy_cert"]) for r in rows])
    check["tables"]["anisotropywc_cert"] = stats(
        [_f(r["anisotropywc_cert"]) for r in rows]
    )
    write_csv(out / "multiparam_gauge_0.999.csv", rows)
    write_json(out / "check_multiparam_gauge_0.999.json", check)


def task_crosstalk(index):
    """Gram correlation, gauge and angular gains, boundary fidelities."""
    t = time.time()
    problem, c, n, hbar, _, dt = _threeq_gauge_data(index)
    h, stored, ctrls = cs.threeq_model()
    cc = ctrls[index]
    target = xc.Target(stored)
    hams, _ = cs._threeq_hams(h, cc)
    u1 = [Fraction(float(v)) for v in c["u1"]]
    rays = {
        r["ray"]: r
        for r in cs.read_rows(RES / "multiparameter-margin-enclosed/rays_0.999.csv")
        if int(r["controller"]) == index + 1
    }
    f = (_f(rays["e0"]["F_lo"]), _f(rays["e0"]["F_hi"]))
    surplus, budget, g_ang = _surplus_budget(f)
    b_t = (1 - ball(THRESHOLD) ** 2) / n
    bt = (xc.lower(b_t.sqrt()), xc.upper(b_t.sqrt()))
    from qrobustness import multiparam as mp

    sphere = [
        [Fraction(float(x)) for x in d]
        for d in mp.sphere_directions(2, CROSSTALK_SPHERE[0], seed=CROSSTALK_SPHERE[1])
    ]
    # DIAG = (1, -1)/sqrt 2: the gains are ratios, so (1, -1) gives the same.
    diag = [Fraction(1), Fraction(-1)]
    rows = []
    g11 = _gram(hbar[1], hbar[1])
    g12 = _gram(hbar[1], hbar[2])
    g22 = _gram(hbar[2], hbar[2])
    for kappa in KAPPAS:
        k = Fraction(kappa)
        grams = [
            [g11, g11 + k * g12],
            [g11 + k * g12, g11 + 2 * k * g12 + k * k * g22],
        ]
        data = GaugeData([u1, u1], grams, dt)
        corr2 = grams[0][1] ** 2 / (grams[0][0] * grams[1][1])
        corr = _sqrt_interval(corr2)
        c_ax = [data.axis(j) for j in range(2)]
        dl = (c_ax[0][0] + c_ax[1][0], c_ax[0][1] + c_ax[1][1])
        gain_gauge = _ratio(dl, data.gauge(diag))
        gain_ang = _mul(gain_gauge, g_ang)
        # Boundary points r_lo(d) d of the gauge and angular regions at the
        # lower end of each radius, hence inside the certified region.
        struct1 = [ball(a) * h[1] for a in u1]
        struct2 = [ball(a) * (h[1] + ball(k) * h[2]) for a in u1]
        min_g = min_a = Fraction(1)
        for d in sphere:
            cj = data.gauge(d)
            r_g = xc.lower(ball(surplus[0]) / (ball(bt[1]) * ball(cj[1])))
            r_a = xc.lower(ball(budget[0]) * arb(n).sqrt() / ball(cj[1]))
            for r, which in ((r_g, "g"), (r_a, "a")):
                x0, x1 = ball(r * d[0]), ball(r * d[1])
                u = xc.unitary(
                    [
                        hk + x0 * s1 + x1 * s2
                        for hk, s1, s2 in zip(hams, struct1, struct2, strict=True)
                    ],
                    [cc["dt"]] * cc["tau"],
                )
                fl = xc.amplitude_interval(target, u)[0]
                if which == "g":
                    min_g = min(min_g, fl)
                else:
                    min_a = min(min_a, fl)
        rows.append(
            {
                "controller": index + 1,
                "kappa": f"{kappa:g}",
                "gram_corr_lo": lo(corr[0]),
                "gram_corr_hi": hi(corr[1]),
                "gain_gauge_lo": lo(gain_gauge[0]),
                "gain_gauge_hi": hi(gain_gauge[1]),
                "gain_ang_lo": lo(gain_ang[0]),
                "gain_ang_hi": hi(gain_ang[1]),
                "minF_gauge_boundary_lo": lo(min_g),
                "minF_ang_boundary_lo": lo(min_a),
            }
        )
    rows[-1]["seconds"] = f"{time.time() - t:.1f}"
    return rows


def survey_crosstalk(pool, limit):
    _, _, ctrls = cs.threeq_model()
    n = min(len(ctrls), limit) if limit else len(ctrls)
    out = RES / "multiparameter-margin-enclosed"
    rows = run(pool, task_crosstalk, range(n))
    fl = {
        (r["controller"], f"{float(r['kappa']):g}"): r
        for r in cs.read_rows(RES / "algorithm-tests-python/crosstalk_0.999.csv")
    }
    pairs = []
    for r in rows:
        key = (str(r["controller"]), r["kappa"])
        f = fl.get(key)
        if f is None:
            continue
        for label, col in (
            ("gram_corr_max", "gram_corr"),
            ("gain_gauge", "gain_gauge"),
            ("gain_ang", "gain_ang"),
        ):
            pairs.append(
                (label, float(f[label]), _f(r[f"{col}_lo"]), _f(r[f"{col}_hi"]), key)
            )
    check = compare(pairs)
    check["by_kappa"] = {
        k: {
            c: stats([_f(r[f"{c}_lo"]) for r in rows if r["kappa"] == k])
            for c in (
                "gram_corr",
                "gain_gauge",
                "gain_ang",
                "minF_gauge_boundary",
                "minF_ang_boundary",
            )
        }
        for k in sorted({r["kappa"] for r in rows}, key=float, reverse=True)
    }
    check["boundary_points_above_threshold"] = all(
        _f(r["minF_gauge_boundary_lo"]) > THRESHOLD
        and _f(r["minF_ang_boundary_lo"]) > THRESHOLD
        for r in rows
    )
    write_csv(out / "crosstalk_0.999.csv", rows)
    write_json(out / "check_crosstalk_0.999.json", check)


# ---------------------------------------------------------------------------
# Algorithm tests on rays with known answers (tab_rays), bracket audit
# ---------------------------------------------------------------------------


def _detuning_fidelity(delta, threshold_amp=False):
    """Trace amplitude of the eight-interval pi pulse with detuning delta."""
    pi = arb.pi()
    x = acb_mat(cs.PAULI["X"])
    z = acb_mat(cs.PAULI["Z"])
    h = (pi / 2) * x
    u = xc.unitary([h + ball(delta) * (z / 2)] * 8, [Fraction(1, 8)] * 8)
    return xc.amplitude_interval(xc.Target(x), u)


def task_rays(case):
    """Enclosed analogue of one run_algorithm_tests ray case."""
    t = time.time()
    pi = arb.pi()
    # C = T ||Z/2||_F = 1/sqrt 2 (drift structure, eight intervals of 1/8).
    c_struct = arb(2).sqrt() / 2
    extra = {}
    if case in ("revival_lipschitz", "revival_angular"):
        ft = Fraction(1, 4)

        def evaluate(d):
            return _detuning_fidelity(d)

        if case == "revival_lipschitz":
            lip = xc.upper(((1 - ball(ft) ** 2) / 2).sqrt() * c_struct)

            def radius(f):
                return xc.lipschitz_radius(f, ft, lip)

        else:
            speed = xc.upper(c_struct / arb(2).sqrt())

            def radius(f):
                return xc.angular_radius(f, ft, speed)

        cap = Fraction(16)
    elif case == "touch":
        ft, amp = Fraction(9, 10), Fraction(1, 100)

        def evaluate(mu):
            v = ft + amp * (1 - mu) ** 2 * (2 - mu) / 2
            return v, v

        def radius(f):
            return xc.lipschitz_radius(f, ft, 4 * amp)

        cap = Fraction(3)  # the Lipschitz constant holds on [0, 3]
    else:
        # Bounded evaluation error 1e-9, enclosed by widening every value
        # (the floating-test band), on the exact detuning ray.
        ft = THRESHOLD
        band = Fraction(1, 10**9) if case == "noisy_band1e-09" else Fraction(0)

        def evaluate(d):
            a, b = _detuning_fidelity(d)
            return max(Fraction(0), a - band), min(Fraction(1), b + band)

        lip = xc.upper(((1 - ball(ft) ** 2) / 2).sqrt() * c_struct)

        def radius(f):
            return xc.lipschitz_radius(f, ft, lip)

        cap = Fraction(16)
        extra["band"] = str(band)
    del pi
    res = xc.continue_ray(evaluate, radius, ft, cap=cap)
    row = {
        "case": case,
        "FT": str(ft),
        "M_lo": lo(res.lower),
        "M_hi": hi(res.upper),
        "status": res.status,
        "enclosures": res.enclosures,
    }
    row.update(extra)
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


RAY_CASES = (
    "revival_lipschitz",
    "revival_angular",
    "touch",
    "noisy_band0",
    "noisy_band1e-09",
)


def survey_rays(pool, limit):
    out = RES / "multiparameter-margin-enclosed"
    rows = run(pool, task_rays, RAY_CASES)
    fl = {
        r["case"]: r
        for r in cs.read_rows(RES / "algorithm-tests-python/rays_0.999.csv")
    }
    check = {}
    for r in rows:
        f = fl[r["case"]]
        first = float(f["first_unsafe"])
        m_lo, m_hi = _f(r["M_lo"]), _f(r["M_hi"])
        check[r["case"]] = {
            "float_M": float(f["M"]),
            "float_M_upper": float(f["M_upper"]),
            "float_first_unsafe": first,
            "enclosed": [float(m_lo), None if m_hi is None else float(m_hi)],
            "first_unsafe_in_enclosure": bool(
                m_lo <= Fraction(first) and (m_hi is None or Fraction(first) <= m_hi)
            ),
            "float_M_at_most_enclosed_witness": m_hi is None
            or Fraction(float(f["M"])) <= m_hi,
            "float_M_upper_at_least_enclosed_prefix": Fraction(float(f["M_upper"]))
            >= m_lo,
        }
    write_csv(out / "algorithm_rays_0.999.csv", rows)
    write_json(out / "check_algorithm_rays_0.999.json", check)


def survey_audit(pool, limit):
    """Float brackets of the bracket audit against the enclosed rays.

    No new enclosure: audit widths, statuses and evaluation counts describe
    the floating algorithm. Each floating bracket [M, M_upper] is checked
    against the enclosed bracket of the same direction: M above the
    enclosed witness, or M_upper below the enclosed prefix, would make the
    floating bracket wrong.
    """
    rays = cs.read_rows(RES / "multiparameter-margin-enclosed/rays_0.999.csv")
    enc = {}
    pair = {
        "e0": ("+e0", "-e0"),
        "e1": ("+e1", "-e1"),
        "e2": ("+e2", "-e2"),
        "diagppp": ("diagppp", "diagmmm"),
        "diagppm": ("diagppm", "diagmmp"),
        "diagpmp": ("diagpmp", "diagmpm"),
        "diagpmm": ("diagpmm", "diagmpp"),
    }
    for r in rays:
        plus, minus = pair[r["ray"]]
        for name, side in ((plus, "plus"), (minus, "minus")):
            enc[(r["controller"], name)] = (
                _f(r[f"M_{side}_lo"]),
                _f(r[f"M_{side}_hi"]),
            )
    audit = cs.read_rows(RES / "bracket-audit-python/brackets_0.999.csv")
    out = {}
    bad = []
    for a in audit:
        e = enc.get((a["controller"], a["direction"]))
        if e is None:
            continue
        key = f"{a['rule']}/band={a['band']}"
        s = out.setdefault(
            key,
            {
                "n": 0,
                "M_below_enclosed_witness": 0,
                "M_upper_above_enclosed_prefix": 0,
                "M_inside_enclosed_bracket": 0,
                "float_bracket_meets_enclosed": 0,
            },
        )
        s["n"] += 1
        m, mu = Fraction(float(a["M"])), Fraction(float(a["M_upper"]))
        ok_m = e[1] is None or m <= e[1]
        ok_u = mu >= e[0]
        s["M_below_enclosed_witness"] += ok_m
        s["M_upper_above_enclosed_prefix"] += ok_u
        s["M_inside_enclosed_bracket"] += e[0] <= m and ok_m
        s["float_bracket_meets_enclosed"] += ok_m and ok_u
        if not (ok_m and ok_u):
            bad.append({**a, "enclosed": [float(e[0]), e[1] and float(e[1])]})
    write_json(
        RES / "multiparameter-margin-enclosed/check_bracket_audit_0.999.json",
        {"by_rule_band": out, "contradictions": bad},
    )


# ---------------------------------------------------------------------------
# Coherent error through the open functional, state variance, closed limit
# ---------------------------------------------------------------------------

COHERENT_CONTROLLERS = 3


def task_coherent(index):
    """H1 error through the open-system functional (process fidelity).

    Coherent error: channel unitary and F^pro = F^2 (F trace amplitude)
    exactly, so F^pro is enclosed from the 8 x 8 propagator.
    L_op = dt ||-i[H1, .]||_dia sum_k |u1_k| / 2, ||-i[H1, .]||_dia =
    lambda_max - lambda_min (closed form), L_closed = B_T C_H1.
    """
    t = time.time()
    h, stored, ctrls = cs.threeq_model()
    c = ctrls[index]
    target = xc.Target(stored)
    hams, structs = cs._threeq_hams(h, c)
    n = 8
    spread = xc.half_spread_interval(h[1])
    dn = (2 * spread[0], 2 * spread[1])
    usum = sum(abs(Fraction(v)) for v in c["u"][0])
    l_op = (c["dt"] * dn[0] * usum / 2, c["dt"] * dn[1] * usum / 2)
    sp = xc.path_speeds(structs[1], [c["dt"]] * c["tau"])
    b_t = ((1 - ball(THRESHOLD) ** 2) / n).sqrt()
    l_closed = (xc.lower(b_t * ball(sp["C_lo"])), xc.upper(b_t * ball(sp["C"])))
    ft_pro = THRESHOLD * THRESHOLD

    def evaluate(mu):
        x = ball(Fraction(mu))
        u = xc.unitary(
            [hk + x * s for hk, s in zip(hams, structs[1], strict=True)],
            [c["dt"]] * c["tau"],
        )
        a, b = xc.amplitude_interval(target, u)
        return a * a, b * b

    f0 = evaluate(Fraction(0))
    r0 = (
        max(Fraction(0), xc.lower(ball(f0[0] - ft_pro) / ball(l_op[1]))),
        xc.upper(ball(f0[1] - ft_pro) / ball(l_op[0])),
    )
    res = xc.continue_ray(
        evaluate,
        lambda f: xc.lipschitz_radius(f, ft_pro, l_op[1]),
        ft_pro,
        cap=Fraction(1),
    )
    row = {
        "controller": index + 1,
        "dnorm_unit_lo": lo(dn[0]),
        "dnorm_unit_hi": hi(dn[1]),
        "L_op_lo": lo(l_op[0]),
        "L_op_hi": hi(l_op[1]),
        "L_closed_lo": lo(l_closed[0]),
        "L_closed_hi": hi(l_closed[1]),
        "ratio_L_lo": lo(l_op[0] / l_closed[1]),
        "ratio_L_hi": hi(l_op[1] / l_closed[0]),
        "Fpro_lo": lo(f0[0]),
        "Fpro_hi": hi(f0[1]),
        "r0_lo": lo(r0[0]),
        "r0_hi": hi(r0[1]),
        "M_lo": lo(res.lower),
        "M_hi": hi(res.upper),
        "M_status": res.status,
        "M_n": res.enclosures,
        # mu* (first crossing) lies in [M_lo, M_hi).
        "ratio_r0_lo": lo(res.lower / r0[1]),
        "ratio_r0_hi": hi(None if res.upper is None else res.upper / r0[0]),
        "ratio_M_hi": hi(None if res.upper is None else res.upper / res.lower),
        "seconds": f"{time.time() - t:.1f}",
    }
    return [row]


def survey_coherent(pool, limit):
    out = RES / "lindblad-margin-enclosed"
    rows = run(pool, task_coherent, range(COHERENT_CONTROLLERS))
    fl = {
        r["controller"]: r
        for r in cs.read_rows(RES / "lindblad-margin-python/open_coherent_0.999.csv")
    }
    pairs = []
    for r in rows:
        f = fl[str(r["controller"])]
        key = str(r["controller"])
        for label, col in (
            ("dnorm_unit", "dnorm_unit"),
            ("L_op", "L_op"),
            ("L_closed", "L_closed"),
            ("ratio_L", "ratio_L"),
            ("F_pro_0", "Fpro"),
            ("r0", "r0"),
            ("M", "M"),
            ("mu_star", "M"),
            ("ratio_r0", "ratio_r0"),
        ):
            pairs.append(
                (label, float(f[label]), _f(r[f"{col}_lo"]), _f(r[f"{col}_hi"]), key)
            )
    write_csv(out / "open_coherent_0.999.csv", rows)
    write_json(out / "check_open_coherent_0.999.json", compare(pairs))


#: Target relative accuracy of the int sigma_t dt enclosure.
SIGMA_REL = Fraction(1, 10**5)


def integrated_sigma(hams, structs, dt, psi0):
    """Enclosure of int_0^T sigma_t dt, sigma_t = ||(B_k - <B_k>) psi_t||.

    On [m - h/2, m + h/2], B_{m+r} = e^{iHr} B e^{-iHr} seen from psi_m
    equals B + r Y + R, Y = i[H, B], ||R|| <= r^2/2 ||[H, [H, B]]||.
    sigma is 1-Lipschitz in B (operator norm); f(r) = ||(B~ + r Y~) psi_m||
    (centred) is convex, so its integral lies between h f(0) and
    h (f(-h/2) + f(h/2))/2; remainder +- K h^3/24.
    """
    total_lo = total_hi = Fraction(0)
    psi = psi0
    ii = acb(0, 1)
    for hk, bk in zip(hams, structs, strict=True):
        y = ii * commutator(hk, bk)
        k2 = hermitian_norm_interval(commutator(hk, commutator(hk, bk)))[1]
        scale = max(Fraction(1, 10**12), hermitian_norm_interval(bk)[1])
        # K h^2 dt / 24 <= SIGMA_REL dt scale / 2.
        m = max(
            4,
            math.ceil(
                float(dt) * math.sqrt(float(k2) / (12 * float(SIGMA_REL * scale)))
            ),
        )
        h = Fraction(dt) / m
        half = acb(0, -1) * ball(h / 2) * hk
        e_half = half.exp()
        e_step = (2 * half).exp()
        p = e_half * psi  # midpoint of the first subinterval
        rem = xc.upper(ball(k2) * ball(h) ** 3 / 24)
        for _ in range(m):
            ph = xc.adjoint(p)
            bp, yp = bk * p, y * p
            mb = (ph * bp)[0, 0].real
            my = (ph * yp)[0, 0].real
            u = bp - mb * p
            w = yp - my * p

            def nrm(v):
                return ((xc.adjoint(v) * v)[0, 0].real).sqrt()

            f0 = nrm(u)
            fa = nrm(u - ball(h / 2) * w)
            fb = nrm(u + ball(h / 2) * w)
            total_lo += xc.lower(ball(h) * f0) - rem
            total_hi += xc.upper(ball(h) * (fa + fb) / 2) + rem
            p = e_step * p
        psi = (acb(0, -1) * ball(dt) * hk).exp() * psi
    return max(Fraction(0), total_lo), total_hi


def task_state_variance(index):
    t = time.time()
    h, stored, ctrls = cs.threeq_model()
    c = ctrls[index]
    hams, structs = cs._threeq_hams(h, c)
    dts = [c["dt"]] * c["tau"]
    e100 = acb_mat([[1 if i == 4 else 0] for i in range(8)])
    amp = 1 / arb(8).sqrt()
    plus = acb_mat([[acb(amp)] for _ in range(8)])
    rows = []
    for name, s in zip(("H0", "H1", "H2"), structs, strict=True):
        sp = xc.path_speeds(s, dts)
        for label, psi in (("e100", e100), ("plus", plus)):
            a, b = integrated_sigma(hams, s, c["dt"], psi)
            rows.append(
                {
                    "controller": index + 1,
                    "structure": name,
                    "state": label,
                    "C_state_lo": lo(sp["wc_lo"]),
                    "C_state_hi": hi(sp["wc"]),
                    "C_choi_lo": lo(sp["avg_lo"]),
                    "C_choi_hi": hi(sp["avg"]),
                    "int_sigma_lo": lo(a),
                    "int_sigma_hi": hi(b),
                    "ratio_lo": lo(a / sp["wc"]),
                    "ratio_hi": hi(b / sp["wc_lo"]) if sp["wc_lo"] else "",
                }
            )
    rows[-1]["seconds"] = f"{time.time() - t:.1f}"
    return rows


def survey_state_variance(pool, limit):
    _, _, ctrls = cs.threeq_model()
    n = min(len(ctrls), limit) if limit else len(ctrls)
    out = RES / "state-examples-enclosed"
    rows = run(pool, task_state_variance, range(n))
    fl = {
        (r["controller"], r["structure"], r["state"]): r
        for r in cs.read_rows(RES / "state-examples-python/state_variance_0.999.csv")
    }
    pairs = []
    for r in rows:
        key = (str(r["controller"]), r["structure"], r["state"])
        f = fl[key]
        for label in ("C_state", "C_choi", "int_sigma"):
            pairs.append(
                (
                    label,
                    float(f[label]),
                    _f(r[f"{label}_lo"]),
                    _f(r[f"{label}_hi"]),
                    key,
                )
            )
        pairs.append(
            (
                "int_sigma/C_state",
                float(f["int_sigma"]) / float(f["C_state"]),
                _f(r["ratio_lo"]),
                _f(r["ratio_hi"]),
                key,
            )
        )
    check = compare(pairs)
    check["ratio_percent"] = {
        "min_lo": 100 * float(min(_f(r["ratio_lo"]) for r in rows)),
        "min_hi": 100 * float(min(_f(r["ratio_hi"]) for r in rows)),
        "max_lo": 100 * float(max(_f(r["ratio_lo"]) for r in rows)),
        "max_hi": 100 * float(max(_f(r["ratio_hi"]) for r in rows)),
    }
    check["relative_width"] = stats(
        [
            (_f(r["int_sigma_hi"]) - _f(r["int_sigma_lo"])) / _f(r["int_sigma_lo"])
            for r in rows
            if _f(r["int_sigma_lo"])
        ]
    )
    write_csv(out / "state_variance_0.999.csv", rows)
    write_json(out / "check_state_variance_0.999.json", check)


def survey_closed_limit(pool, limit):
    """||-i[B, .]||_dia = lambda_max - lambda_min for H0, H1, H2 (closed form),
    enclosed, against the floating certified values (which must not be
    below it: they are upper bounds)."""
    h, _, _ = cs.threeq_model()
    fl = {
        r["structure"]: r
        for r in cs.read_rows(RES / "state-examples-python/closed_limit.csv")
    }
    rows, check = [], {}
    for name, m in zip(("H0", "H1", "H2"), h, strict=True):
        a, b = xc.half_spread_interval(m)
        f = fl[name]
        rows.append({"structure": name, "spread_lo": lo(2 * a), "spread_hi": hi(2 * b)})
        check[name] = {
            "float_spread_inside": 2 * a <= Fraction(float(f["spread"])) <= 2 * b,
            **{
                f"{k}_not_below_lo": Fraction(float(f[k])) >= 2 * a
                for k in ("closed_form_certified", "sdp_certified", "free_certified")
            },
            "free_excess_pct_hi": 100
            * float(Fraction(float(f["free_certified"])) / (2 * a) - 1),
            "closed_form_excess_hi": float(
                Fraction(float(f["closed_form_certified"])) / (2 * a) - 1
            ),
        }
    out = RES / "state-examples-enclosed"
    write_csv(out / "closed_limit.csv", rows)
    write_json(out / "check_closed_limit.json", check)


# ---------------------------------------------------------------------------
# Open threshold sweep (tab_sweep): gamma* / r_0 at F_T in {0.99, 0.9999}
# ---------------------------------------------------------------------------

#: Thresholds of run_open_threshold_sweep.py as exact decimals. 0.999 is
#: taken from lindblad-margin-enclosed/open_rates_0.999.csv.
SWEEP_THRESHOLDS = (Fraction(99, 100), Fraction(9999, 10000))
SWEEP_CONTROLLERS = 10


def task_sweep(item):
    """Enclosed r_0 = (F^pro_0 - F_T^2)/L and the first crossing gamma* in
    [M_lo, M_hi) of F^pro = F_T^2 on a common-rate ray (L = t_f n)."""
    index, name, ft = item
    t = time.time()
    h, stored, ctrls = cs.threeq_model()
    c = ctrls[index]
    threshold = ft * ft
    with ctx.workprec(cs.OPEN_PRECISION):
        target = xc.Target(stored)
        hams, _ = cs._threeq_hams(h, c)
        gh = [xc.hamiltonian_superop(m) for m in hams]
        op = "Z" if name == "dephasing" else "SM"
        structure = sum(
            (xc.dissipator(cs.local(op, q, 3)) for q in range(3)), acb_mat(64, 64)
        )
        dts = [c["dt"]] * c["tau"]
        lip = c["tf"] * 3
        cache = {}

        def evaluate(g):
            g = Fraction(g)
            if g not in cache:
                gb = ball(g)
                cache[g] = xc.process_interval(
                    target, xc.liouville([m + gb * structure for m in gh], dts)
                )
            return cache[g]

        f0 = evaluate(Fraction(0))
        res = xc.continue_ray(
            evaluate,
            lambda f: xc.lipschitz_radius(f, threshold, lip),
            threshold,
            cap=RATE_CAP,
        )
        r0 = (
            max(Fraction(0), xc.lower(ball(f0[0] - threshold) / ball(lip))),
            xc.upper(ball(f0[1] - threshold) / ball(lip)),
        )
    row = {
        "controller": index + 1,
        "channel": name,
        "FT": str(ft),
        "Fpro_lo": lo(f0[0]),
        "Fpro_hi": hi(f0[1]),
        "r0_lo": lo(r0[0]),
        "r0_hi": hi(r0[1]),
        "M_lo": lo(res.lower),
        "M_hi": hi(res.upper),
        "M_status": res.status,
        "M_n": res.enclosures,
        "ratio_lo": lo(res.lower / r0[1]) if r0[1] else "",
        "ratio_hi": hi(None if res.upper is None or not r0[0] else res.upper / r0[0]),
        "seconds": f"{time.time() - t:.1f}",
    }
    return [row]


def survey_sweep(pool, limit):
    n = min(SWEEP_CONTROLLERS, limit) if limit else SWEEP_CONTROLLERS
    out = RES / "lindblad-margin-enclosed"
    items = [
        (i, ch, ft)
        for ft in SWEEP_THRESHOLDS
        for i in range(n)
        for ch in ("dephasing", "amp_damping")
    ]
    rows = run(pool, task_sweep, items)
    # F_T = 0.999 from the open-rate survey (same model, same threshold).
    for r in cs.read_rows(out / "open_rates_0.999.csv"):
        if int(r["controller"]) <= n and r["structure"] in ("dephasing", "amp_damping"):
            r0 = (_f(r["r0_lo"]), _f(r["r0_hi"]))
            m = (_f(r["M_lo"]), _f(r["M_hi"]))
            rows.append(
                {
                    "controller": int(r["controller"]),
                    "channel": r["structure"],
                    "FT": "999/1000",
                    "Fpro_lo": r["Fpro_lo"],
                    "Fpro_hi": r["Fpro_hi"],
                    "r0_lo": r["r0_lo"],
                    "r0_hi": r["r0_hi"],
                    "M_lo": r["M_lo"],
                    "M_hi": r["M_hi"],
                    "M_status": r["M_status"],
                    "M_n": r["M_n"],
                    "ratio_lo": lo(m[0] / r0[1]),
                    "ratio_hi": hi(None if m[1] is None else m[1] / r0[0]),
                }
            )
    fl = {
        (
            r["controller"],
            r["channel"],
            str(Fraction(r["FT"]).limit_denominator(10**6)),
        ): r
        for r in cs.read_rows(RES / "lindblad-margin-python/open_threshold_sweep.csv")
    }
    pairs = []
    for r in rows:
        key = (str(r["controller"]), r["channel"], r["FT"])
        f = fl.get(key)
        if f is None:
            continue
        pairs.append(("r0", float(f["r0"]), _f(r["r0_lo"]), _f(r["r0_hi"]), key))
        pairs.append(
            ("gamma_star", float(f["gamma_star"]), _f(r["M_lo"]), _f(r["M_hi"]), key)
        )
        pairs.append(
            ("ratio", float(f["ratio"]), _f(r["ratio_lo"]), _f(r["ratio_hi"]), key)
        )
    check = compare(pairs)
    check["ratio_by_channel_threshold"] = {
        f"{ch}/{ft}": {
            "lo": stats(
                [
                    _f(r["ratio_lo"])
                    for r in rows
                    if r["channel"] == ch and r["FT"] == ft
                ]
            ),
            "hi": stats(
                [
                    _f(r["ratio_hi"])
                    for r in rows
                    if r["channel"] == ch and r["FT"] == ft
                ]
            ),
        }
        for ch in ("dephasing", "amp_damping")
        for ft in ("99/100", "999/1000", "9999/10000")
    }
    rows.sort(key=lambda r: (Fraction(r["FT"]), r["controller"], r["channel"]))
    write_csv(out / "open_threshold_sweep.csv", rows)
    write_json(out / "check_open_threshold_sweep.json", check)


TABLE_SURVEYS = {
    "multiparam": survey_multiparam,
    "crosstalk": survey_crosstalk,
    "rays": survey_rays,
    "audit": survey_audit,
    "coherent": survey_coherent,
    "state_variance": survey_state_variance,
    "closed_limit": survey_closed_limit,
    "sweep": survey_sweep,
}


def set_results(path):
    """Read every input from and write every output under ``path``."""
    global RES
    RES = Path(path)
    cs.set_results(RES)


def _init(rel, follow, results):
    REL["value"] = rel
    OPEN["follow"] = follow
    set_results(results)
    ctx.prec = xc.PRECISION


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("kosut", "tfim", "open", "tables"))
    ap.add_argument("surveys", nargs="*")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--controllers", type=int, default=0)
    ap.add_argument("--rel-tol", type=Fraction, default=REL_TOL)
    ap.add_argument(
        "--onestep",
        action="store_true",
        help="open: one-step worst-case radii only (no continuation or witness)",
    )
    ap.add_argument(
        "--follow",
        action="store_true",
        help="ignored: the continuation is the default (see --onestep)",
    )
    ap.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results",
        help="results tree read and written (default: the repository's results/)",
    )
    args = ap.parse_args()
    REL["value"] = args.rel_tol
    OPEN["follow"] = not args.onestep
    results = args.results.resolve()
    set_results(results)
    init = (args.rel_tol, OPEN["follow"], results)
    with Pool(args.workers, initializer=_init, initargs=init) as pool:
        if args.command == "kosut":
            names = args.surveys or list(KOSUT_SURVEYS)
            for name in names:
                t = time.time()
                print(f"kosut {name}", flush=True)
                KOSUT_SURVEYS[name](pool, args.controllers)
                print(f"kosut {name}: {time.time() - t:.0f} s", flush=True)
        elif args.command == "open":
            for name in args.surveys or ("cnot", "threeq"):
                t = time.time()
                {"cnot": survey_open_wc_cnot, "threeq": survey_open_wc_threeq}[name](
                    pool, args.controllers
                )
                print(f"open {name}: {time.time() - t:.0f} s", flush=True)
        elif args.command == "tables":
            for name in args.surveys or list(TABLE_SURVEYS):
                t = time.time()
                TABLE_SURVEYS[name](pool, args.controllers)
                print(f"tables {name}: {time.time() - t:.0f} s", flush=True)
        elif args.command == "tfim":
            t = time.time()
            survey_tfim(pool, args.controllers)
            print(f"tfim: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Enclose the circuit-bound comparison (run_circuit_comparison.py) in Arb.

Ball-arithmetic versions of results/circuit-bound-python, on the exact
rational models of certify_surveys.py (threeq, cnot, scaling4q), at 192
bits (256 for the four-qubit chain).

Static class (arXiv:2509.08481v2, Eq. (11), gates = control intervals).
At rational offset x, enclose interval error unitary
W_k = e^{i dt H_k} e^{-i dt (H_k + x A_k)} with centred structure
A_k = Hhat_k - mu_k I (mu_k rational near the spectral centre; a scalar
per gate is a global phase and changes neither commutators nor
half-spread). With E = W_k - I and ||E||_F <= r <= 1/2, the principal
logarithm is sum_(n<=L) (-1)^(n+1) E^n / n plus tail of norm at most
r^(L+1) / ((L + 1)(1 - r)), added to every entry;
G_k = Vbar_k' (i log W_k) Vbar_k. C = (1/2) sum_j ||[G_j, T_j]||_2 and
half-spread s of sum_j G_j use Ostrowski in floating eigenbasis Q read
exactly: eigenvalues of B = Q'(K - cI)Q are theta_i lambda_i(K - cI) with
|theta_i - 1| <= ||Q'Q - I||_F; Gershgorin discs of B enclose those of B;
lower ends are Rayleigh quotients. Between offsets a < b, every |x| <= b
has ||G_k(x) - G_k(x')||_2 <= kappa_k dt w_k |x - x'| (w_k >= ||A_k||_2,
phi_k = b dt w_k, kappa_k = phi_k / sin(phi_k); see
qrobustness.berberich.CircuitTrajectory (b)), so s and C are Lipschitz
with L_s = sum_k kappa_k dt w_k and
L_C = sum_j (L_j P_(j+1) + phi_j sum_(k>j) L_k) (P_j = sum_(k>=j) phi_k);
on [a, b] each is at most (value(a) + value(b) + L (b - a)) / 2. Cover
[0, R] from 0 by dyadic subdivision down to R 2^-30 (R slightly above the
largest floating crossing of the three forms); the certified margin is
the covered prefix. Upper end: an enclosed failure, a rational offset
where lower enclosures violate the form with the upper budget. No
monotonicity in x is used.

Trajectory class: relaxation of qrobustness.berberich.CircuitTrajectory
with enclosed half-spreads w_k, ||[H_k, Hhat_k]||_2, exact rational
remainder coefficients rho_k, and window Gram bounds from enclosed piece
midpoints (q = 8, certify_new_methods.pieces), in ball arithmetic. Bounds
are nondecreasing in m, so a certified m certifies every smaller one; m
is bisected over dyadic rationals. Only lower ends are reported.

Forms: 'trace' (theorem as stated, C + s <= sin beta), 'pf' (eigenphase
arc from the proof, s + 2 asin(C/2) <= beta, average budget), 'wc' (same
with worst-case budget). beta = arccos F_T - arccos F_lo, F_lo the
enclosed nominal trace or worst-case amplitude.

Comparators: Choi and worst-case static sensitivity-aware radii and
trajectory-box radii (certify_new_methods.ray_coefficients and
box_coefficients on the same pieces; radii are lower ends from upper
coefficient ends, which are written too); old interval-wise trajectory
margin (berberich.margin, 'independent', centred; closed form with
enclosed half-spreads); and, from the enclosed surveys, M_lo, Mwc_lo,
rfs_lo/hi and rfswc_lo/hi (cnot-enclosed/cnot_margins,
multiparameter-margin-enclosed/rays e0, e1, e2,
scaling-enclosed/scaling4q_margins). Ratios are of certified lower ends,
rounded down.

Writes results/circuit-bound-enclosed/circuit_<ensemble>_0.999.csv and
check_circuit_<ensemble>_0.999.json (floating against enclosed, ratio
statistics per structure, rows where the circuit bound certifies more).

Each row is three parts (static covers; average-case trajectory, chord
and Choi box; worst-case box). Finished parts are pickled under --cache
(default build/circuit-bound-cache), keyed by a digest of the part code
(this script up to its output section, and the modules it reads) and the
part's floating inputs. A rerun skips cached parts and prints a progress
line as each part finishes. --fresh ignores the cache.

Every part runs by default. SKIP can exclude a part for one ensemble;
the columns of that part and the ratios they feed then stay empty and
appear under "skipped" in the check report. --all-parts still runs an
excluded part. The four-qubit worst-case box was skipped before:
pairwise spectral norms of 16 x 16 commutators, summed as exact
rationals whose denominators grew, took hours per row. eig_bounds now
rounds outward to binary rationals (_dyadic), which stops that growth.

Usage: <flint python> scripts/certify_circuit_bound.py [ensemble ...]
       [--workers N] [--controllers N] [--results DIR] [--cache DIR] [--fresh]
       [--all-parts]
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import importlib.metadata  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/src")]

import numpy as np  # noqa: E402
from flint import acb, acb_mat, arb, ctx  # noqa: E402
from scipy.linalg import eigh  # noqa: E402

import certify_new_methods as cnm  # noqa: E402
import certify_surveys as cs  # noqa: E402
import xqrm_certify as xc  # noqa: E402
from qrobustness.kosut import spectral_centre  # noqa: E402
from xqrm_enclosures import angular_budget, ball  # noqa: E402

THRESHOLD = Fraction(999, 1000)
ENSEMBLES = ("threeq", "cnot", "scaling4q")
PRECISION = {"threeq": 192, "cnot": 192, "scaling4q": 256}
STRUCTURES = {
    "threeq": ("H0", "H1", "H2"),
    "cnot": ("H0", "X1", "X2"),
    "scaling4q": ("H0", "X1", "X2", "X3", "X4"),
}
#: Pieces per interval (chord, box and window Gram data).
Q = 8
DIGITS = 17
#: Depth of the dyadic cover of a static ray: segments down to R 2^-DEPTH.
DEPTH = 30
#: Thin evaluations allowed per task (both rays, all three forms).
MAX_EVALS = 6000
#: Relative resolution of the trajectory bisection.
TV_REL = Fraction(1, 1 << 40)
FORMS = ("trace", "pf", "wc")
STATIC_COLS = {"trace": "MB_static", "pf": "MB_static_pf", "wc": "MB_static_wc"}
TV_COLS = {"trace": "MB_tv", "pf": "MB_tv_pf", "wc": "MB_tv_wc"}
RES = ROOT / "results"
OUT = RES / "circuit-bound-enclosed"
FLOAT = RES / "circuit-bound-python"


def set_results(path):
    """Read and write under ``path`` instead of results/ (main process)."""
    global OUT, RES, FLOAT
    RES = Path(path)
    OUT = RES / "circuit-bound-enclosed"
    FLOAT = RES / "circuit-bound-python"


# ---------------------------------------------------------------------------
# Norm enclosures in ball arithmetic
# ---------------------------------------------------------------------------


def _q(value):
    """Exact Fraction of an exact (zero-radius) arb."""
    return xc.lower(value)


#: Significant bits kept when a bound is rounded outward to a binary
#: rational. The count sits above every working precision used here.
ROUND_BITS = 320


def _dyadic(x, up):
    """x rounded outward, up or down, to ROUND_BITS significant bits.

    eig_bounds divides by 1 -+ e and leaves an odd denominator of a few
    hundred bits. The worst-case box adds one such bound per pair of
    pieces (about 3e5 pairs for the four-qubit chain). Exact sums of
    those bounds grow a common denominator with every term; that growth,
    rather than the norms, made each four-qubit row take hours. Binary
    rationals keep the sums small. Rounding only loosens a bound, by a
    relative 2^-(ROUND_BITS-1).
    """
    d = x.denominator
    if d & (d - 1) == 0:
        return x
    e = ROUND_BITS - (abs(x.numerator).bit_length() - d.bit_length())
    scaled = x * 2**e if e >= 0 else x / 2**-e
    n = scaled.__ceil__() if up else scaled.__floor__()
    return Fraction(n, 2**e) if e >= 0 else Fraction(n * 2**-e)


def _sqrt_hi(total):
    """Rational upper bound on the square root of an arb (may straddle 0)."""
    if not total.is_finite():
        raise ArithmeticError("non-finite ball")
    up = total.upper()
    if not up > 0:
        return Fraction(0)
    return _q(up.sqrt().upper())


def _sq_sum(m):
    return sum((v.real * v.real + v.imag * v.imag for v in m.entries()), arb(0))


def fro_hi(m):
    """Upper bound on ||M||_F."""
    return _sqrt_hi(_sq_sum(m))


def _eigenbasis(k):
    """Floating eigenbasis of the Hermitian part of a ball matrix, exact."""
    kf = xc.midpoint(k)
    w, q = eigh(0.5 * (kf + kf.conj().T))
    return w, q, acb_mat(q.tolist())


def eig_bounds(k):
    """Rational (lambda_min lower, lambda_max upper) of a Hermitian ball matrix.

    Ostrowski: B = Q' (K - c I) Q, e >= ||Q'Q - I||_F < 1/2; eigenvalues of
    B are theta_i lambda_i(K - c I), theta_i in [1 - e, 1 + e]; Gershgorin
    discs of B enclose those of B.
    """
    n = k.nrows()
    if all(v.is_zero() for v in k.entries()):
        return Fraction(0), Fraction(0)
    w, _, qm = _eigenbasis(k)
    c = Fraction(float(0.5 * (w[0] + w[-1])))
    eye = xc.identity(n)
    qh = qm.conjugate().transpose()
    b = qh * (k - ball(c) * eye) * qm
    e = fro_hi(qh * qm - eye)
    if not e < Fraction(1, 2):
        f = fro_hi(k)
        return -f, f
    lo_b = hi_b = None
    for i in range(n):
        rad = abs(b[i, i].imag)
        for j in range(n):
            if j != i:
                rad += abs(b[i, j])
        d = b[i, i].real
        lo_i = _q((d - rad).lower())
        hi_i = _q((d + rad).upper())
        lo_b = lo_i if lo_b is None else min(lo_b, lo_i)
        hi_b = hi_i if hi_b is None else max(hi_b, hi_i)
    hi = hi_b / (1 - e) if hi_b >= 0 else hi_b / (1 + e)
    lo = lo_b / (1 - e) if lo_b <= 0 else lo_b / (1 + e)
    return _dyadic(lo + c, up=False), _dyadic(hi + c, up=True)


def spec_hi(k):
    """Upper bound on ||K||_2, K Hermitian."""
    lo, hi = eig_bounds(k)
    return max(-lo, hi, Fraction(0))


def half_spread_hi(k):
    lo, hi = eig_bounds(k)
    return max(Fraction(0), (hi - lo) / 2)


def _rayleigh(k, v):
    p = acb_mat([[complex(z)] for z in v])
    ph = p.conjugate().transpose()
    return (ph * k * p)[0, 0].real / (ph * p)[0, 0].real


def half_spread_interval(k):
    """(lower, upper) of the half-spread of a Hermitian ball matrix."""
    up = half_spread_hi(k)
    if up == 0:
        return Fraction(0), Fraction(0)
    _, q, _ = _eigenbasis(k)
    low = (_rayleigh(k, q[:, -1]) - _rayleigh(k, q[:, 0])) / 2
    return max(Fraction(0), _q(low.lower())), up


def spec_interval(k):
    """(lower, upper) of ||K||_2 for a Hermitian ball matrix."""
    up = spec_hi(k)
    if up == 0:
        return Fraction(0), Fraction(0)
    w, q, _ = _eigenbasis(k)
    top = int(np.argmax(np.abs(w)))
    return max(Fraction(0), _q(abs(_rayleigh(k, q[:, top])).lower())), up


def comm_spec_hi(a, b):
    return spec_hi(acb(0, 1) * (a * b - b * a))


def comm_fro_hi(a, b):
    return fro_hi(a * b - b * a)


# The chord and box routines of certify_new_methods run with these
# enclosures (the same quantities, without per-entry rational conversions).
cnm.fro_hi = fro_hi
cnm.spec_hi = spec_hi
cnm.half_spread_hi = half_spread_hi
cnm.comm_spec_hi = comm_spec_hi
cnm.comm_fro_hi = comm_fro_hi


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def model(name, index):
    """(target, hams, {structure: list}, dt) at the current precision."""
    if name == "threeq":
        h, stored, ctrls = cs.threeq_model()
        c = ctrls[index]
        hams, structs = cs._threeq_hams(h, c)
        return (
            xc.Target(stored),
            hams,
            dict(zip(STRUCTURES[name], structs, strict=True)),
            c["dt"],
        )
    if name == "cnot":
        h0, x1, x2, cnot = cs.cnot_model()
        c = cs.read_cnot_controllers()[index]
        u1 = [ball(v) for v in c["u"][0]]
        u2 = [ball(v) for v in c["u"][1]]
        hams = [h0 + a * x1 + b * x2 for a, b in zip(u1, u2, strict=True)]
        structs = {
            "H0": [h0] * 20,
            "X1": [a * x1 for a in u1],
            "X2": [b * x2 for b in u2],
        }
        return xc.Target(cnot), hams, structs, Fraction(1, 5)
    if name == "scaling4q":
        h0, xs, stored = cs.scaling_model()
        c = cs.read_scaling_controllers()[index]
        us = [[ball(v) for v in row] for row in c["u"]]
        hams = []
        for k in range(96):
            hk = h0
            for j in range(4):
                hk = hk + us[j][k] * xs[j]
            hams.append(hk)
        structs = {"H0": [h0] * 96}
        for j in range(4):
            structs[f"X{j + 1}"] = [us[j][k] * xs[j] for k in range(96)]
        return xc.Target(stored), hams, structs, Fraction(1, 4)
    raise ValueError(name)


def count(name):
    if name == "threeq":
        return len(cs.threeq_model()[2])
    if name == "cnot":
        return len(cs.read_cnot_controllers())
    return len(cs.read_scaling_controllers())


# ---------------------------------------------------------------------------
# Static class
# ---------------------------------------------------------------------------


class StaticCircuit:
    """Thin enclosures of (C, s) at rational offsets and their Lipschitz bounds."""

    def __init__(self, hams, structs, dt, prefix):
        self.n = hams[0].nrows()
        self.dt = Fraction(dt)
        self.hams = hams
        eye = xc.identity(self.n)
        cache = {}
        self.A, self.w = [], []
        for s in structs:
            key = id(s)
            if key not in cache:
                mu = Fraction(spectral_centre(xc.midpoint(s)))
                a = s - ball(mu) * eye if mu else s
                cache[key] = (a, spec_hi(a))
            self.A.append(cache[key][0])
            self.w.append(cache[key][1])
        minus_i = acb(0, -1)
        self.ubar_h = [xc.adjoint((minus_i * ball(self.dt) * h).exp()) for h in hams]
        self.prefix = prefix
        self.prefix_h = [xc.adjoint(v) for v in prefix]
        self.evals = 0

    def _log(self, w):
        """Principal logarithm of a ball unitary near I (series with tail)."""
        n = self.n
        eye = xc.identity(n)
        e = w - eye
        r = fro_hi(e)
        if not r <= Fraction(1, 2):
            raise ArithmeticError("interval error unitary too far from I")
        if r == 0:
            return acb_mat(n, n)
        limit = Fraction(1, 1 << (ctx.prec + 8))
        terms = 1
        while r ** (terms + 1) / ((terms + 1) * (1 - r)) >= limit:
            terms += 1
        tail = r ** (terms + 1) / ((terms + 1) * (1 - r))
        p = eye / terms
        for j in range(terms - 1, 0, -1):
            p = eye / j - e * p
        out = e * p
        rad = ball(tail) * arb(0, 1)  # the ball [-tail, tail]
        err = acb(rad, rad)
        return acb_mat([[out[i, j] + err for j in range(n)] for i in range(n)])

    def terms(self, x):
        """Rational enclosures (C_lo, C_hi, s_lo, s_hi) at offset x."""
        self.evals += 1
        x = Fraction(x)
        minus_i = acb(0, -1)
        gs = []
        for k, h in enumerate(self.hams):
            u1 = (minus_i * ball(self.dt) * (h + ball(x) * self.A[k])).exp()
            g = acb(0, 1) * self._log(self.ubar_h[k] * u1)
            gs.append(self.prefix_h[k] * g * self.prefix[k])
        later = acb_mat(self.n, self.n)
        c_lo = c_hi = Fraction(0)
        for g in reversed(gs):
            lo, hi = spec_interval(acb(0, 1) * (g * later - later * g))
            c_lo += lo / 2
            c_hi += hi / 2
            later = later + g
        s_lo, s_hi = half_spread_interval(later)
        return c_lo, c_hi, s_lo, s_hi

    def lipschitz(self, b):
        """Upper bounds (L_C, L_s) for offsets |x| <= b."""
        b = Fraction(b)
        pi_lo = xc.lower(arb.pi())
        phis, ls = [], []
        for w in self.w:
            phi = b * self.dt * w
            if phi == 0:
                kappa = Fraction(1)
            else:
                if not phi < pi_lo:
                    raise ArithmeticError("phase bound reaches pi")
                pb = ball(phi)
                kappa = xc.upper(pb / pb.sin())
            phis.append(phi)
            ls.append(kappa * self.dt * w)
        l_c = Fraction(0)
        p_later = l_later = Fraction(0)
        for phi, lk in zip(reversed(phis), reversed(ls), strict=True):
            l_c += lk * p_later + phi * l_later
            p_later += phi
            l_later += lk
        return l_c, sum(ls)


class Criterion:
    """One certificate form with its enclosed budget [beta_lo, beta_hi]."""

    def __init__(self, form, beta_lo, beta_hi):
        self.form = form
        self.beta_lo, self.beta_hi = beta_lo, beta_hi
        self.ok = beta_lo > 0 and beta_hi <= xc.lower(arb.pi() / 2)
        if form == "trace":
            self.target_lo = xc.lower(ball(beta_lo).sin())
            self.target_hi = xc.upper(ball(beta_hi).sin())

    def safe(self, c_hi, s_hi):
        """Upper ends certify the budget."""
        if not self.ok:
            return False
        if self.form == "trace":
            return c_hi + s_hi <= self.target_lo
        if c_hi > 2:
            return False
        return s_hi + xc.upper(2 * (ball(c_hi) / 2).asin()) <= self.beta_lo

    def unsafe(self, c_lo, s_lo):
        """Lower ends already violate the largest possible budget."""
        if self.form == "trace":
            return c_lo + s_lo > self.target_hi
        if c_lo >= 2:
            return True
        return s_lo + xc.lower(2 * (ball(c_lo) / 2).asin()) > self.beta_hi


def cover_ray(circ, sign, ref, crits, guides):
    """Certified prefix, enclosed failure and status of one ray per form."""
    cache = {Fraction(0): (Fraction(0),) * 4}

    def at(t):
        if t not in cache:
            cache[t] = circ.terms(sign * t)
        return cache[t]

    def segment(a, b, crit):
        ca, cb = at(a), at(b)
        l_c, l_s = circ.lipschitz(b)
        h = b - a
        return crit.safe((ca[1] + cb[1] + l_c * h) / 2, (ca[3] + cb[3] + l_s * h) / 2)

    out = {}
    min_len = ref / (1 << DEPTH)
    for name, crit in crits.items():
        end = Fraction(0)
        status = "covered"
        base = Fraction(0)
        while status == "covered" and crit.ok:
            stack = [(base, base + ref)]
            while stack:
                if circ.evals > MAX_EVALS:
                    status = "capped"
                    break
                a, b = stack.pop()
                if segment(a, b, crit):
                    end = b
                    continue
                if b - a <= min_len:
                    status = "stopped"
                    break
                mid = (a + b) / 2
                stack.append((mid, b))
                stack.append((a, mid))
            base += ref
        upper = None
        guide = Fraction(guides[name])
        for rel in (30, 24, 16, 8, 4):
            t = xc.ceil_grid(guide * (1 + Fraction(1, 1 << rel)))
            if t <= end:
                continue
            c_lo, _, s_lo, _ = at(t)
            if crit.unsafe(c_lo, s_lo):
                upper = t
                break
        out[name] = (end, upper, status)
    return out


# ---------------------------------------------------------------------------
# Trajectory class
# ---------------------------------------------------------------------------


def _within_remainder(w, c, dt):
    """Exact rational rho of qrobustness.berberich._within_remainder."""
    if w == 0 or c == 0:
        return Fraction(0)
    t_star = w / c
    if t_star >= dt:
        return w * c * dt**3 / 6
    return w * c * (dt * t_star**2 / 2 - t_star**3 / 3) + w * w * (dt - t_star) ** 2 / 2


def trajectory_data(hams, structs, dt, ps):
    """Enclosed coefficients of berberich.CircuitTrajectory (upper bounds)."""
    dt = Fraction(dt)
    tau = len(hams)
    cache = {}
    w, comm = [], []
    for h, s in zip(hams, structs, strict=True):
        key = id(s)
        if key not in cache:
            cache[key] = half_spread_hi(s)
        w.append(cache[key])
        comm.append(comm_spec_hi(h, s))
    rho = [_within_remainder(wk, ck, dt) for wk, ck in zip(w, comm, strict=True)]
    count_p = len(ps)
    v = acb_mat([[ball(p["h"]) * z for z in p["mid"].entries()] for p in ps])
    gram = v * v.conjugate().transpose()
    absg = [
        [_q(abs(gram[i, j].real).upper()) for j in range(count_p)]
        for i in range(count_p)
    ]
    # main[a] = sum_(i, j >= a) |gram_ij| (Gram matrix symmetric).
    main = [Fraction(0)] * (count_p + 1)
    for a in range(count_p - 1, -1, -1):
        main[a] = main[a + 1] + absg[a][a] + 2 * sum(absg[a][a + 1 :])
    slope = [Fraction(0)] * (count_p + 1)
    norms = [Fraction(0)] * (count_p + 1)
    for a in range(count_p - 1, -1, -1):
        slope[a] = slope[a + 1] + ps[a]["c_fro"] * ps[a]["h"] ** 2
        norms[a] = norms[a + 1] + ps[a]["fro"] * ps[a]["h"]
    q = count_p // tau
    tris = [Fraction(0)] * (tau + 1)
    for k in range(tau - 1, -1, -1):
        tris[k] = tris[k + 1] + dt * w[k]
    a_suffix = []
    a_gram = None
    for j in range(tau + 1):
        i = j * q
        g = _sqrt_hi(ball(main[i] / 2 + slope[i] * norms[i] / 4))
        if j == 0:
            a_gram = g
        a_suffix.append(Fraction(0) if j == tau else min(tris[j], g))
    return {
        "dt": dt,
        "w": w,
        "rho": rho,
        "a_suffix": a_suffix,
        "a_gram": a_gram,
        "a_tri": tris[0],
    }


def trajectory_terms(data, m):
    """Upper bounds (C, s) of the relaxation at the rational m (None past pi)."""
    m = Fraction(m)
    dt = data["dt"]
    pi_lo = xc.lower(arb.pi())
    phis, rs = [], []
    for wk, rk in zip(data["w"], data["rho"], strict=True):
        phi = m * dt * wk
        if not phi < pi_lo:
            return None
        if phi == 0:
            kappa = Fraction(1)
        else:
            pb = ball(phi)
            kappa = xc.upper(pb / pb.sin())
        phis.append(phi)
        rs.append(kappa * m * m * rk)
    tau = len(phis)
    p_suf = [Fraction(0)] * (tau + 1)
    r_suf = [Fraction(0)] * (tau + 1)
    for k in range(tau - 1, -1, -1):
        p_suf[k] = p_suf[k + 1] + phis[k]
        r_suf[k] = r_suf[k + 1] + rs[k]
    a = data["a_suffix"]
    comm = sum(
        phis[j] * min(p_suf[j + 1], m * a[j + 1] + r_suf[j + 1]) for j in range(tau)
    )
    return comm, min(p_suf[0], m * a[0] + r_suf[0])


def trajectory_margin(data, crit, guide):
    """Largest dyadic m certified by the relaxation (bisection; monotone)."""

    def safe(m):
        t = trajectory_terms(data, m)
        return t is not None and crit.safe(*t)

    if not crit.ok:
        return Fraction(0)
    lo = Fraction(0)
    hi = xc.ceil_grid(Fraction(guide) * (1 + Fraction(1, 1 << 20)))
    while safe(hi):
        lo, hi = hi, 2 * hi
    while hi - lo > TV_REL * hi:
        mid = xc.floor_grid((lo + hi) / 2)
        if mid <= lo:
            break
        if safe(mid):
            lo = mid
        else:
            hi = mid
    return lo


def old_independent(w, dt, budget_lo):
    """Lower end of berberich.margin('independent', centred) from w uppers."""
    if budget_lo <= 0:
        return Fraction(0)
    tau = len(w)
    w_max, w_mean = max(w), sum(w) / tau
    a = ball(Fraction(tau * (tau - 1), 2) * (dt * w_max) ** 2)
    b = ball(tau * dt * w_mean)
    s = ball(budget_lo).sin()
    return xc.lower(2 * s / (b + (b * b + 4 * a * s).sqrt()))


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


def _float_rows(name):
    with (FLOAT / f"circuit_{name}_0.999.csv").open() as f:
        return {(int(r["controller"]), r["structure"]): r for r in csv.DictReader(f)}


#: The parts of one (ensemble, controller, structure) row, run as separate
#: tasks: the static covers, the average-case trajectory and chord data with
#: the Choi box, and the worst-case box (its pairwise spectral norms
#: dominate the four-qubit cost: about 3e5 pairs per row).
PARTS = ("static", "avg", "wc")


def _setup(name, index, structure):
    """Model, prefix propagators, enclosed fidelities and the three criteria."""
    target, hams, structs, dt = model(name, index)
    structs = structs[structure]
    n = hams[0].nrows()
    u = xc.identity(n)
    prefix = []
    minus_i = acb(0, -1)
    for h in hams:
        prefix.append(u)
        u = (minus_i * ball(dt) * h).exp() * u
    f_lo, f_hi = xc.amplitude_interval(target, u)
    wcase = xc.worst_case_interval(target, u, f_hi)
    if not (f_lo > THRESHOLD and wcase.lower > THRESHOLD):
        raise ArithmeticError("nominal enclosure not above the threshold")
    beta = (
        xc.lower(angular_budget(f_lo, THRESHOLD)),
        xc.upper(angular_budget(f_hi, THRESHOLD)),
    )
    beta_wc = (
        xc.lower(angular_budget(wcase.lower, THRESHOLD)),
        xc.upper(angular_budget(wcase.upper, THRESHOLD)),
    )
    crits = {
        "trace": Criterion("trace", *beta),
        "pf": Criterion("spectral", *beta),
        "wc": Criterion("spectral", *beta_wc),
    }
    return hams, structs, dt, prefix, (f_lo, wcase.lower), beta, beta_wc, crits


def _part_static(name, structure, floats, setup):
    hams, structs, dt, prefix, (f_lo, fwc_lo), beta, beta_wc, crits = setup
    row = {
        "F_lo": f_lo,
        "Fwc_lo": fwc_lo,
        "budget_lo": beta[0],
        "budget_wc_lo": beta_wc[0],
    }
    circ = StaticCircuit(hams, structs, dt, prefix)
    rays = {}
    for sign, tag in ((1, "plus"), (-1, "minus")):
        guides = {k: float(floats[f"{STATIC_COLS[k]}_{tag}"]) for k in FORMS}
        ref = xc.ceil_grid(Fraction(max(guides.values())) * (1 + Fraction(1, 1 << 16)))
        rays[tag] = cover_ray(circ, sign, ref, crits, guides)
    for k in FORMS:
        col = STATIC_COLS[k]
        lo_p, hi_p, st_p = rays["plus"][k]
        lo_m, hi_m, st_m = rays["minus"][k]
        ups = [v for v in (hi_p, hi_m) if v is not None]
        row[f"{col}_lo"] = min(lo_p, lo_m)
        row[f"{col}_hi"] = min(ups) if ups else None
        row[f"{col}_plus_lo"] = lo_p
        row[f"{col}_minus_lo"] = lo_m
        row[f"{col}_status"] = f"{st_p}/{st_m}"
    row["MB_static_n"] = circ.evals
    return row


def _part_avg(name, structure, floats, setup):
    hams, structs, dt, _prefix, _f, beta, beta_wc, crits = setup
    n = hams[0].nrows()
    ps = cnm.pieces(hams, structs, dt, Q)
    data = trajectory_data(hams, structs, dt, ps)
    row = {}
    for k in FORMS:
        col = TV_COLS[k]
        row[f"{col}_lo"] = trajectory_margin(data, crits[k], floats[col])
    row["tv_agram_hi"] = data["a_gram"]
    row["tv_atri_hi"] = data["a_tri"]
    row["MB_ind_old_lo"] = old_independent(data["w"], Fraction(dt), beta[0])
    path, a, b, _ = cnm.ray_coefficients(ps, n, worst=False)
    path_wc, a_wc, b_wc, _ = cnm.ray_coefficients(ps, n, worst=True)
    bpath, b_a, b_b = cnm.box_coefficients(ps, n, worst=False)
    row.update(
        {
            "chord_path_hi": path,
            "chord_a_hi": a,
            "chord_b_hi": b,
            "r_chord_lo": cnm.radius_lo(beta[0], path, a, b),
            "chord_path_wc_hi": path_wc,
            "chord_a_wc_hi": a_wc,
            "chord_b_wc_hi": b_wc,
            "r_chord_wc_lo": cnm.radius_lo(beta_wc[0], path_wc, a_wc, b_wc),
            "box_path_hi": bpath,
            "box_A_hi": b_a,
            "box_B_hi": b_b,
            "box_chord_lo": cnm.radius_lo(beta[0], bpath, b_a, b_b),
        }
    )
    return row


def _part_wc(name, structure, floats, setup):
    hams, structs, dt, _prefix, _f, _beta, beta_wc, _crits = setup
    n = hams[0].nrows()
    ps = cnm.pieces(hams, structs, dt, Q)
    bpath_wc, b_a_wc, b_b_wc = cnm.box_coefficients(ps, n, worst=True)
    return {
        "box_path_wc_hi": bpath_wc,
        "box_A_wc_hi": b_a_wc,
        "box_B_wc_hi": b_b_wc,
        "box_chord_wc_lo": cnm.radius_lo(beta_wc[0], bpath_wc, b_a_wc, b_b_wc),
    }


PART_FNS = {"static": _part_static, "avg": _part_avg, "wc": _part_wc}


def task(item):
    """One part of one row: (key, part, columns, seconds)."""
    name, index, structure, part, floats = item
    t0 = time.time()
    with ctx.workprec(PRECISION[name]):
        setup = _setup(name, index, structure)
        cols = PART_FNS[part](name, structure, floats, setup)
    return (name, index, structure), part, cols, round(time.time() - t0, 1)


#: (column, numerator, denominator): ratios of certified lower ends.
RATIOS = (
    ("M_over_MBs", "M_lo", "MB_static_lo"),
    ("rfs_over_MBs", "rfs_lo", "MB_static_lo"),
    ("rchord_over_MBs", "r_chord_lo", "MB_static_lo"),
    ("rfs_over_MBtv", "rfs_lo", "MB_tv_lo"),
    ("boxchord_over_MBtv", "box_chord_lo", "MB_tv_lo"),
    ("M_over_MBspf", "M_lo", "MB_static_pf_lo"),
    ("rfs_over_MBspf", "rfs_lo", "MB_static_pf_lo"),
    ("rchord_over_MBspf", "r_chord_lo", "MB_static_pf_lo"),
    ("rfs_over_MBtvpf", "rfs_lo", "MB_tv_pf_lo"),
    ("boxchord_over_MBtvpf", "box_chord_lo", "MB_tv_pf_lo"),
    ("Mwc_over_MBswc", "Mwc_lo", "MB_static_wc_lo"),
    ("rfswc_over_MBswc", "rfswc_lo", "MB_static_wc_lo"),
    ("rchordwc_over_MBswc", "r_chord_wc_lo", "MB_static_wc_lo"),
    ("rfswc_over_MBtvwc", "rfswc_lo", "MB_tv_wc_lo"),
    ("boxchordwc_over_MBtvwc", "box_chord_wc_lo", "MB_tv_wc_lo"),
    ("MBtv_over_MBindold", "MB_tv_lo", "MB_ind_old_lo"),
)

RATIO_COLS = frozenset(r[0] for r in RATIOS)


def _is_lower(key):
    """Lower ends and ratios are rounded down, everything else up."""
    return key.endswith("_lo") or key in RATIO_COLS


#: Exact rationals longer than this are rounded outward before caching.
COMPACT_BITS = 4096
COMPACT_PRECISION = 256


def compact(cols):
    """Round very long exact rationals outward to a dyadic at 256 bits.

    Worst-case box coefficient B is an exact sum over all piece pairs, with
    denominators of millions of bits; unpickling renormalises by gcd and
    took about 47 s. Lower ends round down, everything else up (_is_lower),
    as _fmt does for the CSV, so the rounding is sound and changes no
    written digit beyond what _fmt does.
    """
    out = {}
    with ctx.workprec(COMPACT_PRECISION):
        for k, v in cols.items():
            if isinstance(v, Fraction) and (
                max(v.numerator.bit_length(), v.denominator.bit_length()) > COMPACT_BITS
            ):
                b = ball(v)
                v = xc.lower(b) if _is_lower(k) else xc.upper(b)
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Comparators from the enclosed surveys, ratios, output
# ---------------------------------------------------------------------------

SURVEY = {
    "threeq": (
        "multiparameter-margin-enclosed/rays_0.999.csv",
        "ray",
        {"e0": "H0", "e1": "H1", "e2": "H2"},
    ),
    "cnot": ("cnot-enclosed/cnot_margins_0.999.csv", "structure", None),
    "scaling4q": ("scaling-enclosed/scaling4q_margins_0.999.csv", "structure", None),
}
SURVEY_COLS = ("M_lo", "Mwc_lo", "rfs_lo", "rfs_hi", "rfswc_lo", "rfswc_hi")

#: Parts not run by default, per ensemble (see the module docstring), with
#: the columns each part writes.
SKIP: dict[str, tuple[str, ...]] = {}
PART_COLUMNS = {
    "wc": ("box_path_wc_hi", "box_A_wc_hi", "box_B_wc_hi", "box_chord_wc_lo"),
}


def attach_survey(name, rows):
    rel, key, names = SURVEY[name]
    survey = {}
    with (RES / rel).open() as f:
        for r in csv.DictReader(f):
            s = r[key] if names is None else names.get(r[key])
            if s is not None:
                survey[(int(r["controller"]), s)] = r
    for row in rows:
        r = survey[(row["controller"], row["structure"])]
        for col in SURVEY_COLS:
            row[col] = Fraction(r[col]) if r[col] else None
        for col, num, den in RATIOS:
            d = row[den]
            row[col] = row[num] / d if d and row[num] is not None else None


def _fmt(key, value):
    if value is None:
        return ""
    if isinstance(value, Fraction):
        # Round outward to a dyadic first: exact sums can carry huge
        # denominators, which the decimal conversion would expand.
        if _is_lower(key):
            return xc.decimal_down(xc.lower(ball(value)), DIGITS)
        return xc.decimal_up(xc.upper(ball(value)), DIGITS)
    return value


#: Sources whose change invalidates a cached task. Of this script only the
#: part computation counts (_computation_source).
CODE = (
    Path(__file__).resolve(),
    ROOT / "scripts/certify_new_methods.py",
    ROOT / "scripts/certify_surveys.py",
    ROOT / "scripts/xqrm_certify.py",
    ROOT / "scripts/xqrm_enclosures.py",
    ROOT / "scripts/_drivers.py",
)

#: Model inputs of the three ensembles.
MODEL_INPUTS = (
    ROOT / "data/controllers/problem9_tf15_K32_quasi-newton/problem9.mat",
    ROOT / "data/controllers/problem9_tf15_K32_quasi-newton/controllers.csv",
    ROOT / "data/controllers/cnot_tf4_K20_lbfgs/controllers.csv",
    ROOT / "data/controllers/chain4q_tf24_K96_lbfgs/problem.npz",
    ROOT / "data/controllers/chain4q_tf24_K96_lbfgs/controllers.csv",
)

QROBUSTNESS = ROOT / "python/src/qrobustness"


#: The first line of this script's output section. Nothing below it
#: changes what a part computes.
OUTPUT_MARKER = "# Comparators from the enclosed surveys, ratios, output\n"


def _computation_source():
    """This script from the end of its docstring to OUTPUT_MARKER."""
    import ast  # here, not at the top: the top is part of the digest

    src = Path(__file__).resolve().read_text(encoding="ascii")
    if src.count(OUTPUT_MARKER) != 1:
        raise SystemExit(f"ERROR: {OUTPUT_MARKER.strip()!r} must occur once")
    doc_end = ast.parse(src).body[0].end_lineno
    head = src.split(OUTPUT_MARKER)[0]
    return "".join(head.splitlines(keepends=True)[doc_end:]).encode("ascii")


def code_digest():
    h = hashlib.sha256()
    h.update(_computation_source())
    for path in CODE[1:]:
        h.update(path.read_bytes())
    for path in MODEL_INPUTS:
        h.update(path.read_bytes())
    for path in sorted(QROBUSTNESS.glob("*.py")):
        h.update(path.read_bytes())
    h.update(importlib.metadata.version("python-flint").encode("ascii"))
    return h.hexdigest()


def cache_path(cache, digest, item):
    name, index, structure, part, floats = item
    h = hashlib.sha256(digest.encode("ascii"))
    h.update(json.dumps(floats, sort_keys=True).encode("ascii"))
    stem = f"{name}_{index + 1:03d}_{structure}_{part}"
    return cache / f"{stem}_{h.hexdigest()[:16]}.pkl"


def cached_task(job):
    """Run one part, pickle its result, and return the pickle's path.

    Columns stay on disk: a worst-case box part holds exact rationals of
    about 2 MB; returning them through the pool result pipe made the main
    process the bottleneck while most workers waited to hand over.
    """
    item, path = job
    key, part, cols, secs = task(item)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_bytes(pickle.dumps((key, part, compact(cols), secs)))
    os.replace(tmp, path)
    return key, part, path, secs


def _columns(stored):
    """The columns of a finished part, read from its pickle when needed."""
    if isinstance(stored, Path):
        return pickle.loads(stored.read_bytes())[2]
    return stored


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(k, v) for k, v in r.items()})


def _stats(values):
    v = sorted(float(x) for x in values)
    return {"n": len(v), "median": statistics.median(v), "min": v[0], "max": v[-1]}


def check(name, rows, floats):
    out = {"ensemble": name, "rows": len(rows)}
    pairs = (
        ("MB_static_lo", "MB_static"),
        ("MB_static_pf_lo", "MB_static_pf"),
        ("MB_static_wc_lo", "MB_static_wc"),
        ("MB_tv_lo", "MB_tv"),
        ("MB_tv_pf_lo", "MB_tv_pf"),
        ("MB_tv_wc_lo", "MB_tv_wc"),
        ("MB_ind_old_lo", "MB_ind_old"),
        ("r_chord_lo", "r_chord"),
        ("r_chord_wc_lo", "r_chord_wc"),
        ("box_chord_lo", "box_chord"),
        ("box_chord_wc_lo", "box_chord_wc"),
    )
    comp = {}
    for enc, flo in pairs:
        rel = []
        for r in rows:
            if r[enc] is None:
                continue
            f = float(floats[(r["controller"], r["structure"])][flo])
            rel.append(float(r[enc]) / f - 1.0 if f else 0.0)
        if rel:
            comp[enc] = {"rel_diff_min": min(rel), "rel_diff_max": max(rel)}
    out["enclosed_over_float_minus_1"] = comp
    brackets = {}
    for col in STATIC_COLS.values():
        widths = [
            float(r[f"{col}_hi"] / r[f"{col}_lo"] - 1)
            for r in rows
            if r[f"{col}_hi"] is not None and r[f"{col}_lo"]
        ]
        brackets[col] = {
            "with_upper": len(widths),
            "rel_width_max": max(widths) if widths else None,
            "status": sorted({r[f"{col}_status"] for r in rows}),
        }
    out["static_brackets"] = brackets
    ratios = {}
    for col, _num, _den in RATIOS:
        per = {}
        for s in STRUCTURES[name]:
            sel = [r for r in rows if r["structure"] == s and r[col] is not None]
            if not sel:
                continue
            st = _stats(r[col] for r in sel)
            st["below_one"] = [r["controller"] for r in sel if r[col] < 1]
            per[s] = st
        ratios[col] = per
    out["ratios"] = ratios
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ensembles", nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--controllers", type=int, default=0)
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results",
        help="results tree to read and write (default: %(default)s)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "build/circuit-bound-cache",
        help="pickles of finished parts (default: %(default)s)",
    )
    parser.add_argument("--fresh", action="store_true", help="ignore the cache")
    parser.add_argument(
        "--all-parts",
        action="store_true",
        help=f"also run the parts skipped by default {SKIP}",
    )
    args = parser.parse_args()
    bad = [e for e in args.ensembles if e not in ENSEMBLES]
    if bad:
        parser.error(f"unknown ensembles {bad}; choose from {ENSEMBLES}")
    set_results(args.results)
    names = args.ensembles or list(ENSEMBLES)
    keys, floats = [], {}
    for name in names:
        floats[name] = _float_rows(name)
        n = count(name)
        if args.controllers:
            n = min(n, args.controllers)
        keys += [(name, i, s) for i in range(n) for s in STRUCTURES[name]]
    digest = code_digest()
    args.cache.mkdir(parents=True, exist_ok=True)
    skip = {} if args.all_parts else SKIP
    done, jobs = {}, []
    for name, i, s in keys:
        for part in PARTS:
            if part in skip.get(name, ()):
                continue
            item = (name, i, s, part, floats[name][(i + 1, s)])
            path = cache_path(args.cache, digest, item)
            if path.exists() and not args.fresh:
                key, part_, cols, secs = pickle.loads(path.read_bytes())
                done[(key, part_)] = (cols, secs)
            else:
                jobs.append((item, path))
    # Longest parts first: the four-qubit chain, worst-case box, then static.
    rank = {"wc": 0, "static": 1, "avg": 2}
    jobs.sort(key=lambda job: (job[0][0] != "scaling4q", rank[job[0][3]]))
    total = len(jobs)
    print(f"{total} parts to run, {len(done)} from {args.cache}", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for k, (key, part, cols, secs) in enumerate(
            pool.imap_unordered(cached_task, jobs, chunksize=1), 1
        ):
            done[(key, part)] = (cols, secs)
            print(
                f"[{k}/{total}] {key[0]} ctrl {key[1] + 1} {key[2]} {part} "
                f"{secs:.0f}s (elapsed {time.time() - t0:.0f}s)",
                flush=True,
            )
    for name in names:
        rows = []
        for key in keys:
            if key[0] != name:
                continue
            row = {"controller": key[1] + 1, "structure": key[2]}
            seconds = 0.0
            for part in PARTS:
                if part in skip.get(name, ()):
                    row.update(dict.fromkeys(PART_COLUMNS[part]))
                    continue
                cols, secs = done[(key, part)]
                cols = _columns(cols)
                row.update(cols)
                seconds += secs
            row["seconds"] = round(seconds, 1)
            rows.append(row)
        attach_survey(name, rows)
        write(OUT / f"circuit_{name}_0.999.csv", rows)
        report = check(name, rows, floats[name])
        parts = skip.get(name, ())
        cols = {c for p in parts for c in PART_COLUMNS[p]}
        report["skipped"] = {
            "parts": list(parts),
            "columns": sorted(cols),
            "ratios": [r for r, num, _den in RATIOS if num in cols],
        }
        report["seconds"] = round(time.time() - t0, 1)
        report["precision_bits"] = PRECISION[name]
        (OUT / f"check_circuit_{name}_0.999.json").write_text(
            json.dumps(report, indent=1) + "\n", encoding="ascii"
        )
        print(json.dumps({k: v for k, v in report.items() if k != "ratios"}, indent=1))


if __name__ == "__main__":
    main()

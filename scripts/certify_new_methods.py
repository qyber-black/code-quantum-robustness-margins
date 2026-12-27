#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Enclose the sensitivity-aware, box and input-specific examples in Arb.

Ball-arithmetic versions of results/new-methods-python
(scripts/run_new_methods_example.py), same 50 CNOT controllers (exact
rational model, xqrm_certify) and same piece counts.

chord ray (lengthspace.chord_ray_coefficients, q = 8)
    Enclose G(t) = U_0(t)' Sbar U_0(t) on each piece: midpoint, and exact
    integrals over the first half and whole piece by Van Loan
    int_0^h e^{iHs} B e^{-iHs} ds = e^{iHh} [exp(h [[-iH, B], [0, -iH]])]_12.
    a = ||Omega(T)||_F / sqrt(N) from those integrals, no quadrature;
    b bounds int ||[Omega, G]||_F / (2 sqrt N) by enclosed midpoint plus
    slope remainder l h^2 / 4,
    l = 2 (||Omega(t_m)||_F + h ||Sbar||_F / 2) ||[H_k, S_k]||_F.
worst-case ray (worstcase.worst_case_ray_coefficients)
    Same, ||.||_c = half spread for a and spectral norms in b; those norms
    from Gershgorin discs in a floating eigenbasis
    (xqrm_certify.half_spread_interval).
box (timevarying.chord_box, Gram form; worstcase.worst_case_box)
    A_gram from enclosed Gram matrix of piece midpoints plus slope
    correction; B from enclosed commutators of every piece pair with cell
    slope terms. A_dual is not formed: floating routine skips it for N = 4
    too (grid would not cover the sphere), so both use A_gram (and A_sep
    in the worst case).
input-specific Lindblad gauge (lindblad.input_gauge, q = 64)
    Common dephasing-rate offset D[Z_1] + D[Z_2] on the Choi input at
    nominal rates 0, 1/100, 1/20, 1/10, floating closed-form diamond
    bounds (spread(H) + 4 g, and 4). Trace norms of Hermitian ball
    matrices bounded above in floating eigenbasis Q by
    (sum_i |M_ii| + sqrt(n) ||M - diag M||_F) / (1 - ||Q'Q - I||_F),
    M = Q' Y Q.

Radii are lower bounds: path = budget / C, chord = max(path, 2 B / (a +
sqrt(a^2 + 4 b B))), coefficients upper bounds, B lower bound on
arccos F_T - arccos F (F enclosed). Reported values are directed decimal
roundings of rational endpoints.

Writes results/new-methods-enclosed/new_methods_0.999.csv,
input_gauge_0.999.csv and check_new_methods_0.999.json (floating values
against the enclosures).

Usage: <flint python> scripts/certify_new_methods.py [--workers N]
       [--controllers N] [--input-controllers N] [--skip-input]
       [--results DIR]
--results DIR reads new-methods-python/ and writes new-methods-enclosed/
under DIR instead of results/.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/src")]

from flint import acb, acb_mat, arb, ctx  # noqa: E402
from scipy.linalg import eigh  # noqa: E402

import xqrm_certify as xc  # noqa: E402
from certify_surveys import cnot_model, local, read_cnot_controllers  # noqa: E402
from xqrm_enclosures import angular_budget, ball  # noqa: E402

THRESHOLD = Fraction(999, 1000)
DT = Fraction(1, 5)
TAU = 20
Q = 8
INPUT_Q = 64
RATES = (Fraction(0), Fraction(1, 100), Fraction(5, 100), Fraction(1, 10))
#: Working precision of the closed-system coefficients (bits).
PRECISION = 192
#: Working precision of the Liouville products (1280 pieces of 16 x 16).
INPUT_PRECISION = 320
DIGITS = 17
OUT = ROOT / "results/new-methods-enclosed"
FLOAT = ROOT / "results/new-methods-python"


def set_results(path):
    """Read and write under ``path`` instead of results/ (main process only:
    the pool tasks do not touch the result trees)."""
    global OUT, FLOAT
    OUT = Path(path) / "new-methods-enclosed"
    FLOAT = Path(path) / "new-methods-python"


# ---------------------------------------------------------------------------
# Norm enclosures
# ---------------------------------------------------------------------------


def fro_hi(m):
    return xc.frobenius_interval(m)[1]


def herm_bounds(k):
    """(lambda_min lower, lambda_max upper) of a Hermitian ball matrix.

    Gershgorin discs of Q^-1 K Q, Q floating eigenbasis read exactly.
    Falls back to +-||K||_F.
    """
    n = k.nrows()
    if all(v.is_zero() for v in k.entries()):
        return Fraction(0), Fraction(0)
    kf = xc.midpoint(k)
    _, q = eigh(0.5 * (kf + kf.conj().T))
    qm = xc.exact_matrix(q)
    try:
        b = qm.inv() * k * qm
    except (ZeroDivisionError, ValueError, ArithmeticError):
        f = fro_hi(k)
        return -f, f
    los, his = [], []
    for i in range(n):
        radius = sum(xc.upper(abs(b[i, j])) for j in range(n) if j != i)
        radius += xc.upper(abs(b[i, i].imag))
        d = b[i, i].real
        los.append(xc.lower(d) - radius)
        his.append(xc.upper(d) + radius)
    lo, hi = min(los), max(his)
    f = fro_hi(k)
    return max(lo, -f), min(hi, f)


def spec_hi(k):
    """Upper bound on ||K||_2 for Hermitian K."""
    lo, hi = herm_bounds(k)
    return max(-lo, hi, Fraction(0))


def half_spread_hi(k):
    lo, hi = herm_bounds(k)
    return max(Fraction(0), (hi - lo) / 2)


def comm_spec_hi(a, b):
    """Upper bound on ||[A, B]||_2 for Hermitian A, B (i[A, B] is Hermitian)."""
    return spec_hi(acb(0, 1) * (a * b - b * a))


def comm_fro_hi(a, b):
    return fro_hi(a * b - b * a)


def trace_norm_hi(y):
    """Upper bound on ||Y||_1 for a Hermitian ball matrix Y."""
    n = y.nrows()
    yf = xc.midpoint(y)
    _, q = eigh(0.5 * (yf + yf.conj().T))
    qm = xc.exact_matrix(q)
    qd = xc.adjoint(qm)
    e = fro_hi(qd * qm - xc.identity(n))
    m = qd * y * qm
    diag = sum(xc.upper(abs(m[i, i])) for i in range(n))
    off = sum(xc.upper(abs(m[i, j])) ** 2 for i in range(n) for j in range(n) if i != j)
    bound = (ball(diag) + arb(n).sqrt() * ball(off).sqrt()) / (1 - ball(e))
    if not e < 1:
        raise ArithmeticError("eigenbasis too far from unitary")
    return xc.upper(bound)


def traceless(m):
    n = m.nrows()
    return m - (m.trace() / n) * xc.identity(n)


def quadratic_radius_lo(a, b, budget):
    """Lower bound on the largest r with a r + b r^2 <= budget (a, b upper)."""
    if b == 0:
        return None if a == 0 else xc.lower(ball(budget) / ball(a))
    a, b, budget = ball(a), ball(b), ball(budget)
    return max(
        Fraction(0), xc.lower(2 * budget / (a + (a * a + 4 * b * budget).sqrt()))
    )


# ---------------------------------------------------------------------------
# Interaction pieces
# ---------------------------------------------------------------------------


def _block_integral(h, bar, tau):
    """int_0^tau e^{iHs} Bbar e^{-iHs} ds, enclosed (Van Loan)."""
    n = h.nrows()
    mi = acb(0, -1)
    big = acb_mat(2 * n, 2 * n)
    for i in range(n):
        for j in range(n):
            big[i, j] = mi * h[i, j]
            big[n + i, n + j] = mi * h[i, j]
            big[i, n + j] = bar[i, j]
    e = (ball(tau) * big).exp()
    top = acb_mat([[e[i, n + j] for j in range(n)] for i in range(n)])
    return (acb(0, 1) * ball(tau) * h).exp() * top


def pieces(hams, structs, dt, q):
    """Enclosed interaction-picture data per piece, in time order."""
    n = hams[0].nrows()
    u = xc.identity(n)
    h = Fraction(dt) / q
    minus_i = acb(0, -1)
    out = []
    for hk, sk in zip(hams, structs, strict=True):
        bar = traceless(sk)
        comm = hk * sk - sk * hk
        info = {
            "fro": fro_hi(bar),
            "spec": spec_hi(bar),
            "c_fro": fro_hi(comm),
            "c_spec": spec_hi(acb(0, 1) * comm),
            "hs": half_spread_hi(sk),
        }
        half_int = _block_integral(hk, bar, h / 2)
        whole_int = _block_integral(hk, bar, h)
        for i in range(q):
            start = (minus_i * ball(i * h) * hk).exp() * u
            mid = (minus_i * ball((2 * i + 1) * h / 2) * hk).exp() * u
            sd, md = xc.adjoint(start), xc.adjoint(mid)
            out.append(
                {
                    "h": h,
                    "mid": md * bar * mid,
                    "half": sd * half_int * start,
                    "whole": sd * whole_int * start,
                    **info,
                }
            )
        u = (minus_i * ball(dt) * hk).exp() * u
    return out


# ---------------------------------------------------------------------------
# Coefficients
# ---------------------------------------------------------------------------


def ray_coefficients(ps, n, worst):
    """Upper bounds (path, a, b, correction) of the (worst-case) chord ray."""
    omega = acb_mat(n, n)
    remainder = correction = path = Fraction(0)
    for p in ps:
        h = p["h"]
        at_mid = omega + p["half"]
        if worst:
            value = comm_spec_hi(at_mid, p["mid"])
            slope = 2 * (spec_hi(at_mid) + h * p["spec"] / 2) * p["c_spec"]
            path += h * p["hs"]
        else:
            value = comm_fro_hi(at_mid, p["mid"])
            slope = 2 * (fro_hi(at_mid) + h * p["fro"] / 2) * p["c_fro"]
            path += h * p["fro"]
        remainder += h * value + slope * h * h / 4
        correction += slope * h * h / 4
        omega = omega + p["whole"]
    if worst:
        a = half_spread_hi(omega)
        return path, a, remainder / 2, correction / 2
    root = arb(n).sqrt()
    return (
        xc.upper(ball(path) / root),
        xc.upper(ball(fro_hi(omega)) / root),
        xc.upper(ball(remainder) / (2 * root)),
        xc.upper(ball(correction) / (2 * root)),
    )


def box_coefficients(ps, n, worst):
    """Upper bounds (path, A, B) of the (worst-case) trajectory box, m = 1."""
    count = len(ps)
    hs = [p["h"] for p in ps]
    # Gram matrix of the weighted midpoints: Re Tr(X_i X_k).
    rows = []
    for p in ps:
        rows.append([ball(p["h"]) * v for v in p["mid"].entries()])
    v = acb_mat(rows)
    gram = v * v.conjugate().transpose()
    main = sum(
        xc.upper(abs(gram[i, k].real)) for i in range(count) for k in range(count)
    )
    slope = sum(p["c_fro"] * p["h"] ** 2 for p in ps)
    norms = sum(p["fro"] * p["h"] for p in ps)
    if worst:
        a_gram = xc.upper((ball(main) / 2 + ball(slope) * ball(norms) / 4).sqrt())
        a_sep = sum(p["h"] * p["hs"] for p in ps)
        path = a_sep
        a = min(a_sep, a_gram)
    else:
        a_gram = xc.upper((ball(main) / n + ball(slope) * ball(norms) / (2 * n)).sqrt())
        path = xc.upper(sum(ball(p["h"] * p["fro"]) for p in ps) / arb(n).sqrt())
        a = a_gram
    c = [p["c_spec"] if worst else p["c_fro"] for p in ps]
    s = [p["spec"] for p in ps]
    alpha = [ci * hi * hi for ci, hi in zip(c, hs, strict=True)]
    beta = [si * hi for si, hi in zip(s, hs, strict=True)]
    cross = Fraction(0)
    later_alpha = [Fraction(0)] * (count + 1)
    later_beta = [Fraction(0)] * (count + 1)
    for i in range(count - 1, -1, -1):
        later_alpha[i] = later_alpha[i + 1] + alpha[i]
        later_beta[i] = later_beta[i + 1] + beta[i]
    norm = comm_spec_hi if worst else comm_fro_hi
    for i in range(count - 1):
        cross += (alpha[i] * later_beta[i + 1] + beta[i] * later_alpha[i + 1]) / 2
        xi = ps[i]["mid"]
        for k in range(i + 1, count):
            cross += hs[i] * hs[k] * norm(xi, ps[k]["mid"])
    within = sum(
        hi * hi / 2 * (2 * ci * si * hi) for ci, si, hi in zip(c, s, hs, strict=True)
    )
    total = cross + within
    if worst:
        b = total / 2
    else:
        b = xc.upper(ball(total) / (2 * arb(n).sqrt()))
    return path, a, b


def radius_lo(budget_lo, path, a=None, b=None):
    if budget_lo <= 0:
        return Fraction(0)
    r = xc.lower(ball(budget_lo) / ball(path)) if path > 0 else None
    if a is not None:
        rq = quadratic_radius_lo(a, b, budget_lo)
        r = rq if r is None else (r if rq is None else max(r, rq))
    return r


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


def task_controller(index):
    t0 = time.time()
    rows = []
    with ctx.workprec(PRECISION):
        h0, x1, x2, cnot = cnot_model()
        c = read_cnot_controllers()[index]
        target = xc.Target(cnot)
        u1 = [ball(v) for v in c["u"][0]]
        u2 = [ball(v) for v in c["u"][1]]
        hams = [h0 + a * x1 + b * x2 for a, b in zip(u1, u2, strict=True)]
        dts = [DT] * TAU
        u = xc.unitary(hams, dts)
        f_lo, f_hi = xc.amplitude_interval(target, u)
        wc = xc.worst_case_interval(target, u, f_hi)
        budget = xc.lower(angular_budget(f_lo, THRESHOLD)) if f_lo > THRESHOLD else 0
        budget_wc = (
            xc.lower(angular_budget(wc.lower, THRESHOLD)) if wc.lower > THRESHOLD else 0
        )
        for name, structs in (
            ("H0", [h0] * TAU),
            ("X1", [a * x1 for a in u1]),
            ("X2", [b * x2 for b in u2]),
        ):
            ps = pieces(hams, structs, DT, Q)
            n = 4
            path, a, b, corr = ray_coefficients(ps, n, worst=False)
            path_wc, a_wc, b_wc, corr_wc = ray_coefficients(ps, n, worst=True)
            bpath, bA, bB = box_coefficients(ps, n, worst=False)
            bpath_wc, bA_wc, bB_wc = box_coefficients(ps, n, worst=True)
            row = {
                "controller": index + 1,
                "structure": name,
                "F0_lo": f_lo,
                "F0_wc_lo": wc.lower,
                "budget_lo": budget,
                "budget_wc_lo": budget_wc,
                "path_hi": path,
                "a_hi": a,
                "b_hi": b,
                "b_corr_hi": corr,
                "path_wc_hi": path_wc,
                "a_wc_hi": a_wc,
                "b_wc_hi": b_wc,
                "box_A_hi": bA,
                "box_B_hi": bB,
                "box_A_wc_hi": bA_wc,
                "box_B_wc_hi": bB_wc,
                "r_path": radius_lo(budget, path),
                "r_chord": radius_lo(budget, path, a, b),
                "r_path_wc": radius_lo(budget_wc, path_wc),
                "r_chord_wc": radius_lo(budget_wc, path_wc, a_wc, b_wc),
                "box_path": radius_lo(budget, bpath),
                "box_chord": radius_lo(budget, bpath, bA, bB),
                "box_chord_wc": radius_lo(budget_wc, bpath_wc, bA_wc, bB_wc),
            }
            rows.append(row)
    for r in rows:
        r["seconds"] = round(time.time() - t0, 1)
    return rows


def choi(s, n):
    """Choi matrix of a column-stacking superoperator (output kron input)."""
    out = acb_mat(n * n, n * n)
    for i1 in range(n):
        for i2 in range(n):
            for j1 in range(n):
                for j2 in range(n):
                    out[i2 * n + j2, i1 * n + j1] = s[i1 * n + i2, j1 * n + j2]
    return out


def task_input(item):
    """Input-specific gauge of a unit common dephasing-rate offset."""
    index, rate = item
    t0 = time.time()
    with ctx.workprec(INPUT_PRECISION):
        h0, x1, x2, _ = cnot_model()
        c = read_cnot_controllers()[index]
        deph = xc.dissipator(local("Z", 0, 2)) + xc.dissipator(local("Z", 1, 2))
        n = 4
        hams = [
            h0 + ball(a) * x1 + ball(b) * x2
            for a, b in zip(c["u"][0], c["u"][1], strict=True)
        ]
        k_bound = Fraction(4)
        s = xc.identity(n * n)
        total = correction = Fraction(0)
        h = DT / INPUT_Q
        for hk in hams:
            gk = xc.hamiltonian_superop(hk) + ball(rate) * deph
            spread = 2 * xc.half_spread_interval(hk)[1]
            g_bound = spread + 4 * rate
            step_half = (ball(h / 2) * gk).exp()
            step = (ball(h) * gk).exp()
            growth = xc.upper((ball(g_bound) * ball(h) / 2).exp())
            for _ in range(INPUT_Q):
                s_mid = step_half * s
                best = trace_norm_hi(choi(deph * s_mid, n) / n)
                rho = trace_norm_hi(choi(s_mid, n) / n)
                speed = trace_norm_hi(choi(gk * s_mid, n) / n) * growth
                local_amp = rho + h / 2 * speed
                diamond = h * k_bound * local_amp
                slack = h * k_bound * speed * h / 4
                sampled = h * best + slack
                if sampled <= diamond:
                    total += sampled
                    correction += slack
                else:
                    total += diamond
                s = step * s
        value = total / 2
        diamond_gauge = Fraction(1, 2) * DT * TAU * 4
    return {
        "controller": index + 1,
        "nominal_rate": rate,
        "input_gauge_hi": value,
        "quadrature_part_hi": correction / 2,
        "diamond_gauge": diamond_gauge,
        "ratio_hi": value / diamond_gauge,
        "seconds": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Output and comparison
# ---------------------------------------------------------------------------

LOWER = {
    "F0_lo",
    "F0_wc_lo",
    "budget_lo",
    "budget_wc_lo",
    "r_path",
    "r_chord",
    "r_path_wc",
    "r_chord_wc",
    "box_path",
    "box_chord",
    "box_chord_wc",
}


def _fmt(key, value):
    if isinstance(value, Fraction):
        if key in LOWER:
            return xc.decimal_down(value, DIGITS)
        return xc.decimal_up(value, DIGITS)
    return value


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(k, v) for k, v in r.items()})


def compare(rows, inputs):
    fl = {
        (int(r["controller"]), r["structure"]): r
        for r in csv.DictReader((FLOAT / "new_methods_0.999.csv").open())
    }
    out = {}
    for key in (
        "r_path",
        "r_chord",
        "r_path_wc",
        "r_chord_wc",
        "box_path",
        "box_chord",
        "box_chord_wc",
    ):
        ratios = []
        above = []
        for r in rows:
            f = float(fl[(r["controller"], r["structure"])][key])
            e = float(r[key])
            ratios.append(e / f)
            if Fraction(r[key]) > Fraction(f):
                above.append((r["controller"], r["structure"], f, float(e)))
        out[key] = {
            "n": len(rows),
            "enclosed_over_float_min": min(ratios),
            "enclosed_over_float_max": max(ratios),
            "enclosed_lower_above_float": len(above),
            "above_examples": above[:5],
        }
    # Chord gains of the enclosures over the path radius.
    for kind, chord, path in (
        ("avg", "r_chord", "r_path"),
        ("wc", "r_chord_wc", "r_path_wc"),
        ("box", "box_chord", "box_path"),
    ):
        gains = [float(r[chord]) / float(r[path]) for r in rows if r[path] > 0]
        out[f"gain_{kind}"] = {
            "min": min(gains),
            "max": max(gains),
            "chord_above_path": sum(g > 1 for g in gains),
            "n": len(gains),
        }
    if inputs:
        fi = {
            (
                int(r["controller"]),
                Fraction(r["nominal_rate"]).limit_denominator(1000),
            ): r
            for r in csv.DictReader((FLOAT / "input_gauge_0.999.csv").open())
        }
        diffs = []
        for r in inputs:
            f = fi[(r["controller"], r["nominal_rate"])]
            diffs.append(
                {
                    "controller": r["controller"],
                    "rate": str(r["nominal_rate"]),
                    "ratio_float": float(f["ratio"]),
                    "ratio_enclosed_hi": float(r["ratio_hi"]),
                    "float_below_enclosure": float(f["ratio"]) <= float(r["ratio_hi"]),
                    "rel_excess": float(r["ratio_hi"]) / float(f["ratio"]) - 1,
                }
            )
        out["input_gauge"] = {
            "n": len(diffs),
            "float_below_enclosure": sum(d["float_below_enclosure"] for d in diffs),
            "max_rel_excess": max(d["rel_excess"] for d in diffs),
            "min_rel_excess": min(d["rel_excess"] for d in diffs),
            "ratio_hi_below_one": sum(d["ratio_enclosed_hi"] < 1 for d in diffs),
            "rows": diffs,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--controllers", type=int, default=50)
    parser.add_argument("--input-controllers", type=int, default=10)
    parser.add_argument("--skip-input", action="store_true")
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results",
        help="results tree to read and write (default: %(default)s)",
    )
    args = parser.parse_args()
    set_results(args.results)
    t0 = time.time()
    with Pool(args.workers) as pool:
        inputs = []
        if not args.skip_input:
            items = [(i, g) for i in range(args.input_controllers) for g in RATES]
            pending = pool.map_async(task_input, items, chunksize=1)
        rows = [
            r
            for batch in pool.map(task_controller, range(args.controllers), chunksize=1)
            for r in batch
        ]
        if not args.skip_input:
            inputs = pending.get()
    write(OUT / "new_methods_0.999.csv", rows)
    if inputs:
        write(OUT / "input_gauge_0.999.csv", inputs)
    check = compare(rows, inputs)
    check["seconds"] = round(time.time() - t0, 1)
    check["precision_bits"] = {"closed": PRECISION, "input": INPUT_PRECISION}
    (OUT / "check_new_methods_0.999.json").write_text(
        json.dumps(check, indent=1) + "\n", encoding="ascii"
    )
    print(json.dumps({k: v for k, v in check.items() if k != "input_gauge"}, indent=1))
    if inputs:
        print(
            json.dumps({k: v for k, v in check["input_gauge"].items() if k != "rows"})
        )


if __name__ == "__main__":
    main()

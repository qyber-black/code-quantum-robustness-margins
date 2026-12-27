#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cost of the gauges with the number of qubits: Pauli coefficients
against matrices.

Evidence for the xQRM scope paragraph: the average-case Gram form
(Remark rem:choi) and separable half-spread weights of single Pauli
strings need only Pauli coefficients. Joint half-spread and
sensitivity-aware (chord) coefficients need 2^n-dimensional
operators. Everything here is gauge cost GIVEN the budget. A
certificate also needs arccos F_T - arccos F(U_0) (trace amplitude,
which a benchmark can estimate) or arccos F_T - arccos F_wc(U_0)
(worst case, which needs the nominal unitary). Neither budget is
computed here. A radius is budget / C(d).

Two families on an n-qubit chain, tau = TAU intervals of length DT.
Nominal H^(k) = D + sum_q u_q(k) X_q,
D = sum_q Z_q Z_{q+1} + sum_q h_q Z_q,
h_q = (1 + (q mod 3)) / 4,
u_q(k) = (1 + ((3q + 5k) mod 7)) / 4.
Binary rationals, so both engines build identical data.

chain    p = 2n + 1 structures: drift D (sum of 2n - 1 strings);
         n control amplitudes u_q(k) X_q; n - 1 conditional
         crosstalk terms u_q(k) Z_q X_{q+1}; global amplitude
         sum_q u_q(k) X_q.
leakage  p = 2n - 1 structures: n - 1 couplings Z_q Z_{q+1}; n
         control amplitudes with neighbour leakage
         u_q(k) (X_q + (X_{q-1} + X_{q+1}) / 4) (absent
         neighbours dropped).

Direction d = (1, ..., 1) / sqrt(p). For every n in N_VALUES the
Pauli route (qrobustness.paulisum) gives Gram matrices, gauge C(d),
alpha_cs and separable weights. For n up to the DENSE caps, dense
library routines give the same Grams (lengthspace.interval_grams),
exact separable half-spreads (states.half_spread), joint
half-spread C_wc(d) (worstcase.worst_case_gauge), and chord
coefficients (lengthspace.chord_ray_coefficients,
worstcase.worst_case_ray_coefficients, q = Q_CHORD pieces).
Options: --out, --n-max, --dense-max, --repeats.
Writes results/scaling-evidence-python/:

scaling_evidence.csv
    One row per family and n.
    family, n, p, tau, q_chord, N: instance (N = 2^n).
    terms, gram_entries, lookups, products, stored_pauli: counted
        work of paulisum.interval_grams (paulisum.gram_cost):
        non-identity coefficients held, Gram entries, label
        lookups, coefficient products, numbers stored
        (terms + tau p^2).
    lookups_formula, products_formula: the same counts in closed
        form (the driver fails if they disagree).
    ops_gauge, ops_alpha: tau p^2 and p^3, leading-order cost of
        C(d) and of the eigenvalue in alpha_cs.
    dense_entries: tau p N^2 complex entries of the dense structures.
    ops_gram_dense: tau p (p + 1) / 2 N^3, the library Gram (one
        N x N product per entry); ops_gram_dense_min: the same with
        N^2 (an entrywise inner product).
    ops_hs_dense: tau p N^3 (one Hermitian eigenvalue problem per
        structure and interval); ops_joint_dense: tau N^3 per
        direction; ops_box_dense: tau 2^p N^3 (the vertex box);
        ops_chord_dense: tau q_chord N^3. Leading-order counts with
        unit constants.
    C_avg_d, alpha_cs: Choi gauge Delta sum_k sqrt(d' Q^(k) d) and
        its Cauchy-Schwarz bound, from Pauli coefficients.
    sep_avg_d, sep_wc_d: sum_j |d_j| w_j and sum_j |d_j| s_j with
        paulisum.separable_weights (s_j an upper bound unless
        exact); n_exact: structures whose s_j is exact.
    dense_gram, dense_hs, dense_chord: 1 if that dense part ran,
        else 0 (and its columns are empty, NaN).
    gram_relerr, C_avg_d_relerr, w_relerr: largest relative
        difference of Pauli Grams, C(d) and Choi weights from the
        dense library.
    s_exact_relerr: largest relative difference of exact s_j from
        dense half-spread weights; s_bound_ratio: largest
        s_j / s_j^dense over the remaining structures (>= 1; NaN
        if none).
    sep_wc_d_dense, C_wc_d_dense: separable and joint half-spread
        gauges along d from dense eigenvalues.
    chord_path, chord_a, chord_b, chord_wc_path, chord_wc_a,
        chord_wc_b: sensitivity-aware coefficients along d (trace
        amplitude, worst case).
    t_*_med, t_*_iqr: wall-clock median and IQR in seconds. Pauli
        route: Grams, weights, C(d), alpha_cs; each sample the mean
        of PAULI_BATCH calls after one untimed call. Dense calls:
        Gram, separable half-spread, joint gauge and chord
        (DENSE_REPEATS samples of one call each; the first call is
        also the validation). Machine-specific. Only t_* columns
        vary between runs (volatile in the reproduction check).
scaling_fits.csv
    Least-squares scaling exponents per family.
    family, quantity, model, n_min, n_max: the fitted column,
        "power" (log quantity against log n) or "exp2" (log2
        quantity against n), and the n range.
    exponent: fitted exponent of a count (deterministic).
    t_exponent: fitted exponent of a wall time (volatile).
scaling_evidence_environment.json
    CPU, platform, Python, NumPy, BLAS and thread settings of the
    run, and load averages at its start and end.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from math import sqrt
from pathlib import Path

import numpy as np

from qrobustness import lengthspace as ls
from qrobustness import paulisum as ps
from qrobustness import worstcase as wc
from qrobustness.states import half_spread

from _drivers import ROOT, write_rows

OUT_DIR = ROOT / "results/scaling-evidence-python"
FAMILIES = ("chain", "leakage")
TAU = 4
DT = 0.25
Q_CHORD = 8
N_VALUES = tuple(range(2, 13)) + (14, 16, 20, 24, 28, 32, 40, 50)
#: Largest n for each dense part (the library Gram forms one N x N product
#: per entry, so it stops before the eigenvalue routines).
DENSE_GRAM_MAX = 9
DENSE_HS_MAX = 10
DENSE_CHORD_MAX = 9
#: Timed samples per measurement; Pauli samples average PAULI_BATCH calls.
REPEATS = 7
DENSE_REPEATS = 3
PAULI_BATCH = 10
#: Fit ranges: Pauli counts and times from FIT_PAULI_MIN, dense times from
#: FIT_DENSE_MIN (below it fixed overheads dominate).
FIT_PAULI_MIN = 8
FIT_DENSE_MIN = 6

TIMES = ("pauli", "gram_dense", "hs_dense", "joint_dense", "chord", "chord_wc")
FIT_COLUMNS = (
    "family",
    "quantity",
    "model",
    "n_min",
    "n_max",
    "exponent",
    "t_exponent",
)


def _label(n: int, letters: dict) -> str:
    """Pauli label with the given letters on qubits 1..n (I elsewhere)."""
    s = ["I"] * n
    for q, letter in letters.items():
        s[q - 1] = letter
    return "".join(s)


def _u(q: int, k: int) -> float:
    return (1 + ((3 * q + 5 * k) % 7)) / 4


def _h(q: int) -> float:
    return (1 + (q % 3)) / 4


def family(name: str, n: int):
    """Structures ``op_lists[j][k]`` and nominal ``H[k]`` as Pauli sums."""
    ks = range(1, TAU + 1)
    zz = [_label(n, {q: "Z", q + 1: "Z"}) for q in range(1, n)]
    z = [_label(n, {q: "Z"}) for q in range(1, n + 1)]
    x = [_label(n, {q: "X"}) for q in range(1, n + 1)]
    drift = ps.pauli_sum(zz + z, [1.0] * (n - 1) + [_h(q) for q in range(1, n + 1)])
    H = [
        ps.pauli_sum(
            list(drift) + x, list(drift.values()) + [_u(q, k) for q in range(1, n + 1)]
        )
        for k in ks
    ]
    if name == "chain":
        S = [[drift] * TAU]
        S += [
            [ps.pauli_sum([x[q - 1]], [_u(q, k)]) for k in ks] for q in range(1, n + 1)
        ]
        S += [
            [ps.pauli_sum([_label(n, {q: "Z", q + 1: "X"})], [_u(q, k)]) for k in ks]
            for q in range(1, n)
        ]
        S += [[ps.pauli_sum(x, [_u(q, k) for q in range(1, n + 1)]) for k in ks]]
    elif name == "leakage":
        S = [[ps.pauli_sum([lab], [1.0])] * TAU for lab in zz]
        for q in range(1, n + 1):
            nbrs = [r for r in (q - 1, q + 1) if 1 <= r <= n]
            labs = [x[q - 1]] + [x[r - 1] for r in nbrs]
            S.append(
                [
                    ps.pauli_sum(labs, [_u(q, k)] + [_u(q, k) / 4] * len(nbrs))
                    for k in ks
                ]
            )
    else:
        raise ValueError(name)
    return S, H


def formula_counts(name: str, n: int):
    """Closed-form (lookups, products) of paulisum.interval_grams."""
    if name == "chain":
        return TAU * (2 * n * n + 7 * n - 3), TAU * (6 * n - 2)
    lookups = (
        n * (n - 1) // 2 + n * (n - 1) + 2 * (2 * n - 1) + 3 * (n - 2) * (n - 1) // 2
    )
    return TAU * lookups, TAU * (7 * n - 7)


def pauli_route(S, d):
    grams = ps.interval_grams(S)
    gauge = ls.PathGauge(grams=grams, dt=DT)
    w, s, exact = ps.separable_weights(S, DT)
    return grams, gauge.C(d), gauge.alpha_cs(), w, s, exact


def _stats(samples) -> tuple[float, float]:
    a = np.asarray(samples)
    return float(np.median(a)), float(np.subtract(*np.percentile(a, [75, 25])))


def _timed(fn, repeats: int, batch: int = 1, warm: bool = False):
    """Return the first result and the per-call wall times of ``repeats`` samples."""
    out = fn() if warm else None
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(batch):
            r = fn()
        samples.append((time.perf_counter() - t0) / batch)
        if out is None:
            out = r
    return out, samples


def _relerr(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    scale = max(float(np.max(np.abs(b))), 1e-300)
    return float(np.max(np.abs(a - b)) / scale)


def evaluate(name: str, n: int, repeats: int, dense_repeats: int, dense_max: int):
    S, H = family(name, n)
    p = len(S)
    N = 2.0**n
    d = np.ones(p) / sqrt(p)
    (grams, C_avg, alpha, w, s, exact), t_pauli = _timed(
        lambda: pauli_route(S, d), repeats, PAULI_BATCH, warm=True
    )
    cost = ps.gram_cost(S)
    lk, pr = formula_counts(name, n)
    if (lk, pr) != (cost["lookups"], cost["products"]):
        raise AssertionError(f"{name} n={n}: counts {cost} disagree with {lk}, {pr}")
    row = {
        "family": name,
        "n": n,
        "p": p,
        "tau": TAU,
        "q_chord": Q_CHORD,
        "N": N,
        "terms": cost["terms"],
        "gram_entries": cost["entries"],
        "lookups": cost["lookups"],
        "products": cost["products"],
        "stored_pauli": cost["stored"],
        "lookups_formula": lk,
        "products_formula": pr,
        "ops_gauge": TAU * p * p,
        "ops_alpha": p**3,
        "dense_entries": TAU * p * N**2,
        "ops_gram_dense": TAU * p * (p + 1) / 2 * N**3,
        "ops_gram_dense_min": TAU * p * (p + 1) / 2 * N**2,
        "ops_hs_dense": TAU * p * N**3,
        "ops_joint_dense": TAU * N**3,
        "ops_box_dense": TAU * 2.0**p * N**3,
        "ops_chord_dense": TAU * Q_CHORD * N**3,
        "C_avg_d": C_avg,
        "alpha_cs": alpha,
        "sep_avg_d": float(np.abs(d) @ w),
        "sep_wc_d": float(np.abs(d) @ s),
        "n_exact": int(np.sum(exact)),
    }
    nan = float("nan")
    dense = dict.fromkeys(
        (
            "gram_relerr",
            "C_avg_d_relerr",
            "w_relerr",
            "s_exact_relerr",
            "s_bound_ratio",
            "sep_wc_d_dense",
            "C_wc_d_dense",
            "chord_path",
            "chord_a",
            "chord_b",
            "chord_wc_path",
            "chord_wc_a",
            "chord_wc_b",
        ),
        nan,
    )
    times = dict.fromkeys(TIMES, (nan, nan))
    times["pauli"] = _stats(t_pauli)
    flags = {"dense_gram": 0, "dense_hs": 0, "dense_chord": 0}
    if n <= min(DENSE_HS_MAX, dense_max):
        Sm = [[ps.to_matrix(op, n) for op in row_] for row_ in S]
        gauge = wc.worst_case_gauge(Sm, DT)
        speeds, t = _timed(
            lambda: np.array([sum(DT * half_spread(M) for M in row_) for row_ in Sm]),
            dense_repeats,
        )
        times["hs_dense"] = _stats(t)
        Cwc, t = _timed(lambda: gauge.C(d), dense_repeats)
        times["joint_dense"] = _stats(t)
        # Dense Choi weights from Frobenius norms (as the Gram diagonal).
        w_dense = np.array(
            [
                sum(DT * np.linalg.norm(ls.traceless(M), "fro") / sqrt(N) for M in row_)
                for row_ in Sm
            ]
        )
        dense["w_relerr"] = _relerr(w, w_dense)
        if np.any(exact):
            dense["s_exact_relerr"] = _relerr(s[exact], speeds[exact])
        if np.any(~exact):
            dense["s_bound_ratio"] = float(np.max(s[~exact] / speeds[~exact]))
        dense["sep_wc_d_dense"] = float(np.abs(d) @ speeds)
        dense["C_wc_d_dense"] = Cwc
        flags["dense_hs"] = 1
        if n <= min(DENSE_GRAM_MAX, dense_max):
            gd, t = _timed(lambda: ls.interval_grams(Sm, True, True), dense_repeats)
            times["gram_dense"] = _stats(t)
            dense["gram_relerr"] = max(
                _relerr(a, b) for a, b in zip(grams, gd, strict=True)
            )
            dense["C_avg_d_relerr"] = _relerr(C_avg, ls.PathGauge(grams=gd, dt=DT).C(d))
            flags["dense_gram"] = 1
        if n <= min(DENSE_CHORD_MAX, dense_max):
            Hm = [ps.to_matrix(op, n) for op in H]
            ch, t = _timed(
                lambda: ls.chord_ray_coefficients(Hm, Sm, DT, d, Q_CHORD),
                dense_repeats,
            )
            times["chord"] = _stats(t)
            cw, t = _timed(
                lambda: wc.worst_case_ray_coefficients(Hm, Sm, DT, d, Q_CHORD),
                dense_repeats,
            )
            times["chord_wc"] = _stats(t)
            dense.update(
                chord_path=ch.path,
                chord_a=ch.a,
                chord_b=ch.b,
                chord_wc_path=cw.path,
                chord_wc_a=cw.a,
                chord_wc_b=cw.b,
            )
            flags["dense_chord"] = 1
        del Sm
    row.update(flags)
    row.update(dense)
    for t in TIMES:
        row[f"t_{t}_med"], row[f"t_{t}_iqr"] = times[t]
    print(
        f"{name} n={n} p={p} C_avg={C_avg:.6g} sep_wc={row['sep_wc_d']:.6g} "
        f"dense={flags} t_pauli={times['pauli'][0]:.3g}s",
        flush=True,
    )
    return row


def _fit(x, y) -> float:
    return float(np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)[0])


def fits(rows):
    out = []
    nan = float("nan")
    for name in FAMILIES:
        fam = [r for r in rows if r["family"] == name]
        big = [r for r in fam if r["n"] >= FIT_PAULI_MIN]
        if len(big) >= 2:
            ln = np.log([r["n"] for r in big])
            for q in ("lookups", "products", "stored_pauli", "gram_entries"):
                out.append(
                    {
                        "family": name,
                        "quantity": q,
                        "model": "power",
                        "n_min": big[0]["n"],
                        "n_max": big[-1]["n"],
                        "exponent": _fit(ln, np.log([r[q] for r in big])),
                        "t_exponent": nan,
                    }
                )
            out.append(
                {
                    "family": name,
                    "quantity": "t_pauli_med",
                    "model": "power",
                    "n_min": big[0]["n"],
                    "n_max": big[-1]["n"],
                    "exponent": nan,
                    "t_exponent": _fit(ln, np.log([r["t_pauli_med"] for r in big])),
                }
            )
        for t in TIMES[1:]:
            col = f"t_{t}_med"
            pts = [r for r in fam if r["n"] >= FIT_DENSE_MIN and np.isfinite(r[col])]
            if len(pts) < 2:
                continue
            out.append(
                {
                    "family": name,
                    "quantity": col,
                    "model": "exp2",
                    "n_min": pts[0]["n"],
                    "n_max": pts[-1]["n"],
                    "exponent": nan,
                    "t_exponent": _fit(
                        [r["n"] for r in pts], np.log2([r[col] for r in pts])
                    ),
                }
            )
    return out


def environment(load_start):
    cpu = "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    blas = np.__config__.CONFIG.get("Build Dependencies", {}).get("blas", {})
    return {
        "engine": "python",
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": blas.get("name", "unknown"),
        "blas_version": blas.get("version", "unknown"),
        "threads": {
            k: os.environ.get(k, "unset")
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "timing": "serial, one process; absolute times are specific to this machine",
        # 1, 5 and 15 minute load averages; a load above logical_cpus means
        # the wall times include time-slicing with other processes.
        "loadavg_start": load_start,
        "loadavg_end": list(os.getloadavg()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--n-max", type=int, default=max(N_VALUES))
    ap.add_argument(
        "--dense-max",
        type=int,
        default=DENSE_HS_MAX,
        help="cap on n for every dense part",
    )
    ap.add_argument(
        "--repeats", type=int, default=None, help="timed samples (both routes)"
    )
    args = ap.parse_args()
    load_start = list(os.getloadavg())
    rows = [
        evaluate(
            name,
            n,
            args.repeats or REPEATS,
            args.repeats or DENSE_REPEATS,
            args.dense_max,
        )
        for name in FAMILIES
        for n in N_VALUES
        if n <= args.n_max
    ]
    out = args.out
    write_rows(out / "scaling_evidence.csv", rows)
    fitted = fits(rows)
    if fitted:
        write_rows(out / "scaling_fits.csv", fitted)
    else:  # too few n for a fit (a reduced --n-max or --dense-max run)
        (out / "scaling_fits.csv").write_text(",".join(FIT_COLUMNS) + "\n")
    path = out / "scaling_evidence_environment.json"
    path.write_text(json.dumps(environment(load_start), indent=1) + "\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()

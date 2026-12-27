#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Full circuit bound of Berberich et al. against the paper's radii.

Every controller and structure of three ensembles. threeq: 61
controllers, H0, H1, H2 of
data/controllers/problem9_tf15_K32_quasi-newton. cnot: 50
controllers, H0, X1, X2 of data/controllers/cnot_tf4_K20_lbfgs.
scaling4q: 10 controllers, H0, X1..X4 of
data/controllers/chain4q_tf24_K96_lbfgs. Evaluates
arXiv:2509.08481v2, Theorem 2.1, Eq. (11) with control intervals as
the gates (qrobustness.berberich: interval_error_generators,
circuit_terms, circuit_static_margin,
circuit_trajectory_coefficients), and the paper's one-step radii on
the same structure.

Forms (qrobustness.berberich): 'trace' is the theorem as stated
(squared trace fidelity, C + s <= sin beta). 'spectral' is the
eigenphase arc from the proof (s + 2 asin(C/2) <= beta), which
bounds the worst case over input states. beta = arccos F_T -
arccos F_0 with trace amplitude F_0 (average) or worst-case
amplitude F_0,wc.

Writes results/circuit-bound-python/circuit_<ensemble>_<FT>.csv.
One row per controller and structure. Columns:
    controller, structure, F0, F0_wc, budget, budget_wc.
    MB_static, MB_static_plus, MB_static_minus: constant offsets,
        'trace' form, average budget (symmetric margin and the two
        rays).
    MB_static_pf (+ _plus, _minus): 'spectral' form, average budget.
    MB_static_wc (+ _plus, _minus): 'spectral' form, worst-case
        budget.
    MB_static_n: bound evaluations of the three static searches.
    MB_static_phase: largest interval eigenphase at a certified
        offset.
    MB_tv, MB_tv_pf, MB_tv_wc: the trajectory relaxation, same three
        forms.
    tv_agram, tv_atri: its whole-pulse Gram and triangle bounds
        (unit m).
    MB_ind_old, MB_sys_old: the interval-wise specialisation
        (berberich.best_shift_margin, 'independent' and
        'systematic').
    rfs, r_chord, box_chord: Choi one-step, static sensitivity-aware
        and trajectory-box radii (timevarying.fs_margin,
        lengthspace.chord_ray_coefficients, timevarying.chord_box;
        q = 8).
    rfs_wc, r_chord_wc, box_chord_wc: their worst-case versions
        (worstcase.worst_case_fs_margin,
        worst_case_ray_coefficients, worst_case_box).
Floating point throughout. scripts/certify_circuit_bound.py encloses
it.

Options: --FT, --out, --jobs (worker processes; rows do not depend
on it), --ensembles (subset), --controllers N (first N of each,
0 = all).
"""

from __future__ import annotations

import os

# One BLAS thread per process keeps every row independent of --jobs.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import csv  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from math import acos  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from qrobustness import berberich as bb  # noqa: E402
from qrobustness import worstcase as wc  # noqa: E402
from qrobustness.core import gate_fidelity, propagator  # noqa: E402
from qrobustness.lengthspace import chord_ray_coefficients  # noqa: E402
from qrobustness.timevarying import chord_box, fs_margin  # noqa: E402

from _drivers import base_parser, cnot_model, load_ensemble, write_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/circuit-bound-python"
CNOT_DIR = ROOT / "data/controllers/cnot_tf4_K20_lbfgs"
CHAIN_DIR = ROOT / "data/controllers/chain4q_tf24_K96_lbfgs"
ENSEMBLES = ("threeq", "cnot", "scaling4q")
#: Pieces per interval of the chord and box comparators (as new-methods).
Q = 8

FIELDS = [
    "controller",
    "structure",
    "F0",
    "F0_wc",
    "budget",
    "budget_wc",
    "MB_static",
    "MB_static_plus",
    "MB_static_minus",
    "MB_static_pf",
    "MB_static_pf_plus",
    "MB_static_pf_minus",
    "MB_static_wc",
    "MB_static_wc_plus",
    "MB_static_wc_minus",
    "MB_static_n",
    "MB_static_phase",
    "MB_tv",
    "MB_tv_pf",
    "MB_tv_wc",
    "tv_agram",
    "tv_atri",
    "MB_ind_old",
    "MB_sys_old",
    "rfs",
    "r_chord",
    "box_chord",
    "rfs_wc",
    "r_chord_wc",
    "box_chord_wc",
]


def _read_controls(path: Path, n_controls: int, tau: int) -> list:
    """Control arrays (n_controls, tau) of every row of a controllers.csv."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return [
        np.array(
            [
                [float(r[f"u{j}_{k}"]) for k in range(tau)]
                for j in range(1, n_controls + 1)
            ]
        )
        for r in rows
    ]


def ensemble(name: str):
    """(dt, target, list of (H_list, {structure: dH_list})) of one ensemble."""
    if name == "threeq":
        problem, controllers = load_ensemble()
        out = []
        dt = None
        for c in controllers:
            tau = int(c["tau"])
            dt = c["tf"] / tau
            H = [
                problem["H0"] + a * problem["H1"] + b * problem["H2"]
                for a, b in zip(c["u1"], c["u2"], strict=True)
            ]
            dH = {
                "H0": [problem["H0"]] * tau,
                "H1": [a * problem["H1"] for a in c["u1"]],
                "H2": [b * problem["H2"] for b in c["u2"]],
            }
            out.append((H, dH))
        return dt, problem["Uf"], out
    if name == "cnot":
        H0, X1, X2, target = cnot_model()
        tau = 20
        out = []
        for u in _read_controls(CNOT_DIR / "controllers.csv", 2, tau):
            H = [H0 + u[0, k] * X1 + u[1, k] * X2 for k in range(tau)]
            dH = {
                "H0": [H0] * tau,
                "X1": [u[0, k] * X1 for k in range(tau)],
                "X2": [u[1, k] * X2 for k in range(tau)],
            }
            out.append((H, dH))
        return 4.0 / tau, target, out
    if name == "scaling4q":
        data = np.load(CHAIN_DIR / "problem.npz")
        tau = int(data["tau"])
        xs = [np.asarray(data[f"X{q}"], dtype=complex) for q in range(1, 5)]
        H0 = np.asarray(data["H0"], dtype=complex)
        out = []
        for u in _read_controls(CHAIN_DIR / "controllers.csv", 4, tau):
            H = [H0 + sum(u[j, k] * xs[j] for j in range(4)) for k in range(tau)]
            dH = {"H0": [H0] * tau}
            for j in range(4):
                dH[f"X{j + 1}"] = [u[j, k] * xs[j] for k in range(tau)]
            out.append((H, dH))
        return float(data["tf"]) / tau, np.asarray(data["Uf"], dtype=complex), out
    raise ValueError(f"unknown ensemble {name!r}")


def structure_row(H, dH, dt, target, ft):
    """Every column of one controller and structure except the first two."""
    U0 = propagator(H, dt)
    F0 = gate_fidelity(U0, target)
    F0wc = wc.worst_case_amplitude(U0, target)
    beta = acos(ft) - acos(min(1.0, F0))
    beta_wc = acos(ft) - acos(min(1.0, F0wc))
    row = {"F0": F0, "F0_wc": F0wc, "budget": beta, "budget_wc": beta_wc}
    n = 0
    phase = 0.0
    for col, form, budget in (
        ("MB_static", "trace", beta),
        ("MB_static_pf", "spectral", beta),
        ("MB_static_wc", "spectral", beta_wc),
    ):
        r = bb.circuit_static_margin(H, dH, dt, budget, form)
        if not r.resolved:
            raise SystemExit(f"{col}: the static search did not resolve a crossing")
        row[col], row[f"{col}_plus"], row[f"{col}_minus"] = r.m, r.m_plus, r.m_minus
        n += r.n_evals
        phase = max(phase, r.max_phase)
    row["MB_static_n"] = n
    row["MB_static_phase"] = phase
    tv = bb.circuit_trajectory_coefficients(H, dH, dt, Q)
    row["MB_tv"] = tv.margin(beta, "trace")
    row["MB_tv_pf"] = tv.margin(beta, "spectral")
    row["MB_tv_wc"] = tv.margin(beta_wc, "spectral")
    row["tv_agram"] = tv.a_gram
    row["tv_atri"] = tv.a_tri
    err = 1.0 - F0
    row["MB_ind_old"] = bb.best_shift_margin(H, dH, dt, ft, err, "independent").m
    row["MB_sys_old"] = bb.best_shift_margin(H, dH, dt, ft, err, "systematic").m
    row["rfs"] = fs_margin(dH, dt, F0, ft).r_fs
    row["r_chord"] = chord_ray_coefficients(H, [dH], dt, [1.0], Q).radius(beta)
    row["box_chord"] = chord_box(H, [dH], dt, [1.0], q=Q).radius(beta)
    row["rfs_wc"] = wc.worst_case_fs_margin(dH, dt, F0wc, ft).r
    row["r_chord_wc"] = wc.worst_case_ray_coefficients(H, [dH], dt, [1.0], Q).radius(
        beta_wc
    )
    row["box_chord_wc"] = wc.worst_case_box(H, [dH], dt, [1.0], q=Q).radius(beta_wc)
    return row


def task(item):
    """Rows of one controller (pool task)."""
    name, index, ft = item
    dt, target, controllers = ensemble(name)
    H, dHs = controllers[index]
    rows = []
    for tag, dH in dHs.items():
        row = {"controller": index + 1, "structure": tag}
        row.update(structure_row(H, dH, dt, target, ft))
        rows.append(row)
    return rows


def main() -> None:
    """Tabulate the circuit-bound margins of the three ensembles."""
    ap = base_parser(OUT_DIR, description=__doc__)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--ensembles", nargs="+", choices=ENSEMBLES, default=ENSEMBLES)
    ap.add_argument("--controllers", type=int, default=0)
    args = ap.parse_args()
    for name in args.ensembles:
        count = len(ensemble(name)[2])
        if args.controllers:
            count = min(count, args.controllers)
        items = [(name, i, args.FT) for i in range(count)]
        if args.jobs > 1:
            with ProcessPoolExecutor(max_workers=args.jobs) as ex:
                batches = list(ex.map(task, items, chunksize=1))
        else:
            batches = [task(item) for item in items]
        rows = [r for batch in batches for r in batch]
        write_rows(args.out / f"circuit_{name}_{args.FT:g}.csv", rows, FIELDS)


if __name__ == "__main__":
    main()

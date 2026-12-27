#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Both ends of the Kosut-Lidar-Rabitz trajectory radius M^K_tv.

Every controller and structure of the KLR comparison ensembles:
single-qubit pi pulse, CNOT ensemble, CNOT duration sweep,
three-qubit ensemble, four-qubit chain. Bracket of
qrobustness.kosut.trajectory_margin_bracket. Lower end: trajectory
margin of the other drivers (upper bounds on the measures:
triangle, Gram, qubit dual grid). Upper end: bounds the radius
Theorem 1 certifies with the exact trajectory measures, for every
constant shift of both shift families, from lower bounds on the
measures of explicit sign patterns. Both for trace amplitude F_0
(average) and worst-case amplitude F_wc (nominal error absorbed
angularly; single-qubit pulse uses F_0 = 1, as its driver). Peer:
matlab/examples/run_klr_trajectory_bracket.m.

Options: --FT, --out, --ensembles (default all), --limit N (first N
of each ensemble), --jobs (worker processes, default 1).

Writes results/time-bandwidth-bound-python/klr_tv_bracket_<ens>_<FT>.csv,
<ens> in single_qubit, cnot, duration, threeq, scaling4q. One row
per controller and structure. Keys: structure; controller, seed for
cnot, threeq, scaling4q; tf, tau, seed for duration.
    fid, fidwc: F_0 and F_wc.
    KMtv_lo, KMtv_hi: bracket of M^K_tv (average). KMtv_hi_shift:
        upper end at the lower end's shift. klr_shift, klr_family:
        that shift and family. klr_shift_hi, klr_family_hi: where
        the upper end is attained. klr_gap: relative slack of the
        supremum search.
    KMtvwc_*, klr_*_wc: the same with F_wc.
    wavgtraj, wdevtraj: upper bounds on Omega_avg and Omega_avg^dev
        behind KMtv_lo; wavgtraj_lo, wdevtraj_lo: lower bounds of
        the maximising sign pattern at that shift; pieces: pieces
        per interval.
"""

from __future__ import annotations

import json
import os
from multiprocessing import Pool
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

from _drivers import (  # noqa: E402
    DEFAULT_MAX_ERROR,
    PAULI_X,
    PAULI_Z,
    base_parser,
    cnot_model,
    load_ensemble,
    write_rows,
)
from qrobustness import dH_structure, perturbed_hamiltonians  # noqa: E402
from qrobustness import kosut  # noqa: E402
from qrobustness.core import gate_fidelity, propagator  # noqa: E402
from qrobustness.worstcase import worst_case_amplitude  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/time-bandwidth-bound-python"
ENSEMBLES = ("single_qubit", "cnot", "duration", "threeq", "scaling4q")
CNOT_DIR = ROOT / "data/controllers/cnot_tf4_K20_lbfgs"
SCALING_DIR = ROOT / "data/controllers/chain4q_tf24_K96_lbfgs"
DURATION_JSON = ROOT / "results/cnot-enclosed/duration_sweep_controllers.json"


def _bracket_columns(H_list, dH, dt, ft, F0, Fwc, *, nominal=True):
    """The bracket columns for one structure (average and worst case)."""
    eps = [max(0.0, 1.0 - F) if nominal else 0.0 for F in (F0, Fwc)]
    pair = kosut.trajectory_margin_brackets(H_list, dH, dt, ft, nominal_errors=eps)
    row = {}
    for tag, b in zip(("", "wc"), pair, strict=True):
        sfx = "_wc" if tag else ""
        row[f"KMtv{tag}_lo"] = b.lo
        row[f"KMtv{tag}_hi"] = b.hi
        row[f"KMtv{tag}_hi_shift"] = b.hi_at_shift
        row[f"klr_shift{sfx}"] = b.shift
        row[f"klr_family{sfx}"] = b.family
        row[f"klr_shift_hi{sfx}"] = b.d_hi
        row[f"klr_family_hi{sfx}"] = b.family_hi
        row[f"klr_gap{sfx}"] = b.gap
    avg = pair[0]
    row["wavgtraj"] = avg.rates.w_avg_traj
    row["wavgtraj_lo"] = avg.w_avg_traj_lo
    row["wdevtraj"] = avg.rates.w_dev_traj
    row["wdevtraj_lo"] = avg.w_dev_traj_lo
    row["pieces"] = avg.pieces
    return row


def _fidelities(H_list, dt, target):
    U = propagator(H_list, dt)
    return gate_fidelity(U, target), worst_case_amplitude(U, target)


def _read_rows(path):
    import csv

    with path.open() as f:
        return list(csv.DictReader(f))


def task_single_qubit(index, ft):
    name, s = (("amplitude", 0.5 * np.pi * PAULI_X), ("detuning", 0.5 * PAULI_Z))[index]
    H = [0.5 * np.pi * PAULI_X] * 8
    F0, Fwc = _fidelities(H, 1 / 8, np.array([[0, -1j], [-1j, 0]]))
    row = {"structure": name, "fid": F0, "fidwc": Fwc}
    row.update(_bracket_columns(H, [s] * 8, 1 / 8, ft, F0, Fwc, nominal=False))
    return [row]


def task_cnot(index, ft):
    H0, X1, X2, CNOT = cnot_model()
    r = _read_rows(CNOT_DIR / "controllers.csv")[index]
    u = np.array([[float(r[f"u{j}_{k}"]) for k in range(20)] for j in (1, 2)])
    H = [H0 + u[0, k] * X1 + u[1, k] * X2 for k in range(20)]
    F0, Fwc = _fidelities(H, 0.2, CNOT)
    rows = []
    for name, dH in (
        ("H0", [H0] * 20),
        ("X1", [u[0, k] * X1 for k in range(20)]),
        ("X2", [u[1, k] * X2 for k in range(20)]),
    ):
        row = {"controller": index + 1, "seed": int(r["seed"]), "structure": name}
        row.update({"fid": F0, "fidwc": Fwc})
        row.update(_bracket_columns(H, dH, 0.2, ft, F0, Fwc))
        rows.append(row)
    return rows


def task_duration(index, ft):
    H0, X1, X2, CNOT = cnot_model()
    c = json.loads(DURATION_JSON.read_text())[index]
    u = np.array([[float.fromhex(v) for v in row] for row in c["u"]])
    tau = int(c["tau"])
    dt = float(c["tf"]) / tau
    H = [H0 + u[0, k] * X1 + u[1, k] * X2 for k in range(tau)]
    F0, Fwc = _fidelities(H, dt, CNOT)
    row = {"tf": f"{float(c['tf']):g}", "tau": tau, "seed": int(c["seed"])}
    row.update({"structure": "X1", "fid": F0, "fidwc": Fwc})
    row.update(_bracket_columns(H, [u[0, k] * X1 for k in range(tau)], dt, ft, F0, Fwc))
    return [row]


def task_threeq(index, ft):
    problem, controllers = load_ensemble(max_error=DEFAULT_MAX_ERROR)
    c = controllers[index]
    dt = c["tf"] / c["tau"]
    args = (problem["H0"], problem["H1"], problem["H2"], c["u1"], c["u2"])
    rows = []
    for tag in ("H0", "H1", "H2"):
        H = perturbed_hamiltonians(*args, tag, 0.0)
        dH = dH_structure(*args, tag)
        F0, Fwc = _fidelities(H, dt, problem["Uf"])
        row = {"controller": index + 1, "structure": tag, "fid": F0, "fidwc": Fwc}
        row.update(_bracket_columns(H, dH, dt, ft, F0, Fwc))
        rows.append(row)
    return rows


def task_scaling4q(index, ft):
    prob = np.load(SCALING_DIR / "problem.npz")
    H0, Uf = prob["H0"], prob["Uf"]
    XS = [prob[f"X{q + 1}"] for q in range(4)]
    tau = int(prob["tau"])
    dt = float(prob["tf"]) / tau
    r = _read_rows(SCALING_DIR / "controllers.csv")[index]
    u = np.array([[float(r[f"u{j}_{k}"]) for k in range(tau)] for j in range(1, 5)])
    H = [H0 + sum(u[j, k] * XS[j] for j in range(4)) for k in range(tau)]
    F0, Fwc = _fidelities(H, dt, Uf)
    rows = []
    structs = {"H0": [H0] * tau}
    for j in range(4):
        structs[f"X{j + 1}"] = [u[j, k] * XS[j] for k in range(tau)]
    for name, dH in structs.items():
        row = {"controller": index + 1, "seed": int(r["seed"]), "structure": name}
        row.update({"fid": F0, "fidwc": Fwc})
        row.update(_bracket_columns(H, dH, dt, ft, F0, Fwc))
        rows.append(row)
    return rows


def _count(ens):
    if ens == "single_qubit":
        return 2
    if ens == "cnot":
        return len(_read_rows(CNOT_DIR / "controllers.csv"))
    if ens == "duration":
        return len(json.loads(DURATION_JSON.read_text()))
    if ens == "threeq":
        return len(load_ensemble(max_error=DEFAULT_MAX_ERROR)[1])
    return len(_read_rows(SCALING_DIR / "controllers.csv"))


TASKS = {
    "single_qubit": task_single_qubit,
    "cnot": task_cnot,
    "duration": task_duration,
    "threeq": task_threeq,
    "scaling4q": task_scaling4q,
}


def _run(item):
    ens, index, ft = item
    return TASKS[ens](index, ft)


def main() -> None:
    ap = base_parser(OUT_DIR, description=__doc__)
    ap.add_argument("--ensembles", nargs="*", default=list(ENSEMBLES))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    for ens in args.ensembles:
        if ens not in TASKS:
            raise SystemExit(f"unknown ensemble {ens!r}; expected one of {ENSEMBLES}")
        n = _count(ens)
        n = min(n, args.limit) if args.limit else n
        items = [(ens, i, args.FT) for i in range(n)]
        rows = []
        if args.jobs > 1:
            with Pool(args.jobs) as pool:
                for part in pool.imap(_run, items):
                    rows.extend(part)
                    print(f"  {ens}: {len(rows)} rows", flush=True)
        else:
            for item in items:
                rows.extend(_run(item))
                print(f"  {ens}: {len(rows)} rows", flush=True)
        write_rows(args.out / f"klr_tv_bracket_{ens}_{args.FT:g}.csv", rows)


if __name__ == "__main__":
    main()

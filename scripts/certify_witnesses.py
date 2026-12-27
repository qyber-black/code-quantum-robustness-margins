#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Enclose the adversarial witnesses m_adv that the xQRM tables report.

Floating adversarial searches store budget m_adv and the fidelity of a
violating trajectory, but not the trajectory.

search (repository venv, numpy and scipy only)
    Re-runs, with production arguments and seeds, the deterministic
    searches behind
        tv_bracket_<FT>.csv        (run_multiparameter_case_study.py
                                   --adversary 5: H1, controllers 1-5),
        validity_<FT>.csv          (run_kosut_validity.py, constant class:
                                   every (controller, structure) with a
                                   recorded F < F_T, all grids and budgets),
        single_qubit_<FT>.csv      (run_single_qubit_example.py), and
        robust_vs_nominal_<FT>.csv (run_robust_vs_nominal.py --adversary,
                                   on controls frozen in replay input
                                   cnot_evidence_<FT>.json),
    checks that every reproduced value equals the stored one, and writes
    trajectories to results/adversarial-witnesses-python/.
    validity_<FT>_tv.csv and fs_validity_<FT>.csv record no F < F_T, so
    they have nothing to replay.

enclose (python-flint)
    For every stored violating trajectory, encloses trace amplitude F
    (Arb, exact rational model; xqrm_certify) and worst-case amplitude
    F_wc at an explicit state (upper bound; F_wc <= F, so an average-case
    violation is a worst-case one). Confirmed when the enclosed upper end
    of F is below F_T. Then M_tv <= max_k |delta_k| exactly, the enclosed
    m_adv upper end (amp_hi; never above reported m_adv for a confirmed
    row whose trajectory respects its box). Writes
    results/adversarial-witnesses-enclosed/witnesses_<FT>.csv and
    check_witnesses_<FT>.json.

enclose-trajectories (python-flint)
    Encloses ensemble witnesses of run_adversarial_witnesses.py
    (adversarial-witnesses-python/trajectory_witnesses_<FT>.json; three-
    qubit, CNOT and four-qubit, every structure, average and worst case)
    in the exact models of certify_surveys: trace amplitude F (average
    case) or overlap |<psi|Y' U|psi>| / <psi|psi> at stored state psi
    (worst case), and F_wc. Confirmed when the upper end is below F_T;
    amp_hi = max_k |delta_k| (exact stored floats) rounded up is then an
    upper end of uniform margin M_tv. Writes
    results/adversarial-witnesses-enclosed/trajectory_witnesses_<FT>.csv
    (one row per search, empty columns when none was found) and
    check_trajectory_witnesses_<FT>.json (per ensemble, structure and case:
    counts and median, min and max of amp_hi).

Usage:
    .venv/bin/python scripts/certify_witnesses.py search [--workers N]
    <flint python> scripts/certify_witnesses.py enclose [--workers N]
    <flint python> scripts/certify_witnesses.py enclose-trajectories [--workers N]
--results DIR reads and writes trees under DIR instead of results/
(check_reproducible.py points it at its scratch tree).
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

import numpy as np  # noqa: E402

RES = ROOT / "results"
FT = 0.999
THRESHOLD = Fraction(999, 1000)
SEARCH_OUT = RES / "adversarial-witnesses-python/trajectories_0.999.json"
ENCLOSED = RES / "adversarial-witnesses-enclosed"


def set_results(path):
    """Read and write under ``path`` instead of results/.

    Rebinds RES, SEARCH_OUT and ENCLOSED. The search tasks read RES in the
    pool workers, so each Pool runs this as its initializer as well.
    """
    global RES, SEARCH_OUT, ENCLOSED
    RES = Path(path)
    SEARCH_OUT = RES / "adversarial-witnesses-python/trajectories_0.999.json"
    ENCLOSED = RES / "adversarial-witnesses-enclosed"


DIGITS = 17
#: Relative agreement demanded of a reproduced floating value (bitwise in
#: practice; the slack covers a decimal round trip of the CSV).
REPRO_TOL = 1e-12


def _read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def _close(a, b):
    return abs(a - b) <= REPRO_TOL * max(1.0, abs(a), abs(b))


# ---------------------------------------------------------------------------
# Search (floating)
# ---------------------------------------------------------------------------


def search_tv_bracket(ci):
    """run_multiparameter_case_study.py --adversary 5, controller ci + 1."""
    from qrobustness import dH_structure, iterative_margin, make_fidelity_fn
    from qrobustness import multiparam as mp
    from qrobustness import timevarying as tv

    from _drivers import load_ensemble, three_structure_specs

    problem, controllers = load_ensemble()
    c = controllers[ci]
    dt = c["tf"] / c["tau"]
    specs = three_structure_specs(problem, c)
    _, L = mp.structure_constants(specs, dt, c["tau"], FT, problem["dim"])
    tau = c["tau"]
    H_list = [
        problem["H0"] + c["u1"][k] * problem["H1"] + c["u2"][k] * problem["H2"]
        for k in range(tau)
    ]
    Hhat = dH_structure(
        problem["H0"], problem["H1"], problem["H2"], c["u1"], c["u2"], "H1"
    )
    scalar_fn = make_fidelity_fn(
        problem["H0"],
        problem["H1"],
        problem["H2"],
        c["u1"],
        c["u2"],
        problem["Uf"],
        dt,
        "H1",
    )
    F0 = scalar_fn(0.0)
    r0 = tv.uniform_margin(L[1], F0, FT)
    M = iterative_margin(scalar_fn, L[1], FT, margin_tol=1e-8).M
    br = tv.adversarial_upper_bound(
        H_list,
        Hhat,
        dt,
        problem["Uf"],
        FT,
        r0,
        2.0 * M,
        rel_tol=2e-2,
        seed=1000 + ci,
        n_starts=4,
        starts="legacy",
        maxiter=200,
    )
    stored = _read(RES / "multiparameter-margin-python/tv_bracket_0.999.csv")[ci]
    return {
        "source": "tv_bracket",
        "model": "threeq",
        "controller": ci + 1,
        "structure": "H1",
        "refinement": 1,
        "budget_factor": 1.0,
        "m": br.m_adv,
        "m_reported": float(stored["m_adv"]),
        "F_float": br.F_at_adv,
        "F_reported": float(stored["F_at_adv"]),
        "reproduced": _close(br.m_adv, float(stored["m_adv"]))
        and _close(br.F_at_adv, float(stored["F_at_adv"])),
        "delta": None if br.delta_adv is None else [float(x) for x in br.delta_adv],
    }


def search_validity(job):
    """run_kosut_validity.py (constant class, production flags), one pair."""
    i, tag = job
    from qrobustness import (
        dH_structure,
        load_controllers,
        load_problem,
        perturbed_hamiltonians,
        uncertainty_rates,
    )
    from qrobustness.kosut import margin as kosut_margin
    from qrobustness.lengthspace import refine as refine_lists
    from qrobustness.timevarying import adversarial_fidelity

    from _drivers import (
        ATTACK_STARTS,
        CTRL,
        DEFAULT_MAX_ERROR,
        REFINEMENTS,
        SEED_STRIDE_CTRL,
        SEED_STRIDE_REFINEMENT,
        SEED_STRIDE_STRUCTURE,
    )

    structures = ("H0", "H1", "H2")
    problem = load_problem(CTRL / "problem9.mat")
    c = load_controllers(CTRL / "controllers.csv", DEFAULT_MAX_ERROR)[i]
    dt = c["tf"] / c["tau"]
    args = (problem["H0"], problem["H1"], problem["H2"], c["u1"], c["u2"], tag)
    H_list = perturbed_hamiltonians(*args, 0.0)
    dH = dH_structure(*args)
    rates = uncertainty_rates(H_list, dH, dt)
    KM = kosut_margin(
        rates,
        FT,
        nominal_error=c["error"],
        absorption="angular",
        uncertainty="constant",
    )
    stored = {
        (int(r["controller"]), r["structure"]): r
        for r in _read(RES / "time-bandwidth-bound-python/validity_0.999.csv")
    }[(i + 1, tag)]
    out = []
    for g, q in enumerate(REFINEMENTS):
        Hg, Hhatg = refine_lists(H_list, dH, q)
        for b, fac in enumerate((1.0, 1.05)):
            m = fac * KM
            Fmin, delta, _ = adversarial_fidelity(
                Hg,
                Hhatg,
                dt / q,
                problem["Uf"],
                m,
                n_starts=ATTACK_STARTS,
                maxiter=400,
                seed=20260731
                + SEED_STRIDE_CTRL * i
                + SEED_STRIDE_STRUCTURE * structures.index(tag)
                + SEED_STRIDE_REFINEMENT * g
                + b,
                starts="mixed",
            )
            label = "grid" if q == 1 else f"x{q}"
            key = f"Fmin_{'m1' if fac == 1.0 else 'm105'}_{label}"
            reported = float(stored[key])
            out.append(
                {
                    "source": "validity",
                    "model": "threeq",
                    "controller": i + 1,
                    "structure": tag,
                    "refinement": q,
                    "budget_factor": fac,
                    "m": m,
                    "m_reported": float(stored["KM"]) * fac,
                    "F_float": Fmin,
                    "F_reported": reported,
                    "reproduced": _close(Fmin, reported)
                    and _close(KM, float(stored["KM"])),
                    "delta": [float(x) for x in delta] if Fmin < FT else None,
                }
            )
    return out


def search_singlequbit(index):
    """run_single_qubit_example.py, structure ``index`` (amplitude, detuning)."""
    from scipy.linalg import expm

    from qrobustness import iterative_margin, lipschitz_constant, structure_constant
    from qrobustness.core import gate_fidelity, propagator
    from qrobustness.timevarying import adversarial_upper_bound, fs_margin
    from qrobustness.timevarying import uniform_margin

    from _drivers import DEFAULT_ETA

    px = np.array([[0, 1], [1, 0]], dtype=complex)
    pz = np.array([[1, 0], [0, -1]], dtype=complex)
    tau, T = 8, 1.0
    dt = T / tau
    H = 0.5 * np.pi * px
    H_list = [H] * tau
    Uf = expm(-1j * T * H)
    F0 = gate_fidelity(propagator(H_list, dt), Uf)
    tag, dH = (("amplitude", [0.5 * np.pi * px] * tau), ("detuning", [0.5 * pz] * tau))[
        index
    ]
    C = structure_constant("control", dH[0], dt, tau, np.ones(tau))
    L = lipschitz_constant(FT, 2, C)

    def fid_fn(mu):
        return gate_fidelity(
            propagator([H_list[k] + mu * dH[k] for k in range(tau)], dt), Uf
        )

    res = iterative_margin(fid_fn, L, FT, mu0=0.0, eta=DEFAULT_ETA, margin_tol=1e-8)
    r0 = uniform_margin(L, F0, FT)
    fs = fs_margin(dH, dt, F0, FT, r0=r0)
    br = adversarial_upper_bound(
        H_list,
        dH,
        dt,
        Uf,
        FT,
        fs.r,
        1.05 * max(float(res.M_upper), fs.r),
        seed=1,
        n_starts=4,
        starts="legacy",
        maxiter=200,
    )
    stored = _read(RES / "single-qubit-python/single_qubit_0.999.csv")[index]
    return {
        "source": "singlequbit",
        "model": "singlequbit",
        "controller": 0,
        "structure": tag,
        "refinement": 1,
        "budget_factor": 1.0,
        "m": br.m_adv,
        "m_reported": float(stored["m_adv"]),
        "F_float": br.F_at_adv,
        "F_reported": float("nan"),
        "reproduced": _close(br.m_adv, float(stored["m_adv"])),
        "delta": None if br.delta_adv is None else [float(x) for x in br.delta_adv],
    }


def search_cnot(job):
    """run_robust_vs_nominal.py --adversary on frozen controls, one channel."""
    kind, seed, channel, controls = job
    from qrobustness import iterative_margin, lipschitz_constant, structure_constant
    from qrobustness.core import gate_fidelity, propagator
    from qrobustness.timevarying import adversarial_upper_bound, fs_margin

    from _drivers import DEFAULT_ETA, cnot_model

    H0, X1, X2, CNOT = cnot_model()
    u = np.asarray(controls, dtype=float)
    tau, dt = 20, 4.0 / 20
    H_list = [H0 + u[0, k] * X1 + u[1, k] * X2 for k in range(tau)]
    F0 = gate_fidelity(propagator(H_list, dt), CNOT)
    tag = ("X1", "X2")[channel]
    X = (X1, X2)[channel]
    dH = [u[channel, k] * X for k in range(tau)]
    C = structure_constant("control", X, dt, tau, u[channel])
    L = lipschitz_constant(FT, 4, C)

    def fid_fn(mu):
        return gate_fidelity(
            propagator([H_list[k] + mu * dH[k] for k in range(tau)], dt), CNOT
        )

    M = float(
        iterative_margin(fid_fn, L, FT, mu0=0.0, eta=DEFAULT_ETA, margin_tol=1e-8).M
    )
    rfs = fs_margin(dH, dt, F0, FT).r_fs
    br = adversarial_upper_bound(
        H_list,
        dH,
        dt,
        CNOT,
        FT,
        rfs,
        2.0 * M,
        rel_tol=5e-2,
        seed=seed + 1000 * (1 + channel),
        n_starts=4,
        starts="legacy",
        maxiter=200,
    )
    stored = {
        (int(r["seed"]), r["kind"]): r
        for r in _read(RES / "cnot-python/robust_vs_nominal_0.999.csv")
    }[(seed, kind)]
    delta = None
    if br.delta_adv is not None:
        f = gate_fidelity(
            propagator(
                [
                    h + float(d) * s
                    for h, d, s in zip(H_list, br.delta_adv, dH, strict=True)
                ],
                dt,
            ),
            CNOT,
        )
        if f < FT:
            delta = [float(x) for x in br.delta_adv]
    m_reported = float(stored[f"madv_{tag}"])
    return {
        "source": "robust_vs_nominal",
        "model": "cnot",
        "controller": f"{kind} {seed}",
        "structure": tag,
        "refinement": 1,
        "budget_factor": 1.0,
        "m": br.m_adv,
        "m_reported": m_reported,
        "F_float": br.F_at_adv,
        "F_reported": float(stored[f"madvF_{tag}"]),
        "reproduced": _close(br.m_adv, m_reported) and _close(F0, float(stored["fid"])),
        "delta": delta,
        "controls": [[float(v) for v in row] for row in u],
    }


def _call(item):
    fn, arg = item
    return fn(arg)


def search(workers):
    validity = _read(RES / "time-bandwidth-bound-python/validity_0.999.csv")
    pairs = sorted(
        {
            (int(r["controller"]) - 1, r["structure"])
            for r in validity
            if any(
                k.startswith("Fmin_") and r[k] not in ("", "nan") and float(r[k]) < FT
                for k in r
            )
        }
    )
    evidence = json.loads((RES / "cnot-python/cnot_evidence_0.999.json").read_text())
    items = [(search_tv_bracket, ci) for ci in range(5)]
    items += [(search_validity, p) for p in pairs]
    items += [(search_singlequbit, k) for k in range(2)]
    items += [
        (search_cnot, (c["kind"], c["seed"], ch, c["controls"]))
        for c in evidence["controllers"]
        for ch in range(2)
    ]
    t0 = time.time()
    with Pool(workers, initializer=set_results, initargs=(RES,)) as pool:
        results = pool.map(_call, items, chunksize=1)
    rows = []
    for r in results:
        rows.extend(r if isinstance(r, list) else [r])
    SEARCH_OUT.parent.mkdir(parents=True, exist_ok=True)
    SEARCH_OUT.write_text(
        json.dumps({"threshold": "0.999", "witnesses": rows}, indent=1) + "\n",
        encoding="ascii",
    )
    bad = [r for r in rows if not r["reproduced"]]
    print(
        f"{len(rows)} searches, {sum(r['delta'] is not None for r in rows)} "
        f"violating trajectories, {len(bad)} not reproduced, "
        f"{time.time() - t0:.0f} s"
    )
    for r in bad:
        print(
            f"  not reproduced: {r['source']} {r['controller']} {r['structure']} "
            f"q={r['refinement']} m={r['m']!r} (reported {r['m_reported']!r}) "
            f"F={r['F_float']!r} (reported {r['F_reported']!r})"
        )


# ---------------------------------------------------------------------------
# Enclosure
# ---------------------------------------------------------------------------


def _model(row):
    """Exact model: target, nominal Hamiltonians, structures, durations."""
    from flint import acb_mat, arb

    import xqrm_certify as xc
    from xqrm_enclosures import ball

    q = int(row["refinement"])
    if row["model"] == "threeq":
        from certify_surveys import threeq_model

        h, stored, ctrls = threeq_model()
        c = ctrls[int(row["controller"]) - 1]
        hams = [
            h[0] + ball(a) * h[1] + ball(b) * h[2]
            for a, b in zip(c["u"][0], c["u"][1], strict=True)
        ]
        j = {"H0": 0, "H1": 1, "H2": 2}[row["structure"]]
        structs = (
            [h[0]] * c["tau"] if j == 0 else [ball(a) * h[j] for a in c["u"][j - 1]]
        )
        dt = c["dt"]
        target = xc.Target(stored)
    elif row["model"] == "singlequbit":
        x = acb_mat([[0, 1], [1, 0]])
        z = acb_mat([[1, 0], [0, -1]])
        h = (arb.pi() / 2) * x
        hams = [h] * 8
        structs = [h if row["structure"] == "amplitude" else z / 2] * 8
        dt = Fraction(1, 8)
        target = xc.Target(acb_mat([[0, -1j], [-1j, 0]]))
    else:
        from certify_surveys import cnot_model

        h0, x1, x2, cnot = cnot_model()
        u = [[Fraction(v) for v in r] for r in row["controls"]]
        hams = [h0 + ball(a) * x1 + ball(b) * x2 for a, b in zip(*u, strict=True)]
        xj = (x1, x2)[int(row["structure"][1]) - 1]
        structs = [ball(a) * xj for a in u[int(row["structure"][1]) - 1]]
        dt = Fraction(1, 5)
        target = xc.Target(cnot)
    hams = [hk for hk in hams for _ in range(q)]
    structs = [sk for sk in structs for _ in range(q)]
    return target, hams, structs, dt / q


#: Working precisions tried in turn until the decision is reached.
LADDER = (128, 256, 512, 1024)


def enclose_row(row):
    from flint import ctx

    import xqrm_certify as xc
    from xqrm_enclosures import ball

    t0 = time.time()
    delta = [Fraction(d) for d in row["delta"]]
    out = {
        "source": row["source"],
        "controller": row["controller"],
        "structure": row["structure"],
        "refinement": row["refinement"],
        "budget_factor": row["budget_factor"],
        "reproduced": int(row["reproduced"]),
        "m_reported": repr(row["m_reported"]),
        "F_float": repr(row["F_float"]),
    }
    amplitude = max(abs(d) for d in delta)
    for precision in LADDER:
        with ctx.workprec(precision):
            target, hams, structs, dt = _model(row)
            gens = [
                h + ball(d) * s for h, s, d in zip(hams, structs, delta, strict=True)
            ]
            u = xc.unitary(gens, [dt] * len(gens))
            f_lo, f_hi = xc.amplitude_interval(target, u)
            if f_hi < THRESHOLD or f_lo > THRESHOLD or precision == LADDER[-1]:
                wc = xc.worst_case_interval(target, u, f_hi)
                break
    n = target.n
    out.update(
        {
            "steps": len(delta),
            "precision": precision,
            "amp_hi": xc.decimal_up(amplitude, DIGITS),
            "amp_le_m_reported": amplitude <= Fraction(row["m_reported"]),
            "F_lo": xc.decimal_down(f_lo, DIGITS),
            "F_hi": xc.decimal_up(f_hi, DIGITS),
            "Fwc_lo": xc.decimal_down(wc.lower, DIGITS),
            "Fwc_hi": xc.decimal_up(wc.upper, DIGITS),
            "violated": int(f_hi < THRESHOLD),
            "violated_wc": int(wc.upper < THRESHOLD),
            # Distance of the floating value from the enclosure: rounding of
            # the floating search, not an error of either.
            "float_gap": f"{float(max(f_lo - Fraction(row['F_float']), Fraction(row['F_float']) - f_hi, Fraction(0))):.3e}",
            "dim": n,
            "seconds": f"{time.time() - t0:.1f}",
        }
    )
    return out


def enclose(workers):
    data = json.loads(SEARCH_OUT.read_text())
    rows = [r for r in data["witnesses"] if r["delta"] is not None]
    t0 = time.time()
    with Pool(workers, initializer=set_results, initargs=(RES,)) as pool:
        results = pool.map(enclose_row, rows, chunksize=1)
    ENCLOSED.mkdir(parents=True, exist_ok=True)
    path = ENCLOSED / "witnesses_0.999.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    summary = {}
    for r in results:
        s = summary.setdefault(
            r["source"],
            {"trajectories": 0, "violated": 0, "violated_wc": 0, "max_float_gap": 0.0},
        )
        s["trajectories"] += 1
        s["violated"] += r["violated"]
        s["violated_wc"] += r["violated_wc"]
        s["max_float_gap"] = max(s["max_float_gap"], float(r["float_gap"]))
    searched = {}
    for r in data["witnesses"]:
        s = searched.setdefault(r["source"], {"searches": 0, "not_reproduced": 0})
        s["searches"] += 1
        s["not_reproduced"] += int(not r["reproduced"])
    check = {
        "threshold": data["threshold"],
        "enclosed": summary,
        "searched": searched,
        "amplitude_above_reported_m_adv": [
            {k: r[k] for k in ("source", "controller", "structure", "refinement")}
            for r in results
            if not r["amp_le_m_reported"]
        ],
        "not_violated": [
            {k: r[k] for k in ("source", "controller", "structure", "refinement")}
            for r in results
            if not r["violated"]
        ],
        "seconds": round(time.time() - t0, 1),
    }
    (ENCLOSED / "check_witnesses_0.999.json").write_text(
        json.dumps(check, indent=1) + "\n", encoding="ascii"
    )
    print(json.dumps(check, indent=1))


# ---------------------------------------------------------------------------
# Ensemble trajectory witnesses (run_adversarial_witnesses.py)
# ---------------------------------------------------------------------------


def _trajectory_paths():
    """Input JSON, output CSV and check JSON of enclose-trajectories under RES."""
    return (
        RES / "adversarial-witnesses-python/trajectory_witnesses_0.999.json",
        RES / "adversarial-witnesses-enclosed/trajectory_witnesses_0.999.csv",
        RES / "adversarial-witnesses-enclosed/check_trajectory_witnesses_0.999.json",
    )


def _ensemble_model(name, controller, tag, refine):
    """Exact model of one (ensemble, controller, structure).

    Refined ``refine`` times.
    """
    import xqrm_certify as xc
    from xqrm_enclosures import ball

    import certify_surveys as cs

    ci = int(controller) - 1
    if name == "threeq":
        h, stored, ctrls = cs.threeq_model()
        c = ctrls[ci]
        hams = [
            h[0] + ball(a) * h[1] + ball(b) * h[2]
            for a, b in zip(c["u"][0], c["u"][1], strict=True)
        ]
        j = {"H0": 0, "H1": 1, "H2": 2}[tag]
        structs = (
            [h[0]] * c["tau"] if j == 0 else [ball(a) * h[j] for a in c["u"][j - 1]]
        )
        dt = c["dt"]
    else:
        if name == "cnot":
            h0, x1, x2, stored = cs.cnot_model()
            xs = [x1, x2]
            u = cs.read_cnot_controllers()[ci]["u"]
            dt = Fraction(4, 20)
        else:
            h0, xs, stored = cs.scaling_model()
            u = cs.read_scaling_controllers()[ci]["u"]
            dt = Fraction(24, 96)
        hams = []
        for k in range(len(u[0])):
            hk = h0
            for j, xj in enumerate(xs):
                hk = hk + ball(u[j][k]) * xj
            hams.append(hk)
        if tag == "H0":
            structs = [h0] * len(u[0])
        else:
            j = int(tag[1:]) - 1
            structs = [ball(a) * xs[j] for a in u[j]]
    hams = [hk for hk in hams for _ in range(refine)]
    structs = [sk for sk in structs for _ in range(refine)]
    return xc.Target(stored), hams, structs, dt / refine


def _overlap_interval(target, u, psi):
    """Rational enclosure of |<psi|Y' U|psi>| / <psi|psi> for an explicit state.

    The stored target U_s differs from its polar factor Y by at most eps in
    the spectral norm, which widens both ends by eps.
    """
    from flint import acb_mat

    import xqrm_certify as xc
    from xqrm_enclosures import ball, bounds

    p = acb_mat([[xc.cball(v)] for v in psi])
    pd = xc.adjoint(p)
    value = abs((pd * target.dag * u * p)[0, 0]) / (pd * p)[0, 0].real
    lo, hi = bounds(value)
    if target.eps:
        lo, hi = lo - xc.upper(ball(target.eps)), hi + xc.upper(ball(target.eps))
    return xc.clamp_interval(lo, hi)


def enclose_trajectory(item):
    """Enclose one ensemble witness: F (or the overlap at psi) and F_wc."""
    from flint import ctx

    import xqrm_certify as xc
    from xqrm_enclosures import ball

    row, traj, refine = item
    t0 = time.time()
    out = {
        "ensemble": row["ensemble"],
        "controller": row["controller"],
        "structure": row["structure"],
        "case": row["case"],
        "found": row["found"],
        "steps": "",
        "precision": "",
        "m_adv_float": row["m_adv"],
        "amp_hi": "",
        "F_float": row["F_adv"],
        "F_lo": "",
        "F_hi": "",
        "Fwc_lo": "",
        "Fwc_hi": "",
        "violated": 0,
        "float_gap": "",
        "dim": "",
        "seconds": "",
    }
    if not int(row["found"]) or traj["delta"] is None:
        return out
    delta = [Fraction(d) for d in traj["delta"]]
    psi = None
    if row["case"] == "wc":
        psi = [
            complex(a, b) for a, b in zip(traj["psi_re"], traj["psi_im"], strict=True)
        ]
    amplitude = max(abs(d) for d in delta)
    for precision in LADDER:
        with ctx.workprec(precision):
            target, hams, structs, dt = _ensemble_model(
                row["ensemble"], row["controller"], row["structure"], refine
            )
            gens = [
                h + ball(d) * s for h, s, d in zip(hams, structs, delta, strict=True)
            ]
            u = xc.unitary(gens, [dt] * len(gens))
            a_lo, a_hi = xc.amplitude_interval(target, u)
            f_lo, f_hi = (
                (a_lo, a_hi) if psi is None else _overlap_interval(target, u, psi)
            )
            if f_hi < THRESHOLD or f_lo > THRESHOLD or precision == LADDER[-1]:
                wc = xc.worst_case_interval(target, u, a_hi)
                break
    f_float = Fraction(float(row["F_adv"]))
    out.update(
        {
            "steps": len(delta),
            "precision": precision,
            "amp_hi": xc.decimal_up(amplitude, DIGITS),
            "F_lo": xc.decimal_down(f_lo, DIGITS),
            "F_hi": xc.decimal_up(f_hi, DIGITS),
            "Fwc_lo": xc.decimal_down(wc.lower, DIGITS),
            "Fwc_hi": xc.decimal_up(wc.upper, DIGITS),
            "violated": int(f_hi < THRESHOLD),
            "float_gap": f"{float(max(f_lo - f_float, f_float - f_hi, Fraction(0))):.3e}",
            "dim": target.n,
            "seconds": f"{time.time() - t0:.1f}",
        }
    )
    return out


def _summary(values):
    if not values:
        return {"n": 0}
    v = sorted(values)
    return {
        "n": len(v),
        "median": f"{float(np.median(v)):.6e}",
        "min": f"{v[0]:.6e}",
        "max": f"{v[-1]:.6e}",
    }


def enclose_trajectories(workers):
    src, dst, check_path = _trajectory_paths()
    data = json.loads(src.read_text())
    refine = int(data["settings"].get("refine", 1))
    rows = _read(src.with_suffix(".csv"))
    trajs = {
        (t["ensemble"], int(t["controller"]), t["structure"], t["case"]): t
        for t in data["witnesses"]
    }
    items = [
        (
            r,
            trajs[(r["ensemble"], int(r["controller"]), r["structure"], r["case"])],
            refine,
        )
        for r in rows
    ]
    t0 = time.time()
    with Pool(workers, initializer=set_results, initargs=(RES,)) as pool:
        results = pool.map(enclose_trajectory, items, chunksize=1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    groups = {}
    for r in results:
        key = f"{r['ensemble']} {r['structure']} {r['case']}"
        g = groups.setdefault(
            key, {"searches": 0, "found": 0, "violated": 0, "amp": [], "gap": 0.0}
        )
        g["searches"] += 1
        g["found"] += int(r["found"])
        g["violated"] += r["violated"]
        if r["violated"]:
            g["amp"].append(float(r["amp_hi"]))
            g["gap"] = max(g["gap"], float(r["float_gap"]))
    check = {
        "threshold": data["threshold"],
        "refine": refine,
        "groups": {
            k: {
                "searches": g["searches"],
                "found": g["found"],
                "violated": g["violated"],
                "max_float_gap": f"{g['gap']:.3e}",
                "m_adv_hi": _summary(g["amp"]),
            }
            for k, g in groups.items()
        },
        "not_found": [
            {k: r[k] for k in ("ensemble", "controller", "structure", "case")}
            for r in results
            if not int(r["found"])
        ],
        "found_not_violated": [
            {k: r[k] for k in ("ensemble", "controller", "structure", "case")}
            for r in results
            if int(r["found"]) and not r["violated"]
        ],
        "seconds": round(time.time() - t0, 1),
    }
    check_path.write_text(json.dumps(check, indent=1) + "\n", encoding="ascii")
    print(json.dumps({k: v for k, v in check.items() if k != "groups"}, indent=1))
    for k, g in check["groups"].items():
        s = g["m_adv_hi"]
        print(
            f"{k:18s} {g['violated']:3d}/{g['searches']:3d} enclosed  "
            f"median {s.get('median', '-')} [{s.get('min', '-')}, {s.get('max', '-')}]"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("search", "enclose", "enclose-trajectories"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results",
        help="results tree to read and write (default: %(default)s)",
    )
    args = parser.parse_args()
    set_results(args.results)
    {
        "search": search,
        "enclose": enclose,
        "enclose-trajectories": enclose_trajectories,
    }[args.stage](args.workers)


if __name__ == "__main__":
    main()

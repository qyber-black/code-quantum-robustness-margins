#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Enclose the survey margins of the xQRM paper in ball arithmetic.

The script recomputes, for the paper-table controllers and structures, nominal
fidelities, one-step radii r_0 and r_FS and iterated directional margin
M, for average-case trace amplitude and worst-case amplitude over input
states, with Arb (xqrm_certify). Values are rational enclosures written
with outward decimal rounding: "_lo" lower bound, "_hi" upper bound. For
M, "_lo" is a certified safe prefix and "_hi" an enclosed unsafe witness
(empty if none was found below the cap). Open-system rate margins use
process fidelity, threshold F_T^2, and rate radius (F - F_T^2) / L with
L = t_f n (diamond norm 2n of the common-rate structure, closed form).

Floating values of the existing result trees are then compared with the
enclosures. Next to each CSV, check_<name>.json records counts inside,
below and above each bracket and every disagreement.

Surveys (positional, any subset): cnot, duration, threeq, scaling,
singlequbit, open, states. Options: --workers, --controllers (first N,
0 = all), --results DIR (default results/; check_reproducible.py points
it at its scratch tree). Duration reads controllers written by
"dump-duration"; run that first, alone, with the repository venv (no
python-flint). run_duration_sweep.py does not store its controllers;
only the venv's numpy and scipy reproduce them bit for bit.

Writes <results>/<tree>-enclosed/:
    cnot-enclosed/cnot_margins_0.999.csv, cnot_dephasing_0.999.csv,
        duration_sweep_0.999.csv, duration_sweep_controllers.json
    multiparameter-margin-enclosed/rays_0.999.csv
    scaling-enclosed/scaling4q_margins_0.999.csv
    single-qubit-enclosed/single_qubit_0.999.csv
    lindblad-margin-enclosed/open_rates_0.999.csv
    state-examples-enclosed/ghz_detuning_0.999.csv, ghz_dephasing_0.999.csv
"""

from __future__ import annotations

import os

# One BLAS thread per worker keeps the floating candidates deterministic.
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

try:
    from flint import acb_mat, arb, ctx

    import xqrm_certify as xc
    from xqrm_enclosures import ball
except ImportError:  # the repository venv, which only runs dump-duration
    acb_mat = arb = ctx = xc = ball = None
else:
    # Every enclosure, including the models' pi, at the working precision.
    ctx.prec = xc.PRECISION

THRESHOLD = Fraction(999, 1000)
#: Ray cap for multiplicative and additive coherent structures.
CAP = Fraction(4)
#: Ray cap for the rates.
RATE_CAP = Fraction(1, 10)
DIGITS = 17
#: Widest nominal fidelity enclosure accepted; wider means too few bits.
WIDTH_LIMIT = Fraction(1, 1 << 30)
RES = ROOT / "results"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

PAULI = {
    "I": [[1, 0], [0, 1]],
    "X": [[0, 1], [1, 0]],
    "Z": [[1, 0], [0, -1]],
    "SM": [[0, 0], [1, 0]],
    "Y": [[0, -1j], [1j, 0]],
}


def local(op, q, nq):
    """acb_mat of a single-qubit operator on qubit q (qubit 0 most significant)."""
    out = acb_mat(PAULI[op] if q == 0 else PAULI["I"])
    for j in range(1, nq):
        out = xc.kron(out, acb_mat(PAULI[op] if j == q else PAULI["I"]))
    return out


def cnot_model():
    """H0 = pi Z1 Z2 + (pi/10)(Z1 - Z2), X1, X2 and the CNOT target."""
    pi = arb.pi()
    h0 = pi * xc.rational_matrix(
        [
            [1, 0, 0, 0],
            [0, Fraction(-4, 5), 0, 0],
            [0, 0, Fraction(-6, 5), 0],
            [0, 0, 0, 1],
        ]
    )
    x1, x2 = local("X", 0, 2), local("X", 1, 2)
    cnot = acb_mat([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    return h0, x1, x2, cnot


def read_cnot_controllers():
    path = ROOT / "data/controllers/cnot_tf4_K20_lbfgs/controllers.csv"
    out = []
    for r in csv.DictReader(path.open()):
        out.append(
            {
                "seed": int(r["seed"]),
                "u": [
                    [Fraction(float(r[f"u{j}_{k}"])) for k in range(20)] for j in (1, 2)
                ],
            }
        )
    return out


def scaling_model():
    """Four-qubit chain: 2 pi J sum Z Z + 2 pi sum d_q Z_q, X1..X4, stored target."""
    nq = 4
    pi = arb.pi()
    detune = (
        Fraction(11, 100),
        Fraction(-7, 100),
        Fraction(5, 100),
        Fraction(-13, 100),
    )
    h0 = acb_mat(16, 16)
    for q in range(nq - 1):
        h0 += pi * (local("Z", q, nq) * local("Z", q + 1, nq))  # 2 pi J, J = 1/2
    for q, d in enumerate(detune):
        h0 += 2 * pi * ball(d) * local("Z", q, nq)
    xs = [local("X", q, nq) for q in range(nq)]
    data = np.load(ROOT / "data/controllers/chain4q_tf24_K96_lbfgs/problem.npz")
    if np.max(np.abs(np.asarray(data["H0"]) - xc.midpoint(h0))) > 1e-12:
        raise SystemExit("stored four-qubit drift disagrees with the exact model")
    return h0, xs, xc.exact_matrix(data["Uf"])


def read_scaling_controllers():
    path = ROOT / "data/controllers/chain4q_tf24_K96_lbfgs/controllers.csv"
    out = []
    for r in csv.DictReader(path.open()):
        out.append(
            {
                "seed": int(r["seed"]),
                "u": [
                    [Fraction(float(r[f"u{j}_{k}"])) for k in range(96)]
                    for j in range(1, 5)
                ],
            }
        )
    return out


def threeq_model():
    from _drivers import load_ensemble

    problem, controllers = load_ensemble()
    h = [xc.exact_matrix(problem[k]) for k in ("H0", "H1", "H2")]
    for k, m in zip(("H0", "H1", "H2"), h, strict=True):
        if not all(
            v.is_exact() and float(v.real.mid()).is_integer() for v in m.entries()
        ):
            raise SystemExit(f"{k} is not an integer matrix")
    target = xc.exact_matrix(problem["Uf"])
    ctrls = []
    for c in controllers:
        tau = int(c["tau"])
        ctrls.append(
            {
                "dt": Fraction(c["tf"]) / tau,
                "tau": tau,
                "tf": Fraction(c["tf"]),
                "u": [[Fraction(float(v)) for v in c[f"u{j}"]] for j in (1, 2)],
            }
        )
    return h, target, ctrls


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def lo(value):
    return "" if value is None else xc.decimal_down(value, DIGITS)


def hi(value):
    return "" if value is None else xc.decimal_up(value, DIGITS)


def scaled(value, scale, upper):
    if value is None or scale is None:
        return value
    v = ball(value) * scale
    return xc.upper(v) if upper else xc.lower(v)


def symmetric(results):
    """Symmetric margin bracket from the two signed rays."""
    low = min(r.lower for r in results.values())
    ups = [r.upper for r in results.values() if r.upper is not None]
    return low, (min(ups) if ups else None)


def closed_row(target, hams, structs, dts, *, scale=None, cap=CAP, precision=None):
    """Every enclosure for one static ray H_k + x S_k, x real.

    ``scale`` multiplies the ray coordinate (direction normalised after the
    fact), as an arb. Inputs must have been built at ``precision`` (default
    xc.PRECISION) or higher.
    """
    with ctx.workprec(precision or xc.PRECISION):
        ray = xc.StaticRay(target, hams, structs, dts)
        speeds = xc.path_speeds(structs, dts)
        f_avg = ray.average(0)
        f_wc = ray.worst(0)
        if f_avg[1] - f_avg[0] > WIDTH_LIMIT:
            raise ArithmeticError(
                f"nominal enclosure width {float(f_avg[1] - f_avg[0]):.1e}: "
                "raise the precision (wrapping)"
            )
        radii = {
            "avg": xc.one_step_radii(
                f_avg, (speeds["avg_lo"], speeds["avg"]), THRESHOLD
            ),
            "wc": xc.one_step_radii(f_wc, (speeds["wc_lo"], speeds["wc"]), THRESHOLD),
        }
        margins = xc.ray_margins(ray, speeds, THRESHOLD, cap=cap)
        # Speeds are per unit of the scaled coordinate s = scale * t.
        inverse = None if scale is None else 1 / scale
        row = {
            "F_lo": lo(f_avg[0]),
            "F_hi": hi(f_avg[1]),
            "Fwc_lo": lo(f_wc[0]),
            "Fwc_hi": hi(f_wc[1]),
            "speed_lo": lo(scaled(speeds["avg_lo"], inverse, False)),
            "speed_hi": hi(scaled(speeds["avg"], inverse, True)),
            "speedwc_lo": lo(scaled(speeds["wc_lo"], inverse, False)),
            "speedwc_hi": hi(scaled(speeds["wc"], inverse, True)),
        }
        # Radii and margins are in units of the ray coordinate; a scale
        # s = scale * t converts them.
        for kind, tag in (("avg", ""), ("wc", "wc")):
            (r0l, r0h), (rfl, rfh) = radii[kind]
            row[f"r0{tag}_lo"] = lo(scaled(r0l, scale, False))
            row[f"r0{tag}_hi"] = hi(scaled(r0h, scale, True))
            row[f"rfs{tag}_lo"] = lo(scaled(rfl, scale, False))
            row[f"rfs{tag}_hi"] = hi(scaled(rfh, scale, True))
            res = margins[kind]
            m_lo, m_hi = symmetric(res)
            row[f"M{tag}_lo"] = lo(scaled(m_lo, scale, False))
            row[f"M{tag}_hi"] = hi(scaled(m_hi, scale, True))
            for sign, name in ((1, "plus"), (-1, "minus")):
                r = res[sign]
                row[f"M{tag}_{name}_lo"] = lo(scaled(r.lower, scale, False))
                row[f"M{tag}_{name}_hi"] = hi(scaled(r.upper, scale, True))
                row[f"M{tag}_{name}_status"] = r.status
                row[f"M{tag}_{name}_n"] = r.enclosures
    return row


def rate_row(
    target, gh_list, structure, dts, lipschitz, *, cap=RATE_CAP, precision=None
):
    """Enclosures for a rate ray G_k + g D, g >= 0, on the process fidelity."""
    threshold = THRESHOLD * THRESHOLD
    with ctx.workprec(precision or xc.PRECISION):
        cache = {}

        def evaluate(g):
            g = Fraction(g)
            if g not in cache:
                gb = ball(g)
                gens = [h + gb * structure for h in gh_list]
                cache[g] = xc.process_interval(target, xc.liouville(gens, dts))
            return cache[g]

        f0 = evaluate(Fraction(0))
        if f0[1] - f0[0] > WIDTH_LIMIT:
            raise ArithmeticError("nominal enclosure too wide: raise the precision")
        res = xc.continue_ray(
            evaluate,
            lambda f: xc.lipschitz_radius(f, threshold, lipschitz),
            threshold,
            cap=cap,
        )
        r0_lo = max(Fraction(0), xc.lower(ball(f0[0] - threshold) / ball(lipschitz)))
        r0_hi = xc.upper(ball(f0[1] - threshold) / ball(lipschitz))
    return {
        "Fpro_lo": lo(f0[0]),
        "Fpro_hi": hi(f0[1]),
        "L": str(lipschitz),
        "r0_lo": lo(r0_lo),
        "r0_hi": hi(r0_hi),
        "M_lo": lo(res.lower),
        "M_hi": hi(res.upper),
        "M_status": res.status,
        "M_n": res.enclosures,
    }


# ---------------------------------------------------------------------------
# Survey tasks (module level, so that the pool can pickle them)
# ---------------------------------------------------------------------------


def task_cnot(index):
    h0, x1, x2, cnot = cnot_model()
    c = read_cnot_controllers()[index]
    target = xc.Target(cnot)
    u1 = [ball(v) for v in c["u"][0]]
    u2 = [ball(v) for v in c["u"][1]]
    hams = [h0 + a * x1 + b * x2 for a, b in zip(u1, u2, strict=True)]
    dts = [Fraction(1, 5)] * 20
    rows = []
    for name, structs in (
        ("H0", [h0] * 20),
        ("X1", [a * x1 for a in u1]),
        ("X2", [b * x2 for b in u2]),
    ):
        t = time.time()
        row = {"controller": index + 1, "seed": c["seed"], "structure": name}
        row.update(closed_row(target, hams, structs, dts))
        row["seconds"] = f"{time.time() - t:.1f}"
        rows.append(row)
    return rows


def task_cnot_dephasing(index):
    h0, x1, x2, cnot = cnot_model()
    c = read_cnot_controllers()[index]
    with ctx.workprec(xc.PRECISION):
        target = xc.Target(cnot)
        u1 = [ball(v) for v in c["u"][0]]
        u2 = [ball(v) for v in c["u"][1]]
        gh = [
            xc.hamiltonian_superop(h0 + a * x1 + b * x2)
            for a, b in zip(u1, u2, strict=True)
        ]
        deph = xc.dissipator(local("Z", 0, 2)) + xc.dissipator(local("Z", 1, 2))
    t = time.time()
    # L = t_f ||sum_q D[Z_q]||_dia / 2 = 4 * 4 / 2.
    row = {"controller": index + 1, "seed": c["seed"], "structure": "dephasing"}
    row.update(rate_row(target, gh, deph, [Fraction(1, 5)] * 20, Fraction(8)))
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


def _threeq_hams(h, c):
    u1 = [ball(v) for v in c["u"][0]]
    u2 = [ball(v) for v in c["u"][1]]
    hams = [h[0] + a * h[1] + b * h[2] for a, b in zip(u1, u2, strict=True)]
    structs = [[h[0]] * c["tau"], [a * h[1] for a in u1], [b * h[2] for b in u2]]
    return hams, structs


#: Axis rays and the four diagonal lines (d and -d give the same line).
THREEQ_RAYS = (
    ("e0", (1, 0, 0)),
    ("e1", (0, 1, 0)),
    ("e2", (0, 0, 1)),
    ("diagppp", (1, 1, 1)),
    ("diagppm", (1, 1, -1)),
    ("diagpmp", (1, -1, 1)),
    ("diagpmm", (1, -1, -1)),
)


def task_threeq(index):
    h, stored, ctrls = threeq_model()
    c = ctrls[index]
    target = xc.Target(stored)
    hams, structs = _threeq_hams(h, c)
    dts = [c["dt"]] * c["tau"]
    rows = []
    for name, d in THREEQ_RAYS:
        t = time.time()
        combined = [
            sum(
                (dj * s[k] for dj, s in zip(d, structs, strict=True) if dj),
                acb_mat(8, 8),
            )
            for k in range(c["tau"])
        ]
        norm = sum(dj * dj for dj in d)
        scale = None if norm == 1 else arb(norm).sqrt()
        row = {"controller": index + 1, "ray": name}
        row.update(closed_row(target, hams, combined, dts, scale=scale))
        row["seconds"] = f"{time.time() - t:.1f}"
        rows.append(row)
    return rows


#: Products of 96 ball matrices of size 16 widen radii by up to about
#: 4^96 = 2^192 (wrapping): 128 bits lose the enclosure, 256 keep it to
#: the width set by the stored-target defect.
SCALING_PRECISION = xc.precision_for(16, 96) if xc else 256
SCALING_STRUCTURES = ("H0", "X1", "X2", "X3", "X4")


def task_scaling(item):
    index, name = item
    with ctx.workprec(SCALING_PRECISION):
        h0, xs, stored = scaling_model()
        c = read_scaling_controllers()[index]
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
    dts = [Fraction(1, 4)] * 96
    t = time.time()
    row = {"controller": index + 1, "seed": c["seed"], "structure": name}
    row.update(closed_row(target, hams, structs, dts, precision=SCALING_PRECISION))
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


def task_singlequbit(index):
    pi = arb.pi()
    x = acb_mat(PAULI["X"])
    z = acb_mat(PAULI["Z"])
    h = (pi / 2) * x
    target = xc.Target(acb_mat([[0, -1j], [-1j, 0]]))
    dts = [Fraction(1, 8)] * 8
    name, structure = (("amplitude", h), ("detuning", z / 2))[index]
    t = time.time()
    row = {"structure": name}
    row.update(closed_row(target, [h] * 8, [structure] * 8, dts))
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


#: Products of 32 ball matrices of size 64 widen the radii by up to 8^32.
OPEN_PRECISION = 256


def task_open(item):
    index, name = item
    h, stored, ctrls = threeq_model()
    c = ctrls[index]
    with ctx.workprec(OPEN_PRECISION):
        target = xc.Target(stored)
        hams, _ = _threeq_hams(h, c)
        gh = [xc.hamiltonian_superop(m) for m in hams]
        deph = sum((xc.dissipator(local("Z", q, 3)) for q in range(3)), acb_mat(64, 64))
        amp = sum((xc.dissipator(local("SM", q, 3)) for q in range(3)), acb_mat(64, 64))
        structure = {"dephasing": deph, "amp_damping": amp, "diagonal": deph + amp}[
            name
        ]
    dts = [c["dt"]] * c["tau"]
    # L = t_f ||sum_q D[V_q]||_dia / 2 = t_f n per common rate, n = 3.
    lipschitz = c["tf"] * 3 * (2 if name == "diagonal" else 1)
    t = time.time()
    row = {"controller": index + 1, "structure": name}
    row.update(
        rate_row(target, gh, structure, dts, lipschitz, precision=OPEN_PRECISION)
    )
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


def task_duration(item):
    tf, tau, seed, u = item
    precision = xc.precision_for(4, tau)
    with ctx.workprec(precision):
        h0, x1, x2, cnot = cnot_model()
        target = xc.Target(cnot)
        u1 = [ball(Fraction(v)) for v in u[0]]
        u2 = [ball(Fraction(v)) for v in u[1]]
        hams = [h0 + a * x1 + b * x2 for a, b in zip(u1, u2, strict=True)]
    dts = [Fraction(tf) / tau] * tau
    t = time.time()
    row = {"tf": f"{tf:g}", "tau": tau, "seed": seed, "structure": "X1"}
    row.update(closed_row(target, hams, [a * x1 for a in u1], dts, precision=precision))
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


# ---------------------------------------------------------------------------
# Duration-sweep controllers (re-synthesised; not stored by the float driver)
# ---------------------------------------------------------------------------


#: The duration-sweep controllers, re-synthesised by dump-duration.
DURATION_CONTROLLERS = RES / "cnot-enclosed/duration_sweep_controllers.json"


def set_results(path):
    """Read and write the result trees under ``path`` instead of results/.

    Rebinds RES and DURATION_CONTROLLERS. Only the survey functions, which
    run in the main process, use them; the pool tasks read data/ alone.
    """
    global RES, DURATION_CONTROLLERS
    RES = Path(path)
    DURATION_CONTROLLERS = RES / "cnot-enclosed/duration_sweep_controllers.json"


def dump_duration(pool=None, limit=0):
    """Re-run the duration-sweep synthesis and store the kept controllers.

    run_duration_sweep.py does not store its controllers. This repeats its
    loop and writes hex floats with floating fidelity. Run with the
    repository venv (numpy and scipy that wrote the floating results); no
    python-flint.
    """
    import run_duration_sweep as ds
    from qrobustness.core import gate_fidelity, propagator
    from qrobustness.synthesis import grape

    out = []
    for tf in ds.DURATIONS:
        tau = max(ds.MIN_INTERVALS, int(ds.INTERVALS_PER_UNIT_TIME * tf))
        dt = tf / tau
        kept = i = 0
        while kept < ds.N_PER_TF and i < ds.ATTEMPTS_PER_KEPT * ds.N_PER_TF:
            r = grape(ds.H0, [ds.X1, ds.X2], ds.CNOT, tf, tau, seed=ds.SEED0 + i)
            i += 1
            if r.error > ds.DEFAULT_MAX_ERROR:
                continue
            u = r.u
            hl = [ds.H0 + u[0, k] * ds.X1 + u[1, k] * ds.X2 for k in range(tau)]
            f0 = gate_fidelity(propagator(hl, dt), ds.CNOT)
            if f0 <= 0.999:
                continue
            kept += 1
            out.append(
                {
                    "tf": tf,
                    "tau": tau,
                    "seed": int(r.seed),
                    "fid": float(f0).hex(),
                    "u": [[float(v).hex() for v in row] for row in u],
                }
            )
    DURATION_CONTROLLERS.parent.mkdir(parents=True, exist_ok=True)
    DURATION_CONTROLLERS.write_text(json.dumps(out, indent=1) + "\n", encoding="ascii")
    print(f"Wrote {DURATION_CONTROLLERS} ({len(out)} controllers)", flush=True)


# ---------------------------------------------------------------------------
# Comparison with the floating result trees
# ---------------------------------------------------------------------------


def _f(text):
    return None if text in ("", None) else Fraction(text)


def classify(value, low, high):
    if low is not None and value < low:
        return "below"
    if high is not None and value > high:
        return "above"
    return "inside"


def compare(pairs):
    """``pairs``: list of (label, float value, enclosure lo, enclosure hi, key).

    Float margin M is a lower estimate of the true crossing: 'below' its
    bracket is conservative, 'above' the enclosed witness is a contradiction.
    Closed formulas (r_0, r_FS): the float should lie inside.
    """
    summary = {}
    disagreements = []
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
            disagreements.append(
                {
                    "quantity": label,
                    "key": key,
                    "float": repr(value),
                    "lo": None if low is None else float(low),
                    "hi": None if high is None else float(high),
                    "side": where,
                    "rel": float((q - (low if where == "below" else high)) / q)
                    if q
                    else None,
                }
            )
    for s in summary.values():
        r = np.array(s.pop("ratios"))
        if r.size:
            s["float_over_lo_median"] = float(np.median(r))
            s["float_over_lo_min"] = float(r.min())
            s["float_over_lo_max"] = float(r.max())
    return {"summary": summary, "disagreements": disagreements}


def ratio_stats(values):
    v = np.array([float(x) for x in values if x is not None])
    if not v.size:
        return None
    return {
        "n": int(v.size),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def wc_vs_avg(rows, key):
    """Ratios of worst-case to average-case lower bounds."""
    out = {}
    for name in ("M", "r0", "rfs"):
        ratios = [
            _f(r[f"{name}wc_lo"]) / _f(r[f"{name}_lo"])
            for r in rows
            if _f(r[f"{name}_lo"])
        ]
        out[name] = ratio_stats(ratios)
    groups = sorted({r[key] for r in rows})
    out["by_" + key] = {
        g: ratio_stats(
            [
                _f(r["Mwc_lo"]) / _f(r["M_lo"])
                for r in rows
                if r[key] == g and _f(r["M_lo"])
            ]
        )
        for g in groups
    }
    return out


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}", flush=True)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="ascii")
    print(f"Wrote {path}", flush=True)


def margin_pairs(label, value, row, prefix, key):
    """Float M against [M_lo, M_hi]: below is conservative, above contradicts."""
    return [(label, value, _f(row[f"{prefix}_lo"]), _f(row[f"{prefix}_hi"]), key)]


def formula_pairs(label, value, row, prefix, key):
    return [(label, value, _f(row[f"{prefix}_lo"]), _f(row[f"{prefix}_hi"]), key)]


# ---------------------------------------------------------------------------
# Surveys
# ---------------------------------------------------------------------------


def run(pool, fn, items):
    rows = []
    for part in pool.imap(fn, items):
        rows.extend(part)
        last = part[-1]
        ident = {
            k: last[k]
            for k in ("controller", "n", "tf", "seed", "structure", "ray")
            if k in last
        }
        print(f"  {fn.__name__}: {ident} ({last.get('seconds', '')} s)", flush=True)
    # Timings go to the log only, so that a rerun reproduces the CSV bytes.
    for row in rows:
        row.pop("seconds", None)
    return rows


def survey_cnot(pool, limit):
    n = len(read_cnot_controllers())
    n = min(n, limit) if limit else n
    out = RES / "cnot-enclosed"
    rows = run(pool, task_cnot, range(n))
    write_csv(out / "cnot_margins_0.999.csv", rows)
    deph = run(pool, task_cnot_dephasing, range(n))
    write_csv(out / "cnot_dephasing_0.999.csv", deph)
    fl = {
        int(r["controller"]): r
        for r in read_rows(RES / "cnot-python/cnot_margins_0.999.csv")
    }
    pairs = []
    for r in rows:
        f = fl[int(r["controller"])]
        s = r["structure"]
        key = f"{r['controller']}/{s}"
        pairs += margin_pairs(f"M_{s}", float(f[f"M_{s}"]), r, "M", key)
        pairs += formula_pairs(f"r0_{s}", float(f[f"r0_{s}"]), r, "r0", key)
        pairs += formula_pairs(f"rfs_{s}", float(f[f"rfs_{s}"]), r, "rfs", key)
    for r in deph:
        f = fl[int(r["controller"])]
        key = f"{r['controller']}/dephasing"
        pairs += margin_pairs("M_gamma", float(f["M_gamma"]), r, "M", key)
        pairs += margin_pairs("gamma_star", float(f["gamma_star"]), r, "M", key)
        pairs += formula_pairs("r0_gamma", float(f["r0_gamma"]), r, "r0", key)
    check = compare(pairs)
    check["worst_vs_average"] = wc_vs_avg(rows, "structure")
    write_json(out / "check_cnot_margins_0.999.json", check)


def survey_duration(pool, limit):
    stored = read_rows(RES / "cnot-python/duration_sweep_0.999.csv")
    fids = {(float(r["tf"]), int(r["seed"])): float(r["fid"]) for r in stored}
    items, report = [], []
    for c in json.loads(DURATION_CONTROLLERS.read_text()):
        fid = float.fromhex(c["fid"])
        key = (float(c["tf"]), int(c["seed"]))
        report.append(
            {"tf": key[0], "seed": key[1], "fid": fid, "stored": fids.get(key)}
        )
        # Only a bit-for-bit reproduction is the controller of the CSV row.
        if fids.get(key) == fid:
            u = [[float.fromhex(v) for v in row] for row in c["u"]]
            items.append((key[0], int(c["tau"]), key[1], u))
    print(
        f"duration: {len(items)} of {len(report)} re-synthesised controllers "
        f"reproduce the stored fidelity bit for bit",
        flush=True,
    )
    if limit:
        items = items[:limit]
    out = RES / "cnot-enclosed"
    rows = run(pool, task_duration, items)
    write_csv(out / "duration_sweep_0.999.csv", rows)
    fl = {(float(r["tf"]), int(r["seed"])): r for r in stored}
    pairs = []
    for r in rows:
        f = fl[(float(r["tf"]), int(r["seed"]))]
        key = f"{r['tf']}/{r['seed']}"
        pairs += margin_pairs("M", float(f["M"]), r, "M", key)
        pairs += formula_pairs("r0", float(f["r0"]), r, "r0", key)
        pairs += formula_pairs("rfs", float(f["rfs"]), r, "rfs", key)
    check = compare(pairs)
    check["resynthesis"] = report
    check["worst_vs_average"] = wc_vs_avg(rows, "tf")
    write_json(out / "check_duration_sweep_0.999.json", check)


def survey_threeq(pool, limit):
    _, _, ctrls = threeq_model()
    n = min(len(ctrls), limit) if limit else len(ctrls)
    out = RES / "multiparameter-margin-enclosed"
    rows = run(pool, task_threeq, range(n))
    write_csv(out / "rays_0.999.csv", rows)
    mp = {
        int(r["controller"]): r
        for r in read_rows(
            RES / "multiparameter-margin-python/multiparam_0.999_angular.csv"
        )
    }
    fs = {
        (int(r["controller"]), r["structure"]): r
        for r in read_rows(RES / "time-bandwidth-bound-python/fs_validity_0.999.csv")
    }
    pairs = []
    for r in rows:
        ci, name = int(r["controller"]), r["ray"]
        f = mp[ci]
        key = f"{ci}/{name}"
        if name.startswith("e"):
            j = int(name[1])
            m = min(float(f[f"M_+e{j}"]), float(f[f"M_-e{j}"]))
            up = min(float(f[f"Mupper_+e{j}"]), float(f[f"Mupper_-e{j}"]))
            pairs += margin_pairs(f"M_H{j}", m, r, "M", key)
            pairs += [(f"Mupper_H{j}", up, _f(r["M_lo"]), None, key)]
            pairs += formula_pairs(f"r0_H{j}", float(f[f"r0_H{j}"]), r, "r0", key)
            pairs += formula_pairs(f"rang_H{j}", float(f[f"rang_+e{j}"]), r, "rfs", key)
            g = fs.get((ci, f"H{j}"))
            if g is not None:
                pairs += formula_pairs(f"r_fs_H{j}", float(g["r_fs"]), r, "rfs", key)
        else:
            m = float(f[f"M_{name}"])
            up = float(f[f"Mupper_{name}"])
            pairs += margin_pairs("M_diag", m, r, "M", key)
            pairs += [("Mupper_diag", up, _f(r["M_lo"]), None, key)]
            pairs += formula_pairs("rang_diag", float(f[f"rang_{name}"]), r, "rfs", key)
    check = compare(pairs)
    check["worst_vs_average"] = wc_vs_avg(rows, "ray")
    write_json(out / "check_rays_0.999.json", check)


def survey_scaling(pool, limit):
    n = len(read_scaling_controllers())
    n = min(n, limit) if limit else n
    out = RES / "scaling-enclosed"
    items = [(i, s) for i in range(n) for s in SCALING_STRUCTURES]
    rows = run(pool, task_scaling, items)
    write_csv(out / "scaling4q_margins_0.999.csv", rows)
    fl = {
        int(r["controller"]): r
        for r in read_rows(RES / "scaling-python/scaling4q_margins_0.999.csv")
    }
    pairs = []
    for r in rows:
        f = fl[int(r["controller"])]
        s = r["structure"]
        key = f"{r['controller']}/{s}"
        pairs += margin_pairs(f"M_{s}", float(f[f"M_{s}"]), r, "M", key)
        pairs += formula_pairs(f"r0_{s}", float(f[f"r0_{s}"]), r, "r0", key)
        pairs += formula_pairs(f"rfs_{s}", float(f[f"rfs_{s}"]), r, "rfs", key)
    check = compare(pairs)
    check["worst_vs_average"] = wc_vs_avg(rows, "structure")
    write_json(out / "check_scaling4q_margins_0.999.json", check)


def survey_singlequbit(pool, limit):
    out = RES / "single-qubit-enclosed"
    rows = run(pool, task_singlequbit, range(2))
    write_csv(out / "single_qubit_0.999.csv", rows)
    fl = {
        r["structure"]: r
        for r in read_rows(RES / "single-qubit-python/single_qubit_0.999.csv")
    }
    pairs = []
    for r in rows:
        f = fl[r["structure"]]
        key = r["structure"]
        pairs += margin_pairs("M", float(f["M"]), r, "M", key)
        pairs += [("M_upper", float(f["M_upper"]), _f(r["M_lo"]), None, key)]
        pairs += margin_pairs("delta_star", float(f["delta_star"]), r, "M", key)
        pairs += formula_pairs("r0", float(f["r0"]), r, "r0", key)
        pairs += formula_pairs("r_fs", float(f["r_fs"]), r, "rfs", key)
    check = compare(pairs)
    # Analytic amplitude margin (2/pi) arccos F_T, both fidelity kinds.
    with ctx.workprec(xc.PRECISION):
        exact = 2 * ball(THRESHOLD).acos() / arb.pi()
        e_lo, e_hi = xc.lower(exact), xc.upper(exact)
    amp = rows[0]
    check["analytic_amplitude"] = {
        "exact_lo": float(e_lo),
        "avg_bracket_contains": _f(amp["M_lo"]) <= e_hi and e_lo < _f(amp["M_hi"]),
        "wc_bracket_contains": _f(amp["Mwc_lo"]) <= e_hi and e_lo < _f(amp["Mwc_hi"]),
    }
    write_json(out / "check_single_qubit_0.999.json", check)


def survey_open(pool, limit):
    _, _, ctrls = threeq_model()
    n = min(len(ctrls), limit) if limit else len(ctrls)
    out = RES / "lindblad-margin-enclosed"
    items = [(i, s) for i in range(n) for s in ("dephasing", "amp_damping", "diagonal")]
    rows = run(pool, task_open, items)
    write_csv(out / "open_rates_0.999.csv", rows)
    om = {
        int(r["controller"]): r
        for r in read_rows(RES / "lindblad-margin-python/open_margins_0.999.csv")
    }
    am = {
        int(r["controller"]): r
        for r in read_rows(RES / "lindblad-margin-python/open_amp_0.999.csv")
    }
    cols = {
        "dephasing": (om, "M_gamma", "gamma_star", "r0_gamma"),
        "amp_damping": (am, "M_amp", "amp_star", "r0_amp"),
        "diagonal": (am, "M_diag", "g_star_diag", "g_cert_diag"),
    }
    pairs = []
    for r in rows:
        ci, s = int(r["controller"]), r["structure"]
        table, m, star, r0 = cols[s]
        f = table.get(ci)
        if f is None:
            continue
        key = f"{ci}/{s}"
        pairs += margin_pairs(f"{m}", float(f[m]), r, "M", key)
        pairs += margin_pairs(f"{star}", float(f[star]), r, "M", key)
        pairs += formula_pairs(f"{r0}", float(f[r0]), r, "r0", key)
    write_json(out / "check_open_rates_0.999.json", compare(pairs))


#: GHZ examples: hold intervals and largest qubit count, as run_state_examples.
GHZ_HOLD = 4
GHZ_NMAX = 6


def task_ghz(n):
    """GHZ preparation and hold under collective detuning sum_q Z_q / 2.

    State amplitude |<GHZ|U(mu)|0>|, state speed sum_k ||det||_c = (n + 4) n / 2,
    the hold-only radii and the analytic crossings, both signs of mu.
    """
    pi = arb.pi()
    dim = 2**n
    eye = xc.identity(dim)
    prep = [(pi / 4) * local("Y", 0, n)]
    for q in range(n - 1):
        prep.append(
            (pi / 4) * ((eye - local("Z", q, n)) * (eye - local("X", q + 1, n)))
        )
    hams = prep + [acb_mat(dim, dim)] * GHZ_HOLD
    det = sum((local("Z", q, n) for q in range(n)), acb_mat(dim, dim)) / 2
    structs = [det] * len(hams)
    dts = [Fraction(1)] * len(hams)
    root = arb(2).sqrt()
    threshold = THRESHOLD

    def fidelity(x):
        u = xc.unitary(
            [h + ball(x) * d for h, d in zip(hams, structs, strict=True)], dts
        )
        return xc.clamp_interval(*xc.bounds(abs(u[0, 0] + u[dim - 1, 0]) / root))

    t = time.time()
    speed = xc.path_speeds(structs, dts)["wc"]
    hold_speed = xc.path_speeds([det] * GHZ_HOLD, [Fraction(1)] * GHZ_HOLD)
    f0 = fidelity(Fraction(0))
    rays = {
        sign: xc.continue_ray(
            lambda x, sign=sign: fidelity(sign * x),
            lambda lo: xc.angular_radius(lo, threshold, speed),
            threshold,
            cap=CAP,
        )
        for sign in (1, -1)
    }
    m_lo, m_hi = symmetric(rays)
    theta = ball(threshold).acos()
    exact_state = 2 * theta / (n * GHZ_HOLD)
    exact_gate = 2 * ball(threshold).root(n).acos() / GHZ_HOLD
    r_state = theta / ball(hold_speed["wc"])
    r_gate = (theta / ball(hold_speed["avg"]), theta / ball(hold_speed["avg_lo"]))
    row = {
        "n": n,
        "F_lo": lo(f0[0]),
        "F_hi": hi(f0[1]),
        "C_state_hold": str(hold_speed["wc"]),
        "C_choi_hold_lo": lo(hold_speed["avg_lo"]),
        "C_choi_hold_hi": hi(hold_speed["avg"]),
        "r_state_hold_lo": lo(xc.lower(r_state)),
        "r_state_hold_hi": hi(xc.upper(r_state)),
        "crossing_state_hold_lo": lo(xc.lower(exact_state)),
        "crossing_state_hold_hi": hi(xc.upper(exact_state)),
        "r_gate_hold_lo": lo(xc.lower(r_gate[0])),
        "r_gate_hold_hi": hi(xc.upper(r_gate[1])),
        "crossing_gate_hold_lo": lo(xc.lower(exact_gate)),
        "crossing_gate_hold_hi": hi(xc.upper(exact_gate)),
        "C_state_all": str(speed),
        "M_lo": lo(m_lo),
        "M_hi": hi(m_hi),
    }
    for sign, name in ((1, "plus"), (-1, "minus")):
        row[f"M_{name}_lo"] = lo(rays[sign].lower)
        row[f"M_{name}_hi"] = hi(rays[sign].upper)
        row[f"M_{name}_status"] = rays[sign].status
        row[f"M_{name}_n"] = rays[sign].enclosures
    row["seconds"] = f"{time.time() - t:.1f}"
    return [row]


def task_ghz_dephasing(n):
    """GHZ hold under common-rate dephasing: closed-form state fidelity.

    q(g) = (1 + exp(-2 n g HOLD)) / 2 (the floating driver checks it against
    propagation for n <= 4; it is not propagated here), threshold F_T^2,
    rate radius (q - F_T^2) / L with L = HOLD n.
    """
    threshold = THRESHOLD * THRESHOLD
    lipschitz = Fraction(GHZ_HOLD * n)

    def q(g):
        value = (1 + (-2 * n * GHZ_HOLD * ball(g)).exp()) / 2
        return xc.clamp_interval(*xc.bounds(value))

    res = xc.continue_ray(
        q,
        lambda f: xc.lipschitz_radius(f, threshold, lipschitz),
        threshold,
        cap=RATE_CAP,
    )
    crossing = -(2 * ball(threshold) - 1).log() / (2 * n * GHZ_HOLD)
    return [
        {
            "n": n,
            "L": str(lipschitz),
            "r0": str((1 - threshold) / lipschitz),
            "M_lo": lo(res.lower),
            "M_hi": hi(res.upper),
            "M_status": res.status,
            "M_n": res.enclosures,
            "crossing_lo": lo(xc.lower(crossing)),
            "crossing_hi": hi(xc.upper(crossing)),
        }
    ]


def survey_states(pool, limit):
    out = RES / "state-examples-enclosed"
    rows = run(pool, task_ghz, range(1, GHZ_NMAX + 1))
    write_csv(out / "ghz_detuning_0.999.csv", rows)
    deph = run(pool, task_ghz_dephasing, range(1, GHZ_NMAX + 1))
    write_csv(out / "ghz_dephasing_0.999.csv", deph)
    se = RES / "state-examples-python"
    fl = {int(r["n"]): r for r in read_rows(se / "ghz_detuning_0.999.csv")}
    pairs = []
    for r in rows:
        f = fl[int(r["n"])]
        key = f"n={r['n']}"
        pairs += margin_pairs("M_all", float(f["M_all"]), r, "M", key)
        pairs += [("M_upper_all", float(f["M_upper_all"]), _f(r["M_lo"]), None, key)]
        for name in (
            "r_state_hold",
            "crossing_state_hold",
            "r_gate_hold",
            "crossing_gate_hold",
        ):
            pairs += formula_pairs(name, float(f[name]), r, name, key)
    fd = {int(r["n"]): r for r in read_rows(se / "ghz_dephasing_0.999.csv")}
    for r in deph:
        f = fd[int(r["n"])]
        key = f"n={r['n']}"
        pairs += margin_pairs("M_dephasing", float(f["M"]), r, "M", key)
        pairs += [("M_upper_dephasing", float(f["M_upper"]), _f(r["M_lo"]), None, key)]
        pairs += formula_pairs(
            "crossing_dephasing", float(f["crossing"]), r, "crossing", key
        )
        pairs += [
            ("r0_dephasing", float(f["r_one_step"]), _f(r["r0"]), _f(r["r0"]), key)
        ]
    write_json(out / "check_ghz_0.999.json", compare(pairs))


SURVEYS = {
    "states": survey_states,
    "cnot": survey_cnot,
    "duration": survey_duration,
    "threeq": survey_threeq,
    "scaling": survey_scaling,
    "singlequbit": survey_singlequbit,
    "open": survey_open,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("surveys", nargs="+", choices=sorted(SURVEYS) + ["dump-duration"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--controllers", type=int, default=0)
    ap.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results",
        help="results tree to read and write (default: %(default)s)",
    )
    args = ap.parse_args()
    set_results(args.results)
    if args.surveys == ["dump-duration"]:
        dump_duration()
        return
    if "dump-duration" in args.surveys or xc is None:
        raise SystemExit("dump-duration runs alone; the surveys need python-flint")
    with Pool(args.workers) as pool:
        for name in args.surveys:
            t = time.time()
            print(f"survey {name}", flush=True)
            SURVEYS[name](pool, args.controllers)
            print(f"survey {name}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()

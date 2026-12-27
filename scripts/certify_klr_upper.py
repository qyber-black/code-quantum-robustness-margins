#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Enclose the upper end of the KLR trajectory radius M^K_tv.

The enclosed kosut columns give a lower end of M^K_tv from upper bounds on
the trajectory measures. This script encloses an upper end from lower
bounds on the measures of explicit sign patterns. The floating model only
chooses vectors, signs, and cells.

The radius decreases in each measure and increases in the angular budget,
so the upper end uses the lower measure bounds and F_hi. Both shift
families are covered for every real shift: leaves of the bisection, then
tails. The upper end is the largest leaf or tail bound of either family.

Options: --surveys, --workers, --controllers, --results. Reads the enclosed
kosut and margin files and writes klr_tv_upper_<survey>_0.999.csv and the
matching check JSON. Needs python-flint.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import bisect  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/src")]

import numpy as np  # noqa: E402
from flint import acb, acb_mat, arb, ctx  # noqa: E402

import certify_surveys as cs  # noqa: E402
import xqrm_certify as xc  # noqa: E402
import xqrm_certify_tables as xt  # noqa: E402
from qrobustness import kosut as kol  # noqa: E402
from xqrm_enclosures import ball  # noqa: E402

THRESHOLD = xt.THRESHOLD
SURVEYS = ("cnot", "duration", "threeq", "scaling4q", "single_qubit")
RES = {"value": ROOT / "results"}


# ---------------------------------------------------------------------------
# Models (exact ball matrices), as in xqrm_certify_tables
# ---------------------------------------------------------------------------


def model_cnot(index):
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
    return xc.Target(cnot), hams, structs, Fraction(1, 5), xc.PRECISION


def model_threeq(index):
    h, stored, ctrls = cs.threeq_model()
    c = ctrls[index]
    hams, structs = cs._threeq_hams(h, c)
    named = dict(zip(("H0", "H1", "H2"), structs, strict=True))
    return xc.Target(stored), hams, named, c["dt"], xc.precision_for(8, c["tau"])


def model_scaling4q(index):
    with ctx.workprec(cs.SCALING_PRECISION):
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
    return xc.Target(stored), hams, structs, Fraction(1, 4), cs.SCALING_PRECISION


def model_duration(item):
    tf, tau, _, u = item
    precision = xc.precision_for(4, tau)
    with ctx.workprec(precision):
        h0, x1, x2, cnot = cs.cnot_model()
        u1 = [ball(Fraction(v)) for v in u[0]]
        u2 = [ball(Fraction(v)) for v in u[1]]
        hams = [h0 + a * x1 + b * x2 for a, b in zip(u1, u2, strict=True)]
    return (
        xc.Target(cnot),
        hams,
        {"X1": [a * x1 for a in u1]},
        Fraction(tf) / tau,
        precision,
    )


def model_single_qubit(index):
    pi = arb.pi()
    x = acb_mat(cs.PAULI["X"])
    z = acb_mat(cs.PAULI["Z"])
    h = (pi / 2) * x
    target = xc.Target(acb_mat([[0, -1j], [-1j, 0]]))
    name, structure = (("amplitude", h), ("detuning", z / 2))[index]
    return target, [h] * 8, {name: [structure] * 8}, Fraction(1, 8), xc.PRECISION


# ---------------------------------------------------------------------------
# Enclosed lower bounds and the radius upper end
# ---------------------------------------------------------------------------


def _column(vector):
    return acb_mat([[xc.cball(v)] for v in np.asarray(vector, dtype=complex)])


def _real_form(x, m):
    """Ball of Re(x' M x) for an acb column x and a Hermitian acb_mat M."""
    return (xc.adjoint(x) * m * x)[0, 0].real


def enclose_candidates(hams, structs, dt, q, prefix, candidates, store=None):
    """Per candidate and vector: piece integral balls G and midpoint balls.

    Every form is divided by the enclosed w'w of its vector, so it is the
    form of the exactly normalised vector. Returns, per candidate, (G
    lists, {piece: a ball} per vector). ``store``
    (a dict, one per family and structure) keeps the per-interval matrices
    and the enclosures of every vector already done (keyed by its exact
    entries), so a vector shared by candidates or by the two fidelity
    conventions is enclosed once.
    """
    store = {} if store is None else store
    tau = len(hams)
    h = Fraction(dt) / q
    mats = store.setdefault(("mats", q), [])
    if not mats:
        minus_i = acb(0, -1)
        cache = {}
        for k in range(tau):
            key = (id(hams[k]), id(structs[k]))
            if key not in cache:
                cache[key] = (
                    xt.time_average(hams[k], structs[k], h),
                    (minus_i * ball(h) * hams[k]).exp(),
                    (minus_i * ball(h / 2) * hams[k]).exp(),
                )
            mats.append(cache[key])
    G, A = [], []
    for c in candidates:
        Gc, Ac = [], []
        for i, w in enumerate(c.vectors):
            picks = {int(c.jmax[i]), int(c.jmin[i])}
            key = ("vec", q, np.asarray(w, dtype=complex).tobytes())
            done = store.get(key)
            if done is None or not picks <= set(done[1]):
                col = _column(w)
                # w is a floating unit vector read exactly, so w'w = 1 only
                # to rounding; the forms are of w / ||w||, the unit vector
                # bounds (1) and (2) need.
                nw = (xc.adjoint(col) * col)[0, 0].real
                g, a = [None] * (tau * q), {}
                for k in range(tau):
                    J, F, Fh = mats[k]
                    x = prefix[k] * col
                    for j in range(k * q, (k + 1) * q):
                        g[j] = _real_form(x, J) / nw
                        if j in picks:
                            a[j] = _real_form(Fh * x, structs[k]) / nw
                        x = F * x
                done = (g, a)
                store[key] = done
            Gc.append(done[0])
            Ac.append(done[1])
        G.append(Gc)
        A.append(Ac)
    return G, A


class ArbCandidate:
    """Prefix sums (in the float ratio order) and midpoint bounds of one candidate."""

    def __init__(self, cand, G, A, h, T):
        self.rule = cand.rule
        n = len(G[0])
        self.n = n
        if cand.rule == "sign":
            self.order = sorted(range(n), key=lambda j: (float(cand.ratio[j]), j))
            self.ratio = [float(cand.ratio[j]) for j in self.order]
        else:
            self.order = list(range(n))
            self.ratio = []
        self.prefix = []
        self.total = []
        for g in G:
            acc = [arb(0)]
            for j in self.order:
                acc.append(acc[-1] + g[j])
            self.prefix.append(acc)
            self.total.append(acc[-1])
        self.amax_lo = [
            xc.lower(A[i][int(cand.jmax[i])]) for i in range(len(cand.vectors))
        ]
        self.amin_hi = [
            xc.upper(A[i][int(cand.jmin[i])]) for i in range(len(cand.vectors))
        ]
        self.h = Fraction(h)
        self.T = Fraction(T)
        self.tol = float(cand.tol)

    def sums(self, centre):
        """(S_w balls, L) for the signs of the rule at the float centre."""
        if self.rule == "one":
            return self.total, self.h * self.n
        # e_P = 1 where ratio_P >= centre - tol, as TrajectoryCandidate.signs.
        idx = bisect.bisect_left(self.ratio, centre - self.tol)
        s = [t - 2 * p[idx] for t, p in zip(self.total, self.prefix, strict=True)]
        return s, self.h * (self.n - 2 * idx)

    def tail_sums(self, sign):
        """(S_w balls, L) for constant signs."""
        return [sign * t for t in self.total], sign * self.h * self.n


def _min_abs(ca, cb):
    """Rational lower bound on min |c| over [a, b] for c affine, from end balls."""
    if xc.lower(ca) > 0 and xc.lower(cb) > 0:
        return min(xc.lower(ca), xc.lower(cb))
    if xc.upper(ca) < 0 and xc.upper(cb) < 0:
        return min(xc.lower(-ca), xc.lower(-cb))
    return Fraction(0)


def _radius_hi(budget, T, wunc, om, dev):
    v = xt._kosut_value(budget, T, wunc, om, dev)
    return None if v is None else xc.upper(v)


def _measures(cand, S, L, a, b):
    """Rational lower bounds (om, dev) of one candidate on [a, b]."""
    T = ball(cand.T)
    om, dev = Fraction(0), Fraction(0)
    for i, s in enumerate(S):
        ca = (s - ball(a) * ball(L)) / T
        cb = (s - ball(b) * ball(L)) / T
        cmin = _min_abs(ca, cb)
        om = max(om, cmin)
        dev = max(dev, max(cand.amax_lo[i] - b, a - cand.amin_hi[i]) + cmin)
    return om, dev


class ArbFamily:
    """Enclosed upper-end data of one shift family."""

    def __init__(self, model, hams, structs, dt, prefix, store=None):
        self.model = model
        T = Fraction(dt) * len(hams)
        G, A = enclose_candidates(
            hams, structs, dt, model.q, prefix, model.candidates, store
        )
        h = Fraction(dt) / model.q
        self.cands = [
            ArbCandidate(c, g, a, h, T)
            for c, g, a in zip(model.candidates, G, A, strict=True)
        ]
        self.T = T
        cache, self.hi_lo, self.lo_hi = {}, [], []
        for s in structs:
            if id(s) not in cache:
                w, v = np.linalg.eigh(xc.midpoint(s))
                cache[id(s)] = (
                    xc.lower(xc._rayleigh(s, v[:, -1])),
                    xc.upper(xc._rayleigh(s, v[:, 0])),
                )
            self.hi_lo.append(cache[id(s)][0])
            self.lo_hi.append(cache[id(s)][1])

    def cell(self, a, b, budget):
        """Upper end of the radius on the shifts [a, b] (None: unbounded)."""
        a, b = Fraction(a), Fraction(b)
        wunc = max(
            Fraction(0),
            max(max(u - b, a - v) for u, v in zip(self.hi_lo, self.lo_hi, strict=True)),
        )
        centre = 0.5 * (float(a) + float(b))
        best = None
        for cand in self.cands:
            S, L = cand.sums(centre)
            om, dev = _measures(cand, S, L, a, b)
            r = _radius_hi(budget, self.T, wunc, om, dev)
            if r is not None and (best is None or r < best):
                best = r
        return best

    def tails(self, budget, d_lo, d_hi):
        """Upper end of the radius for d >= d_hi and d <= d_lo."""
        out = Fraction(0)
        for d, sign in ((Fraction(d_hi), -1), (Fraction(d_lo), 1)):
            if sign < 0:
                wunc = max(d - v for v in self.lo_hi)
            else:
                wunc = max(u - d for u in self.hi_lo)
            best = None
            for cand in self.cands:
                S, L = cand.tail_sums(sign)
                T = ball(cand.T)
                om, dev = Fraction(0), Fraction(0)
                for i, s in enumerate(S):
                    # c = d - mu above (signs -1), mu - d below (signs +1):
                    # it grows beyond the end, so |c| >= max(0, c(end)).
                    c = (s - ball(d) * ball(L)) / T
                    cmin = max(Fraction(0), xc.lower(c))
                    om = max(om, cmin)
                    if sign < 0:
                        dev = max(dev, d - cand.amin_hi[i] + cmin)
                    else:
                        dev = max(dev, cand.amax_lo[i] - d + cmin)
                r = _radius_hi(budget, self.T, max(wunc, Fraction(0)), om, dev)
                if r is not None and (best is None or r < best):
                    best = r
            if best is None:
                return None
            out = max(out, best)
        return out

    def upper(self, budget, leaves):
        """Largest leaf or tail bound over all real shifts."""
        best = self.tails(budget, leaves[0][0], leaves[-1][1])
        if best is None:
            return None
        for i, (a, b) in enumerate(leaves):
            if i and Fraction(a) != Fraction(leaves[i - 1][1]):
                raise ArithmeticError("the leaves do not cover the shift domain")
            r = self.cell(a, b, budget)
            if r is None:
                return None
            best = max(best, r)
        return best


def _prefix(hams, dt):
    n = hams[0].nrows()
    minus_i = acb(0, -1)
    prefix = [xc.identity(n)]
    for h in hams[:-1]:
        prefix.append((minus_i * ball(dt) * h).exp() * prefix[-1])
    return prefix


def _float_structs(structs, family):
    sf = [xc.midpoint(s) for s in structs]
    return kol.centre_structures(sf) if family == "mid" else sf


def float_models(hf, sf, dt, fids, enclosed):
    """The floating upper-end models of one structure, per fidelity convention.

    As kosut.trajectory_margin_brackets, but the lower end's family and
    shift are those recorded in the enclosed kosut row (klr_family_tv*,
    klr_shift_tv*), so the upper end at the shift is taken at exactly that
    shift; another family is seeded at its own margin-maximising shift
    (kosut.choose_shift). Returns, per convention, (family, shift, models,
    suprema).
    """
    fams, extras = kol._families(sf)
    out = []
    for tag, fid in fids.items():
        sfx = "_wc" if tag else ""
        eps = max(0.0, 1.0 - float((fid[0] + fid[1]) / 2))
        y = kol.threshold_time_bandwidth(float(THRESHOLD), eps, "angular")
        family0 = enclosed[f"klr_family_tv{sfx}"]
        shift0 = float(enclosed[f"klr_shift_tv{sfx}"])
        models, sups = {}, {}
        for name, S in fams:
            if name == family0:
                d = shift0
            else:
                base = kol.uncertainty_rates(hf, S, dt, shift=0.0, adaptive_dev=False)
                smodel = kol.shift_model(hf, S, dt, base.w_dev)
                d, _ = kol.choose_shift(smodel, y, "trajectory", extras[name])
            models[name], sups[name], _ = kol.trajectory_upper_model(
                hf, S, dt, d, y, name
            )
        if family0 not in models:
            raise ArithmeticError(
                f"the recorded family {family0!r} is not a family here"
            )
        out.append((family0, shift0, models, sups))
    return out


def bracket_row(hams, structs, dt, precision, enclosed):
    """The certified upper ends for one structure, both fidelity conventions."""
    out = {}
    with ctx.workprec(precision):
        prefix = _prefix(hams, dt)
        # The nominal fidelities of the enclosed kosut row (trace and
        # worst-case amplitude), so both ends of M^K_tv use the same ones.
        fids = {
            "": (Fraction(enclosed["F_lo"]), Fraction(enclosed["F_hi"])),
            "wc": (Fraction(enclosed["Fwc_lo"]), Fraction(enclosed["Fwc_hi"])),
        }
        hf = [xc.midpoint(m) for m in hams]
        sf_raw = [xc.midpoint(s) for s in structs]
        floats = float_models(hf, sf_raw, float(dt), fids, enclosed)
        fam_structs = {
            "const": list(structs),
            "mid": xt.centred_structs(structs),
        }
        stores = {name: {} for name in fam_structs}
        for (tag, fid), (family0, shift0, models, sups) in zip(
            fids.items(), floats, strict=True
        ):
            budget = max(Fraction(0), xc.upper(xt._budget(fid[1], THRESHOLD)))
            best = Fraction(0)
            leaves_total = 0
            fams = {}
            for name, model in models.items():
                fam = ArbFamily(
                    model, hams, fam_structs[name], dt, prefix, stores[name]
                )
                fams[name] = fam
                leaves = sups[name].leaves
                leaves_total += len(leaves)
                r = fam.upper(budget, leaves)
                best = None if (r is None or best is None) else max(best, r)
            sfx = "wc" if tag else ""
            out[f"KMtv{sfx}_lo"] = enclosed[f"KMtv{sfx}_lo"]
            out[f"KMtv{sfx}up_hi"] = "inf" if best is None else xt.hi(best)
            out[f"KMtv{sfx}up_float"] = repr(max(sp.upper for sp in sups.values()))
            if not tag:
                fam0 = fams[family0]
                d0 = Fraction(shift0)
                at = fam0.cell(d0, d0, budget)
                out["KMtvup_shift_hi"] = "inf" if at is None else xt.hi(at)
                sign0 = fam0.cands[1]
                S, L = sign0.sums(float(d0))
                om, dev = _measures(sign0, S, L, d0, d0)
                out["wavgtrajsup_lo"] = xt.lo(om)
                out["wdevtrajsup_lo"] = xt.lo(dev)
                out["pieces"] = models[family0].q
            out[f"leaves{sfx}"] = leaves_total
    return out


# ---------------------------------------------------------------------------
# Surveys
# ---------------------------------------------------------------------------


def _read(path):
    return cs.read_rows(path)


def survey_spec(name):
    """(kosut file, margin file, row key, margin key, builder, items)."""
    res = RES["value"]
    if name == "cnot":
        return (
            res / "cnot-enclosed/kosut_cnot_0.999.csv",
            res / "cnot-enclosed/cnot_margins_0.999.csv",
            lambda r: (str(r["controller"]), r["structure"]),
            lambda r: (str(r["controller"]), r["structure"]),
            res / "cnot-enclosed",
        )
    if name == "duration":
        return (
            res / "cnot-enclosed/kosut_duration_0.999.csv",
            res / "cnot-enclosed/duration_sweep_0.999.csv",
            lambda r: (str(r["tf"]), str(r["seed"])),
            lambda r: (str(r["tf"]), str(r["seed"])),
            res / "cnot-enclosed",
        )
    if name == "threeq":
        ray = {"e0": "H0", "e1": "H1", "e2": "H2"}
        return (
            res / "multiparameter-margin-enclosed/kosut_threeq_0.999.csv",
            res / "multiparameter-margin-enclosed/rays_0.999.csv",
            lambda r: (str(r["controller"]), r["structure"]),
            lambda r: (str(r["controller"]), ray.get(r["ray"], "")),
            res / "multiparameter-margin-enclosed",
        )
    if name == "scaling4q":
        return (
            res / "scaling-enclosed/kosut_scaling4q_0.999.csv",
            res / "scaling-enclosed/scaling4q_margins_0.999.csv",
            lambda r: (str(r["controller"]), r["structure"]),
            lambda r: (str(r["controller"]), r["structure"]),
            res / "scaling-enclosed",
        )
    return (
        res / "single-qubit-enclosed/kosut_single_qubit_0.999.csv",
        res / "single-qubit-enclosed/single_qubit_0.999.csv",
        lambda r: r["structure"],
        lambda r: r["structure"],
        res / "single-qubit-enclosed",
    )


def task(item):
    """One controller (all its structures) of one survey."""
    name, index, rows, extra = item
    if name == "cnot":
        _, hams, structs, dt, precision = model_cnot(index)
    elif name == "threeq":
        _, hams, structs, dt, precision = model_threeq(index)
    elif name == "scaling4q":
        _, hams, structs, dt, precision = model_scaling4q(index)
    elif name == "duration":
        _, hams, structs, dt, precision = model_duration(extra)
    else:
        _, hams, structs, dt, precision = model_single_qubit(index)
    out = []
    for r in rows:
        t = time.time()
        row = {
            k: r[k] for k in ("controller", "seed", "tf", "tau", "structure") if k in r
        }
        row.update(bracket_row(hams, structs[r["structure"]], dt, precision, r))
        row["seconds"] = f"{time.time() - t:.1f}"
        out.append(row)
    return out


def items_for(name, rows, limit):
    """Work items: one per controller, with its enclosed rows."""
    if name == "single_qubit":
        names = ("amplitude", "detuning")
        return [
            (name, i, [r for r in rows if r["structure"] == names[i]], None)
            for i in range(2)
        ][: limit or None]
    if name == "duration":
        ctrls = json.loads(
            (RES["value"] / "cnot-enclosed/duration_sweep_controllers.json").read_text()
        )
        out = []
        for c in ctrls:
            u = [[float.fromhex(v) for v in row] for row in c["u"]]
            sel = [
                r
                for r in rows
                if float(r["tf"]) == float(c["tf"]) and int(r["seed"]) == int(c["seed"])
            ]
            if sel:
                out.append(
                    (
                        name,
                        len(out),
                        sel,
                        (float(c["tf"]), int(c["tau"]), int(c["seed"]), u),
                    )
                )
        return out[: limit or None]
    ids = sorted({int(r["controller"]) for r in rows})
    if limit:
        ids = ids[:limit]
    return [
        (name, i - 1, [r for r in rows if int(r["controller"]) == i], None) for i in ids
    ]


def _f(text):
    return None if text in ("", None, "inf") else Fraction(text)


def survey(pool, name, limit):
    kfile, mfile, key_of, mkey_of, out_dir = survey_spec(name)
    rows = _read(kfile)
    margins = {mkey_of(r): r for r in _read(mfile)}
    items = items_for(name, rows, limit)
    out = []
    mapper = pool.imap if pool is not None else map
    for part in mapper(task, items):
        out.extend(part)
        last = part[-1]
        ident = {
            k: last[k] for k in ("controller", "tf", "seed", "structure") if k in last
        }
        print(f"  {name}: {ident} ({last.get('seconds', '')} s)", flush=True)
    for r in out:
        r.pop("seconds", None)
    enclosed = {key_of(r): r for r in rows}
    stats = {}
    for r in out:
        e = enclosed[key_of(r)]
        m = margins.get(key_of(r))
        for sfx, rcol in (("", "rfs"), ("wc", "rfswc")):
            ocol = f"rfs{sfx}_over_KMtv{sfx}_lo"
            # Optimistic ratio: upper end of r_FS / M^K_tv, rounded up.
            r[ocol] = e.get(ocol.replace("_lo", "_hi"), e.get(ocol, ""))
            num = None if m is None else _f(m[f"{rcol}_lo"])
            den = _f(r[f"KMtv{sfx}up_hi"])
            ncol = f"rfs{sfx}_over_KMtv{sfx}up_lo"
            r[ncol] = "" if (num is None or not den) else xt.lo(num / den)
            lo_end = _f(r[f"KMtv{sfx}_lo"])
            s = stats.setdefault(
                (r["structure"], sfx),
                {
                    "width": [],
                    "conservative": [],
                    "optimistic": [],
                    "float_over_hi": [],
                },
            )
            if den and lo_end:
                s["width"].append(den / lo_end)
            if r[ncol]:
                s["conservative"].append(Fraction(r[ncol]))
            if r[ocol]:
                s["optimistic"].append(Fraction(r[ocol]))
            fl = float(r[f"KMtv{sfx}up_float"])
            if den:
                s["float_over_hi"].append(Fraction(fl) / den)
    check = {}
    for (struct, sfx), s in sorted(stats.items()):
        check[f"{struct}{'_wc' if sfx else ''}"] = {
            "n": len(s["width"]),
            "width_hi_over_lo": xt.stats(s["width"]),
            "ratio_conservative": xt.stats(s["conservative"]),
            "ratio_optimistic": xt.stats(s["optimistic"]),
            "conservative_above_1": sum(1 for v in s["conservative"] if v > 1),
            "optimistic_above_1": sum(1 for v in s["optimistic"] if v > 1),
            "float_over_enclosed_hi": xt.stats(s["float_over_hi"]),
        }
    check["float_above_enclosed"] = sum(
        1
        for r in out
        for sfx in ("", "wc")
        if _f(r[f"KMtv{sfx}up_hi"]) is not None
        and Fraction(float(r[f"KMtv{sfx}up_float"])) > _f(r[f"KMtv{sfx}up_hi"])
    )
    xt.write_csv(out_dir / f"klr_tv_upper_{name}_0.999.csv", out)
    xt.write_json(out_dir / f"check_klr_tv_upper_{name}_0.999.json", check)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--surveys", nargs="*", default=list(SURVEYS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--controllers", type=int, default=0)
    ap.add_argument("--results", type=Path, default=None)
    args = ap.parse_args()
    if args.results is not None:
        RES["value"] = args.results
        cs.set_results(args.results)
    for name in args.surveys:
        if name not in SURVEYS:
            raise SystemExit(f"unknown survey {name!r}; expected one of {SURVEYS}")
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for name in args.surveys:
                survey(pool, name, args.controllers)
    else:
        for name in args.surveys:
            survey(None, name, args.controllers)


if __name__ == "__main__":
    main()

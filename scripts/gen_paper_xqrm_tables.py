#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the case-study tables of the xQRM paper from the driver results.

Inputs under results/: multiparameter-margin-python
(multiparam_0.999_angular, joint_gauge, tv_bracket),
time-bandwidth-bound-python (kosut_comparison_0.999_angular[_tv],
validity_0.999[_tv], fs_validity), single-qubit-python, cnot-python
(cnot_margins, robust_vs_nominal, duration_sweep), scaling-python,
lindblad-margin-python (open_amp, open_margins, open_threshold_sweep),
state-examples-python, algorithm-tests-python (crosstalk, rays),
bracket-audit-python (brackets). Enclosed trees (*-enclosed) feed
tab_enclosed, worst-case tables and tab_trajectory_brackets
(adversarial-witnesses-enclosed with enclosed surveys). M^KLR_tv is
a bracket, with lower end from enclosed kosut_*.csv, certified upper end
from klr_tv_upper_*.csv (scripts/certify_klr_upper.py). Ratios to it
print as conservative (over the upper end) and optimistic (over the
lower end). gen_circuit_bound_table.py writes the circuit-bound table.

Output: results/paper-xqrm/tables/tab_*.tex, or --out DIR/tables,
copied by "make sync-xQRM". Absent input is an error unless
--allow-missing, which skips that table.

Usage: python3 scripts/gen_paper_xqrm_tables.py [--allow-missing] [--out DIR]"""

from __future__ import annotations

import argparse
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from _drivers import DEFAULT_FT, REFINEMENTS
from _paper import col, configure, continued_margin_agreement, have, read
from gen_paper_xqrm_macros import _setting

ROOT = Path(__file__).resolve().parents[1]


# Rounding. A certified lower end prints rounded down; an upper end or
# witness prints rounded up, so the printed number still bounds. A
# [min, max] range rounds outward; a median or an estimate rounds to
# nearest. Directed rounding is exact in rationals: floating-point
# x * 10**k can land on the wrong side of an integer when x is near a
# decimal.
ROUNDING = ("near", "down", "up")


def _exact(x) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(float(x))


def _decade(x: Fraction) -> int:
    """The e with 10**e <= |x| < 10**(e + 1), for nonzero x, exactly."""
    a = abs(x)
    e = math.floor(math.log10(a))
    # Floating-point log10 can miss the decade by one; correct exactly.
    while Fraction(10) ** e > a:
        e -= 1
    while Fraction(10) ** (e + 1) <= a:
        e += 1
    return e


def _directed(x: Fraction, scale: Fraction, mode: str) -> Fraction:
    """x rounded down or up to a multiple of 1/scale."""
    if mode not in ("down", "up"):
        raise ValueError(f"rounding mode {mode!r} is not down or up")
    y = x * scale
    return Fraction(math.floor(y) if mode == "down" else math.ceil(y)) / scale


def fmt(x, sig=3, mode="near"):
    """``x`` as a LaTeX math-mode cell in scientific notation.

    ``sig`` significant digits, rounded by ``mode`` (see ROUNDING).
    A zero exponent is omitted, as is the sign of a positive exponent.
    """
    if mode != "near" and np.isfinite(float(x)) and float(x) != 0:
        xe = _exact(x)
        x = float(_directed(xe, Fraction(10) ** (sig - 1 - _decade(xe)), mode))
    mant, _, exp = f"{float(x):.{sig - 1}e}".partition("e")
    e = int(exp)
    # Math mode, since table cells are plain text.
    if e == 0:
        return f"${mant}$"
    return f"${mant} \\times 10^{{{e}}}$"


def dec(x, places, mode="near"):
    """``x`` to ``places`` decimals, rounded by ``mode`` (see ROUNDING)."""
    if mode != "near":
        x = float(_directed(_exact(x), Fraction(10) ** places, mode))
    return f"{float(x):.{places}f}"


def _outward(x, direction, sig=2):
    """``x`` rounded to ``sig`` significant digits away from the median,
    exactly, so a printed minimum is at most the data and a printed
    maximum is at least the data."""
    if x == 0 or not np.isfinite(x):
        return x
    xe = _exact(x)
    scale = Fraction(10) ** (sig - 1 - _decade(xe))
    return float(_directed(xe, scale, "down" if direction < 0 else "up"))


def _floor2(x) -> float:
    """``x`` rounded down to two decimals, exactly."""
    return float(_directed(_exact(x), Fraction(100), "down"))


def _ceil2(x) -> float:
    """``x`` rounded up to two decimals, exactly."""
    return float(_directed(_exact(x), Fraction(100), "up"))


def sci_up(x: Fraction, sig: int = 2) -> str:
    """Nonnegative ``x`` rounded up to ``sig`` significant digits."""
    if x < 0:
        raise ValueError("sci_up takes a nonnegative value")
    if x == 0:
        return "$0$"
    return fmt(x, sig, "up")


def median_min_max(v, sig=3):
    """Cells median & min & max: the median to nearest, the extremes
    outward, matching every [min, max] range."""
    v = np.asarray(v, dtype=float)
    return (
        f"{fmt(np.median(v), sig)} & {fmt(v.min(), sig, 'down')} & "
        f"{fmt(v.max(), sig, 'up')}"
    )


def deviation_from_one(num, den) -> Fraction:
    """Largest |num/den - 1| over the pairs, exactly.

    Used for ratios that agree with 1 far below two decimals, where a
    [min, max] bracket rounded outward would print [0.99, 1.01].
    """
    return max(
        abs(Fraction(float(a)) / Fraction(float(b)) - 1)
        for a, b in zip(num, den, strict=True)
    )


def spread(v, sig=3, ratio=False, bound="near"):
    """Median above its [min, max] range, stacked in one LaTeX cell.

    Ensembles are fixed controller sets rather than samples, so the
    range is reported. Stacking keeps columns as narrow as one value.
    The median rounds to nearest and the range strictly outward
    (ratios to two decimals). A ratio that differs from 1 only by
    roundoff is printed with deviation_from_one. A single controller
    prints its value
    alone, rounded by ``bound``: "down" for a certified lower end,
    "up" for an upper end or a witness.
    """
    v = np.asarray(v, dtype=float)
    if v.size == 1:
        return dec(v[0], 2, bound) if ratio else fmt(v[0], sig, bound)
    if ratio:
        med = f"{np.median(v):.2f}"
        rng = f"[{_floor2(v.min()):.2f}, {_ceil2(v.max()):.2f}]"
    else:
        med = fmt(np.median(v), sig)
        rng = f"[{fmt(_outward(v.min(), -1), 2)}, {fmt(_outward(v.max(), 1), 2)}]"
    return f"\\shortstack{{{med}\\\\ {{\\scriptsize {rng}}}}}"


def ratio_bracket(cons, opt):
    """Ratio to the KLR trajectory radius, itself a bracket.

    ``cons`` divides by the certified upper end of M^KLR_tv (lower
    bound on the fair ratio). ``opt`` divides by its lower end (the
    ratio reported before the bracket; upper bound when the
    certificate is a lower bound). Two medians, conservative first,
    above [min cons, max opt], outward to two decimals, one cell.
    """
    cons, opt = np.asarray(cons, dtype=float), np.asarray(opt, dtype=float)
    if cons.shape != opt.shape:
        raise SystemExit("ERROR: the two ends of a KLR ratio bracket do not match")
    if cons.size == 1:
        return f"{dec(cons[0], 2, 'down')}--{dec(opt[0], 2, 'up')}"
    lo, hi = _floor2(cons.min()), _ceil2(opt.max())
    return (
        f"\\shortstack{{{np.median(cons):.2f}--{np.median(opt):.2f}\\\\ "
        f"{{\\scriptsize [{lo:.2f}, {hi:.2f}]}}}}"
    )


def value_bracket(lo, hi):
    """Medians of the two ends of M^KLR_tv above the range [min lo, max hi].

    Both in units of the power of ten of the median lower end,
    stated on median and range lines so the range is not read as an
    absolute interval. Two decimals for medians, one for the range,
    rounded outward.
    """
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    e = int(np.floor(np.log10(np.median(lo))))
    unit = 10.0**e
    head = f"{np.median(lo) / unit:.2f}--{np.median(hi) / unit:.2f}"
    tail = f"$\\times 10^{{{e}}}$" if e else ""
    if lo.size == 1:
        # One controller: print the bracket itself, lower end down, upper end up.
        exact_unit = Fraction(10) ** e
        a = dec(_exact(lo[0]) / exact_unit, 2, "down")
        b = dec(_exact(hi[0]) / exact_unit, 2, "up")
        return f"{a}--{b}" + tail
    exact_unit = Fraction(10) ** e
    a = dec(_exact(lo.min()) / exact_unit, 1, "down")
    b = dec(_exact(hi.max()) / exact_unit, 1, "up")
    rng = f"[{a}, {b}]"
    if e:
        rng += f"$\\times 10^{{{e}}}$"
    return f"\\shortstack{{{head}{tail}\\\\ {{\\scriptsize {rng}}}}}"


#: Certified upper ends of M^KLR_tv (scripts/certify_klr_upper.py), per model.
KLR_UPPER = {
    "CNOT": "cnot-enclosed/klr_tv_upper_cnot_0.999.csv",
    "duration": "cnot-enclosed/klr_tv_upper_duration_0.999.csv",
    "3-qubit": "multiparameter-margin-enclosed/klr_tv_upper_threeq_0.999.csv",
    "4-qubit": "scaling-enclosed/klr_tv_upper_scaling4q_0.999.csv",
    "1-qubit": "single-qubit-enclosed/klr_tv_upper_single_qubit_0.999.csv",
}


def klr_upper(res, model, structure, column):
    """One column of the KLR upper-end file of ``model`` for one structure."""
    return enclosed(res, KLR_UPPER[model], "structure", structure, column)


def enclosed(res, path, key_field=None, key=None, column="M_lo"):
    """One column of an Arb-enclosed result file, ordered by controller.

    Enclosed trees (scripts/certify_surveys.py) hold certified
    lower ("_lo") and upper ("_hi") ends. Tables: lower ends of
    safe quantities, upper ends of witnesses and crossings.
    """
    rows = read(res / path)
    if key_field is not None:
        rows = [r for r in rows if r[key_field] == key]
    if rows and "controller" in rows[0]:
        rows.sort(key=lambda r: int(r["controller"]))
    return np.array([float(r[column]) for r in rows])


def wc_table(path, label, groups):
    """Worst-case-over-inputs counterpart of an ensemble table.

    ``groups`` lists (row label, {column: array}) with the enclosed
    worst-case M, r_0 and r_FS and their average-case values for the ratio.
    """
    with path.open("w") as f:
        f.write("% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n")
        f.write("\\begin{tabular}{lccccc}\n\\hline\n")
        f.write(
            f"\\multicolumn{{6}}{{l}}{{{label}; worst case over input states, "
            "enclosed lower bounds}} \\\\\n\\hline\n"
            "structure & $M_{\\mathrm{wc}}$ & $r_{0,\\mathrm{wc}}$ & "
            "$r_{\\mathrm{FS,wc}}$ & $M_{\\mathrm{wc}}/M$ & "
            "$r_{\\mathrm{FS,wc}}/r_{\\mathrm{FS}}$ \\\\\n\\hline\n"
        )
        for lab, c in groups:
            f.write(
                f"{lab} & {spread(c['Mwc'], bound='down')} & "
                f"{spread(c['r0wc'], bound='down')} & "
                f"{spread(c['rfswc'], bound='down')} & "
                f"{spread(c['Mwc'] / c['M'], ratio=True)} & "
                f"{spread(c['rfswc'] / c['rfs'], ratio=True)} \\\\\n"
            )
        f.write("\\hline\n\\end{tabular}\n")
    print(f"wrote {path.name}")


def wc_columns(res, path, key_field, key):
    cols = {}
    for name, column in (
        ("M", "M_lo"),
        ("rfs", "rfs_lo"),
        ("Mwc", "Mwc_lo"),
        ("r0wc", "r0wc_lo"),
        ("rfswc", "rfswc_lo"),
    ):
        cols[name] = enclosed(res, path, key_field, key, column)
    return cols


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--allow-missing",
        action="store_true",
        help="skip artefacts whose inputs are absent (development only)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "paper-xqrm",
        help="artefact root (default results/paper-xqrm; make verify writes under build/)",
    )
    args = ap.parse_args()
    res = ROOT / "results"
    configure(res, args.allow_missing)
    out = args.out / "tables"
    out.mkdir(parents=True, exist_ok=True)

    # Multiparameter margins from the angular-continuation run.
    mp = read(res / "multiparameter-margin-python/multiparam_0.999_angular.csv")
    # M^K and M^K_tv come from the enclosed comparison files
    # (scripts/xqrm_certify_tables.py kosut), read per table below.
    tvb = read(res / "multiparameter-margin-python/tv_bracket_0.999.csv")

    dir_names = [c[2:] for c in mp[0] if c.startswith("M_")]
    M_dirs = np.array([[float(r[f"M_{n}"]) for n in dir_names] for r in mp])
    M_worst, M_best = M_dirs.min(axis=1), M_dirs.max(axis=1)

    # Table: single-qubit pi-pulse compared with analytic truth.
    sq_csv = res / "single-qubit-python/single_qubit_0.999.csv"
    if have(sq_csv, out / "tab_singlequbit.tex"):
        sq = read(sq_csv)
        with (out / "tab_singlequbit.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lccccccc}\n\\hline\n")
            f.write(
                "structure & $M$ & $\\delta^\\ast$ & $r_0$ & "
                "$r_{\\mathrm{FS}}$ & $m_{\\mathrm{adv}}$ & $M^{\\mathrm{KLR}}$ & "
                "$M^{\\mathrm{KLR}}_{\\mathrm{tv}}$ \\\\\n\\hline\n"
            )
            sq_kos = {
                r["structure"]: r
                for r in read(
                    res / "single-qubit-enclosed/kosut_single_qubit_0.999.csv"
                )
            }
            sq_up = {r["structure"]: r for r in read(res / KLR_UPPER["1-qubit"])}
            sq_enc = {
                r["structure"]: r
                for r in read(res / "single-qubit-enclosed/single_qubit_0.999.csv")
            }
            for r in sq:
                # Certified lower ends and the enclosed crossing (the M
                # bracket's witness end) replace the floating values.
                e = sq_enc[r["structure"]]
                r = dict(r)
                k = sq_kos[r["structure"]]
                r.update(
                    M=e["M_lo"],
                    delta_star=e["M_hi"],
                    r0=e["r0_lo"],
                    r_fs=e["rfs_lo"],
                    KM=k["KM_hi"],
                    KM_tv=k["KMtv_lo"],
                    KM_tv_up=sq_up[r["structure"]]["KMtvup_hi"],
                )
                # The benchmark uses delta Z/2. Both NOT examples report
                # the coefficient of Z, including every witness and radius.
                if r["structure"] == "detuning":
                    for key in (
                        "M",
                        "delta_star",
                        "r0",
                        "r_fs",
                        "m_adv",
                        "KM",
                        "KM_tv",
                        "KM_tv_up",
                    ):
                        if r[key] not in ("", "nan"):
                            r[key] = Fraction(r[key]) / 2
                if "adv_violated" in r:
                    show_adv = int(r["adv_violated"])
                else:
                    show_adv = r.get("m_adv", "") not in ("", "nan")
                # Lower ends round down; the crossing, the violating
                # amplitude and the upper ends round up.
                madv = dec(r["m_adv"], 5, "up") if show_adv else "--"
                f.write(
                    f"{r['structure']} & {dec(r['M'], 5, 'down')} & "
                    f"{dec(r['delta_star'], 5, 'up')} & "
                    f"{dec(r['r0'], 5, 'down')} & {dec(r['r_fs'], 5, 'down')} & "
                    f"{madv} & {dec(r['KM'], 5, 'up')} & "
                    f"{dec(r['KM_tv'], 5, 'down')}--{dec(r['KM_tv_up'], 5, 'up')} "
                    "\\\\\n"
                )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_singlequbit.tex")

    # Table: CNOT transfer study, median [min, max] over the ensemble.
    cnot_csv = res / "cnot-python/cnot_margins_0.999.csv"
    if have(cnot_csv, out / "tab_cnot.tex"):
        cn = read(cnot_csv)
        with (out / "tab_cnot.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lcccccc}\n\\hline\n")
            f.write(
                f"\\multicolumn{{7}}{{l}}{{median [min, max] over "
                f"{len(cn)} controllers}} \\\\\n\\hline\n"
                "structure & $M$ & $r_0^{\\mathrm{avg}}$ & $r_{\\mathrm{FS}}$ & "
                "$M/M^{\\mathrm{KLR}}$ & $r_{\\mathrm{FS}}/M^{\\mathrm{KLR}}_{\\mathrm{tv}}$ & "
                "\\shortstack{count\\\\ $r_{\\mathrm{FS}}/M^{\\mathrm{KLR}}_{\\mathrm{tv}}>1$} "
                "\\\\\n\\hline\n"
            )
            cne = "cnot-enclosed/cnot_margins_0.999.csv"
            for tag, lab in (("H0", "drift"), ("X1", "$X_1$"), ("X2", "$X_2$")):
                M = enclosed(res, cne, "structure", tag, "M_lo")
                r0 = enclosed(res, cne, "structure", tag, "r0_lo")
                rfs = enclosed(res, cne, "structure", tag, "rfs_lo")
                # Certified lower ends of the ratios against the enclosed
                # comparison margins (scripts/xqrm_certify_tables.py).
                kc = "cnot-enclosed/kosut_cnot_0.999.csv"
                q_M = enclosed(res, kc, "structure", tag, "M_over_KM_lo")
                q_r = enclosed(res, kc, "structure", tag, "rfs_over_KMtv_hi")
                q_c = klr_upper(res, "CNOT", tag, "rfs_over_KMtvup_lo")
                f.write(
                    f"{lab} & {spread(M, bound='down')} & "
                    f"{spread(r0, bound='down')} & "
                    f"{spread(rfs, bound='down')} & "
                    f"{spread(q_M, ratio=True, bound='down')} & "
                    f"{ratio_bracket(q_c, q_r)} & "
                    f"{int((q_c > 1).sum())}--{int((q_r > 1).sum())}/{len(q_r)} "
                    "\\\\\n"
                )
            Mg = enclosed(res, "cnot-enclosed/cnot_dephasing_0.999.csv", column="M_lo")
            gs = enclosed(res, "cnot-enclosed/cnot_dephasing_0.999.csv", column="M_hi")
            if np.any(gs < Mg):
                raise SystemExit("ERROR: a dephasing enclosure has M_hi below M_lo")
            # The enclosure is far narrower than two decimals, so print
            # its largest relative width, rounded up.
            f.write("\\hline\n")
            f.write(
                f"dephasing rate & {spread(Mg, bound='down')} & & & & "
                f"\\shortstack{{$\\gamma^\\ast/M_\\gamma-1$\\\\ "
                f"$\\le$ {sci_up(deviation_from_one(gs, Mg))}}} & \\\\\n"
            )
            f.write(
                "\\hline\n\\multicolumn{7}{l}{$\\gamma^\\ast/M_\\gamma-1$: "
                "largest relative width of the enclosure, rounded up.}\\\\\n"
            )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_cnot.tex")

    # Table: multi-parameter geometry summary (medians over the ensemble).
    with (out / "tab_multiparam.tex").open("w") as f:
        f.write("% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n")
        f.write("\\begin{tabular}{lccc}\n\\hline\n")
        f.write("quantity & median & min & max \\\\\n\\hline\n")
        ang_in = col(
            read(res / "multiparameter-margin-python/joint_gauge_0.999.csv"),
            "ang_inradius_cert",
        )
        for label, v in [
            ("angular free region inradius ($\\ell^2$)", ang_in),
            ("polytope inradius ($\\ell^2$)", col(mp, "inradius_l2")),
            ("polytope inradius ($\\ell^\\infty$ box)", col(mp, "inradius_linf")),
            ("worst sampled directional margin $M(d)$ (of 14)", M_worst),
            ("best sampled directional margin $M(d)$", M_best),
            ("anisotropy $\\max_d M/\\min_d M$", M_best / M_worst),
            ("iteration gain $\\min_d M(d)/$angular inradius", M_worst / ang_in),
            (
                "iteration gain $\\min_d M(d)/$polytope inradius",
                M_worst / col(mp, "inradius_l2"),
            ),
        ]:
            f.write(f"{label} & {median_min_max(v)} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")

    # Table: combined-structure gauge region against the cross-polytope.
    jg_csv = res / "multiparameter-margin-python/joint_gauge_0.999.csv"
    if have(jg_csv, out / "tab_gauge.tex"):
        jg = read(jg_csv)
        with (out / "tab_gauge.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lccc}\n\\hline\n")
            f.write("quantity & median & min & max \\\\\n\\hline\n")
            for label, v in [
                ("gauge/polytope, diagonal directions", col(jg, "diag_gain_med")),
                (
                    "gauge/polytope, certified Euclidean inradius",
                    col(jg, "inradius_gain_cert"),
                ),
                (
                    "gauge/polytope, sampled inradius estimate",
                    col(jg, "inradius_gain_est"),
                ),
                ("certified gauge inradius", col(jg, "inradius_gauge_cert")),
                (
                    "trajectory vertex-gauge / separable, equal-budget box",
                    col(jg, "traj_gain"),
                ),
                (
                    "angular gauge / joint gauge, diagonal directions",
                    col(jg, "ang_diag_gain"),
                ),
                (
                    "angular gauge / joint gauge, certified inradius",
                    col(jg, "ang_inradius_gain"),
                ),
            ]:
                f.write(f"{label} & {median_min_max(v)} \\\\\n")
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_gauge.tex")

    # Table: r_0, r_FS, M, M^K (constant class) and M^K_tv (trajectory class);
    # r_FS from fs_validity.
    fs = read(res / "time-bandwidth-bound-python/fs_validity_0.999.csv")
    with (out / "tab_tv.tex").open("w") as f:
        f.write("% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n")
        # Eight stacked columns: narrower gaps keep it within the text width.
        f.write(
            "\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{lccccccc}\n\\hline\n"
        )
        f.write(
            f"\\multicolumn{{8}}{{l}}{{median [min, max] over "
            f"{len(mp)} controllers}} \\\\\n\\hline\n"
            "structure & $r_0^{\\mathrm{avg}}$ & $r_{\\mathrm{FS}}$ & $M$ & $M^{\\mathrm{KLR}}$ & "
            "$M^{\\mathrm{KLR}}_{\\mathrm{tv}}$ & $M/M^{\\mathrm{KLR}}$ & "
            "\\shortstack{$r_{\\mathrm{FS}}/$\\\\ $M^{\\mathrm{KLR}}_{\\mathrm{tv}}$} "
            "\\\\\n\\hline\n"
        )
        rays = "multiparameter-margin-enclosed/rays_0.999.csv"
        for j, tag in enumerate(("H0", "H1", "H2")):
            r0 = enclosed(res, rays, "ray", f"e{j}", "r0_lo")
            rfs = enclosed(res, rays, "ray", f"e{j}", "rfs_lo")
            M = enclosed(res, rays, "ray", f"e{j}", "M_lo")
            kt = "multiparameter-margin-enclosed/kosut_threeq_0.999.csv"
            MK = enclosed(res, kt, "structure", tag, "KM_hi")
            MKtv = enclosed(res, kt, "structure", tag, "KMtv_lo")
            MKtv_up = klr_upper(res, "3-qubit", tag, "KMtvup_hi")
            q_M = enclosed(res, kt, "structure", tag, "M_over_KM_lo")
            q_r = enclosed(res, kt, "structure", tag, "rfs_over_KMtv_hi")
            q_c = klr_upper(res, "3-qubit", tag, "rfs_over_KMtvup_lo")
            n = len(rfs)
            f.write(
                f"$H_{j}$ & {spread(r0, bound='down')} & "
                f"{spread(rfs, bound='down')} & "
                f"{spread(M, bound='down')} & {spread(MK, bound='up')} & "
                f"{value_bracket(MKtv, MKtv_up)} & "
                f"{spread(q_M, ratio=True, bound='down')} & "
                f"{ratio_bracket(q_c[:n], q_r[:n])} \\\\\n"
            )
        f.write("\\hline\n\\end{tabular}\n")

    # Table: trajectory brackets [r_FS, m_adv] and constant-class brackets
    # [M, M_upper] from tv_bracket; r_FS must agree with fs_validity (H1).
    rfs_h1 = {
        int(r["controller"]): float(r["r_fs"]) for r in fs if r["structure"] == "H1"
    }
    with (out / "tab_tvbracket.tex").open("w") as f:
        f.write("% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n")
        f.write("\\begin{tabular}{lcccccc}\n\\hline\n")
        # Entries are in units of 10^-3, stated once in the header.
        f.write(
            "controller & $r_{\\mathrm{FS}}$ & $m_{\\mathrm{adv}}$ & "
            "$M$ & $M_{\\mathrm{upper}}$ & gap lower & gap upper "
            "\\\\\n & \\multicolumn{6}{c}{(all in units of $10^{-3}$)} "
            "\\\\\n\\hline\n"
        )
        for r in tvb:
            M, ub = float(r["M_const"]), float(r["m_adv"])
            lo = float(r["r_fs"])
            ref = rfs_h1.get(int(r["controller"]))
            if ref is not None and abs(ref - lo) > 1e-9 * max(1.0, abs(ref)):
                raise SystemExit(
                    f"ERROR: controller {r['controller']} has r_FS = {lo:.9e} in "
                    f"the bracket record and {ref:.9e} in the validity record. "
                    "The two runs disagree; the records must be reconciled."
                )
            mup = float(r["M_const_upper"])
            g_lo = r["gap_lower"]
            g_hi = r["gap_upper"]

            def milli(x, mode):
                return dec(_exact(x) * 1000, 2, mode)

            # Lower ends (r_FS, M, gap lower) round down; witnesses and
            # upper ends (m_adv, M_upper, gap upper) round up.
            cell_lo = milli(float(g_lo), "down") if g_lo != "" else "n/a"
            cell_hi = milli(float(g_hi), "up") if g_hi != "" else "n/a"
            f.write(
                f"{r['controller']} & {milli(lo, 'down')} & {milli(ub, 'up')} & "
                f"{milli(M, 'down')} & "
                + (milli(mup, "up") if np.isfinite(mup) else "n/a")
                + f" & {cell_lo} & {cell_hi} \\\\\n"
            )
        f.write("\\hline\n\\end{tabular}\n")

    # Table: adversarial attacks on M^K (constant class, an over-claim probe)
    # and on M^K_tv (trajectory class, a validity test). One line per
    # (structure, class): worst fidelity at budget M and at 1.05 M over the
    # control grid and the x4-refined grid, plus violation counts at budget M.
    def _val_rows(val, label):
        # Grid labels ("grid", "x4", "x16", ...) read off the header so
        # the table follows the refinement set of the attack script.
        grids = [
            h[len("Fmin_m1_") :] for h in val[0].keys() if h.startswith("Fmin_m1_")
        ]
        lines = []
        for tag in ("H0", "H1", "H2"):
            rows_t = [
                r
                for r in val
                if r["structure"] == tag and r["KM"] and float(r["KM"]) > 0
            ]
            fmin1 = np.array(
                [min(float(r[f"Fmin_m1_{g}"]) for g in grids) for r in rows_t]
            )
            fmin105 = np.array(
                [min(float(r[f"Fmin_m105_{g}"]) for g in grids) for r in rows_t]
            )
            v1 = int((fmin1 < 0.999).sum())
            lines.append(
                f"$H_{tag[1]}$, {label} & {2 * len(grids) * len(rows_t)} & "
                f"{dec(fmin1.min(), 6, 'down')} & {dec(fmin105.min(), 6, 'down')} & "
                f"{v1} \\\\\n"
            )
        return lines

    def _fs_val_rows(val):
        lines = []
        for tag in ("H0", "H1", "H2"):
            rows_t = [r for r in val if r["structure"] == tag]
            fmin1 = np.array(
                [min(float(r[f"Fmin_m1_x{q}"]) for q in REFINEMENTS) for r in rows_t]
            )
            fmin105 = np.array(
                [min(float(r[f"Fmin_m105_x{q}"]) for q in REFINEMENTS) for r in rows_t]
            )
            v1 = int((fmin1 < 0.999).sum())
            lines.append(
                f"$H_{tag[1]}$, $r_{{\\mathrm{{FS}}}}$ & "
                f"{2 * len(REFINEMENTS) * len(rows_t)} & "
                f"{dec(fmin1.min(), 6, 'down')} & {dec(fmin105.min(), 6, 'down')} & "
                f"{v1} \\\\\n"
            )
        return lines

    val_csv = res / "time-bandwidth-bound-python/validity_0.999.csv"
    val_tv_csv = res / "time-bandwidth-bound-python/validity_0.999_tv.csv"
    fs_val_csv = res / "time-bandwidth-bound-python/fs_validity_0.999.csv"
    if have(val_csv, out / "tab_validity.tex"):
        with (out / "tab_validity.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lcccc}\n\\hline\n")
            f.write(
                "structure, budget $m$ & attacks & $\\min\\F$ at $m$ & "
                "$\\min\\F$ at $\\xqBudgetFactor\\,m$ & viol.\\ at $m$ \\\\\n\\hline\n"
            )
            for line in _val_rows(read(val_csv), "$M^{\\mathrm{KLR}}$"):
                f.write(line)
            if have(val_tv_csv):
                f.write("\\hline\n")
                for line in _val_rows(
                    read(val_tv_csv), "$M^{\\mathrm{KLR}}_{\\mathrm{tv}}$"
                ):
                    f.write(line)
            if have(fs_val_csv):
                f.write("\\hline\n")
                for line in _fs_val_rows(read(fs_val_csv)):
                    f.write(line)
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_validity.tex")

    # Table: amplitude damping together with joint two-rate margins.
    amp_csv = res / "lindblad-margin-python/open_amp_0.999.csv"
    if have(amp_csv, out / "tab_amp.tex"):
        am = read(amp_csv)
        with (out / "tab_amp.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lccc}\n\\hline\n")
            f.write("quantity & median & min & max \\\\\n\\hline\n")
            ope = "lindblad-margin-enclosed/open_rates_0.999.csv"
            r0a = enclosed(res, ope, "structure", "amp_damping", "r0_lo")
            Ma = enclosed(res, ope, "structure", "amp_damping", "M_lo")
            xa = enclosed(res, ope, "structure", "amp_damping", "M_hi")
            Md = enclosed(res, ope, "structure", "diagonal", "M_lo")
            xd = enclosed(res, ope, "structure", "diagonal", "M_hi")
            for label, v in [
                ("one-step radius $r_0^{\\gamma_-}$ (amp.\\ damping)", r0a),
                ("iterated certified $M_{\\gamma_-}$ (amp.\\ damping)", Ma),
                ("enclosed crossing $\\gamma_-^\\ast$ (upper end)", xa),
                ("first-order factor $\\gamma_-^\\ast/r_0^{\\gamma_-}$", xa / r0a),
                ("conservatism $\\gamma_-^\\ast/M_{\\gamma_-}$", xa / Ma),
                ("common rate $g$, free simplex radius", col(am, "g_cert_diag")),
                ("common rate $g$, iterated $M_{\\mathrm{diag}}$", Md),
                ("conservatism $g^\\ast/M_{\\mathrm{diag}}$", xd / Md),
            ]:
                f.write(f"{label} & {median_min_max(v)} \\\\\n")
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_amp.tex")

    # Table: robust-vs-nominal controller families.
    rn_csv = res / "cnot-python/robust_vs_nominal_0.999.csv"
    if have(rn_csv, out / "tab_robust.tex"):
        rn = read(rn_csv)
        with (out / "tab_robust.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lcccc}\n\\hline\n")
            f.write(
                "quantity & nominal med [IQR] & \\shortstack{ensemble-optimised\\\\med [IQR]} "
                "& ratio & ensemble lower \\\\\n\\hline\n"
            )
            for key, lab in (
                ("M_H0", "iterated $M$, drift"),
                ("M_X1", "iterated $M$, $X_1$"),
                ("M_X2", "iterated $M$, $X_2$"),
                ("rfs_X1", "$r_{\\mathrm{FS}}$, $X_1$"),
                ("rfs_X2", "$r_{\\mathrm{FS}}$, $X_2$"),
                ("madv_X1", "$m_{\\mathrm{adv}}$, $X_1$"),
                ("madv_X2", "$m_{\\mathrm{adv}}$, $X_2$"),
            ):
                if key.startswith("madv_") and key not in rn[0]:
                    continue
                nom = {r["seed"]: float(r[key]) for r in rn if r["kind"] == "nominal"}
                rob = {r["seed"]: float(r[key]) for r in rn if r["kind"] == "robust"}
                seeds = sorted(set(nom) & set(rob))
                a = np.array([nom[k] for k in seeds])
                b = np.array([rob[k] for k in seeds])
                qa = np.percentile(a, [25, 50, 75])
                qb = np.percentile(b, [25, 50, 75])
                # Paired by seed: number of pairs where robust < nominal.
                down = int(np.sum(b < a))
                f.write(
                    f"{lab} & {fmt(qa[1])} [{fmt(qa[0])}, {fmt(qa[2])}] "
                    f"& {fmt(qb[1])} [{fmt(qb[0])}, {fmt(qb[2])}] & "
                    f"{qb[1] / qa[1]:.2f} & {down}/{len(seeds)} \\\\\n"
                )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_robust.tex")

    # Table: four-qubit scaling study, with cost in evaluation counts.
    sc_csv = res / "scaling-python/scaling4q_margins_0.999.csv"
    if have(sc_csv, out / "tab_scaling.tex"):
        sc = read(sc_csv)
        with (out / "tab_scaling.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lccccc}\n\\hline\n")
            f.write(
                f"\\multicolumn{{6}}{{l}}{{median [min, max] over "
                f"{len(sc)} controllers}} \\\\\n\\hline\n"
                "structure & $M$ & $r_0^{\\mathrm{avg}}$ & $r_{\\mathrm{FS}}$ & "
                "$M/M^{\\mathrm{KLR}}$ & $r_{\\mathrm{FS}}/M^{\\mathrm{KLR}}_{\\mathrm{tv}}$ \\\\\n"
                "\\hline\n"
            )
            tags = ["H0"] + [f"X{q}" for q in (1, 2, 3, 4)]
            sce = "scaling-enclosed/scaling4q_margins_0.999.csv"
            for tag in tags:
                M = enclosed(res, sce, "structure", tag, "M_lo")
                r0 = enclosed(res, sce, "structure", tag, "r0_lo")
                rfs = enclosed(res, sce, "structure", tag, "rfs_lo")
                ks = "scaling-enclosed/kosut_scaling4q_0.999.csv"
                q_M = enclosed(res, ks, "structure", tag, "M_over_KM_lo")
                q_r = enclosed(res, ks, "structure", tag, "rfs_over_KMtv_hi")
                q_c = klr_upper(res, "4-qubit", tag, "rfs_over_KMtvup_lo")
                lab = "drift" if tag == "H0" else f"$X_{tag[1]}$"
                f.write(
                    f"{lab} & {spread(M, bound='down')} & "
                    f"{spread(r0, bound='down')} & "
                    f"{spread(rfs, bound='down')} & "
                    f"{spread(q_M, ratio=True, bound='down')} & "
                    f"{ratio_bracket(q_c, q_r)} \\\\\n"
                )
            f.write("\\hline\n")
            ne = col(sc, "n_evals_iter")
            nf = col(sc, "n_evals_fs")
            nk = col(sc, "n_evals_kosut")
            f.write(
                f"\\multicolumn{{6}}{{l}}{{off-nominal evaluations per "
                f"controller, median [min, max]: iterated "
                f"${np.median(ne):.0f}$ [${ne.min():.0f}$, ${ne.max():.0f}$], "
                f"angular one-step ${nf.max():.0f}$, time-bandwidth "
                f"${nk.max():.0f}$}} \\\\\n"
            )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_scaling.tex")

    # Table: threshold sweep of that dissipative first-order picture.
    ts_csv = res / "lindblad-margin-python/open_threshold_sweep.csv"
    if have(ts_csv, out / "tab_sweep.tex"):
        ts = read(ts_csv)
        sweep_ft = _setting("run_open_threshold_sweep.py", "THRESHOLDS")
        sweep_names = ("xqLooseThreshold", "xqThreshold", "xqTightThreshold")
        if len(sweep_ft) != len(sweep_names) or sweep_ft[1] != DEFAULT_FT:
            raise SystemExit(
                "ERROR: the threshold sweep is not the loose threshold, "
                "the paper threshold, and one tighter threshold."
            )
        with (out / "tab_sweep.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lccc}\n\\hline\n")
            heads = " & ".join(f"$\\FT = \\{name}$" for name in sweep_names)
            f.write(f"channel & {heads} \\\\\n\\hline\n")
            for chan, lab in (
                ("dephasing", "dephasing (predicts $1$)"),
                ("amp_damping", "amplitude damping (predicts $2$)"),
            ):
                cells = []
                for ft in sweep_ft:
                    v = np.array(
                        [
                            float(r["ratio"])
                            for r in ts
                            if r["channel"] == chan and abs(float(r["FT"]) - ft) < 1e-12
                        ]
                    )
                    # Median [min, max] and the cohort size. Only
                    # controllers nominally above F_T are eligible.
                    cells.append(
                        f"{np.median(v):.4f} [{dec(v.min(), 4, 'down')}, "
                        f"{dec(v.max(), 4, 'up')}] ({v.size})"
                    )
                f.write(f"{lab} & " + " & ".join(cells) + " \\\\\n")
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_sweep.tex")

    # Table: duration sweep of every certificate (CNOT, the structure X1).
    ds_csv = res / "cnot-python/duration_sweep_0.999.csv"
    if have(ds_csv, out / "tab_duration.tex"):
        ds = read(ds_csv)
        with (out / "tab_duration.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lccccc}\n\\hline\n")
            f.write(
                "\\multicolumn{6}{l}{structure $X_1$; median [min, max] over "
                "the controllers of each duration} \\\\\n\\hline\n"
                "$t_f$ & $M$ & $r_0^{\\mathrm{avg}}$ & $r_{\\mathrm{FS}}$ & $M^{\\mathrm{KLR}}$ & "
                "$M^{\\mathrm{KLR}}_{\\mathrm{tv}}$ \\\\\n"
                "\\hline\n"
            )
            for tf in (4.0, 8.0, 16.0, 32.0):
                sel = [r for r in ds if abs(float(r["tf"]) - tf) < 1e-9]
                enc = [
                    r
                    for r in read(res / "cnot-enclosed/duration_sweep_0.999.csv")
                    if abs(float(r["tf"]) - tf) < 1e-9
                ]
                if [r["seed"] for r in enc] != [r["seed"] for r in sel]:
                    raise SystemExit("ERROR: enclosed duration rows do not match")
                kd = [
                    r
                    for r in read(res / "cnot-enclosed/kosut_duration_0.999.csv")
                    if abs(float(r["tf"]) - tf) < 1e-9
                ]
                if [r["seed"] for r in kd] != [r["seed"] for r in sel]:
                    raise SystemExit("ERROR: enclosed Kosut duration rows do not match")
                ku = {
                    (r["tf"], r["seed"]): r for r in read(res / KLR_UPPER["duration"])
                }
                up = [float(ku[(r["tf"], r["seed"])]["KMtvup_hi"]) for r in kd]
                cell = {
                    "KM": spread([float(r["KM_hi"]) for r in kd], bound="up"),
                    "KMtv": value_bracket([float(r["KMtv_lo"]) for r in kd], up),
                }
                cell.update(
                    {
                        k: spread([float(r[f"{k}_lo"]) for r in enc], bound="down")
                        for k in ("M", "r0", "rfs")
                    }
                )
                f.write(
                    f"{tf:g} ({len(sel)}) & {cell['M']} & {cell['r0']} & "
                    f"{cell['rfs']} & {cell['KM']} & "
                    f"{cell['KMtv']} \\\\\n"
                )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_duration.tex")

    # Table: open-system dephasing margins.
    open_csv = res / "lindblad-margin-python/open_margins_0.999.csv"
    if have(open_csv, out / "tab_open.tex"):
        op = read(open_csv)
        with (out / "tab_open.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lccc}\n\\hline\n")
            f.write("quantity & median & min & max \\\\\n\\hline\n")
            ope = "lindblad-margin-enclosed/open_rates_0.999.csv"
            Mg = enclosed(res, ope, "structure", "dephasing", "M_lo")
            r0g = enclosed(res, ope, "structure", "dephasing", "r0_lo")
            crossing = enclosed(res, ope, "structure", "dephasing", "M_hi")
            if len(Mg) != len(op):
                raise SystemExit("ERROR: enclosed open rates do not match the survey")
            for label, v, digits in [
                ("iterated certified $M_\\gamma$", Mg, None),
                ("one-step $r_0^\\gamma$", r0g, None),
                ("enclosed crossing $\\gamma^\\ast$ (upper end)", crossing, None),
                ("conservatism $\\gamma^\\ast/r_0^\\gamma$", crossing / r0g, 5),
            ]:
                if digits:
                    f.write(
                        f"{label} & {np.median(v):.{digits}f} & "
                        f"{dec(v.min(), digits, 'down')} & "
                        f"{dec(v.max(), digits, 'up')} \\\\\n"
                    )
                else:
                    f.write(f"{label} & {median_min_max(v)} \\\\\n")
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_open.tex")

    # Tables: state targets (GHZ detuning, TFIM preparation).
    se = res / "state-examples-python"
    ghz_csv = se / "ghz_detuning_0.999.csv"
    if have(ghz_csv, out / "tab_states_ghz.tex"):
        gz = read(ghz_csv)
        with (out / "tab_states_ghz.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{rcccccc}\n\\hline\n")
            f.write(
                "$n$ & $C^{\\mathrm{st}}$ & $s$ (Choi) & "
                "$r^{\\mathrm{st}} = \\delta^\\ast_{\\mathrm{st}}$ & "
                "$r_{\\mathrm{FS}}$ & $\\delta^\\ast_{\\mathrm{gate}}$ & "
                "$M$, prep.\\ and hold \\\\\n\\hline\n"
            )
            for r in gz:
                f.write(
                    f"{r['n']} & {float(r['C_state_hold']):.2f} & "
                    f"{float(r['C_choi_hold']):.2f} & "
                    f"{fmt(r['r_state_hold'], 3, 'down')} & "
                    f"{fmt(r['r_gate_hold'], 3, 'down')} & "
                    f"{fmt(float(r['crossing_gate_hold']))} & "
                    f"{fmt(r['M_all'], 4, 'down')} \\\\\n"
                )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_states_ghz.tex")
    tf_csv = se / "tfim_preparation_0.999.csv"
    if have(tf_csv, out / "tab_states_tfim.tex"):
        tf = read(tf_csv)
        with (out / "tab_states_tfim.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{rrccccccc}\n\\hline\n")
            f.write(
                "$L$ & $h_0$ & gap & $C_{\\mathrm{prep}}$ & $\\sigma/\\Delta E$ & "
                "$r_1$ & $r_1^{\\int}$ & $M_-$ (evals) & $M_+$ (evals) \\\\\n\\hline\n"
            )
            tfe = read(res / "state-examples-enclosed/tfim_preparation_0.999.csv")

            def tfim_key(rows):
                return [(int(r["L"]), float(r["h0"])) for r in rows]

            if tfim_key(tfe) != tfim_key(tf):
                raise SystemExit("ERROR: enclosed TFIM rows do not match")
            # Enclosed lower ends of the gap, radii and margins (with their
            # enclosure counts); C_prep_fd is a finite-difference estimate.
            for r, e in zip(tf, tfe, strict=True):
                f.write(
                    f"{r['L']} & {float(r['h0']):.2f} & "
                    f"{fmt(e['gap_lo'], 3, 'down')} & "
                    f"{float(r['C_prep_fd']):.3f} & "
                    f"{dec(e['sigma_over_gap_hi'], 3, 'up')} & "
                    f"{fmt(e['r_one_step_lo'], 3, 'down')} & "
                    f"{fmt(e['r_integrated_lo'], 3, 'down')} & "
                    f"{dec(e['M_minus_lo'], 4, 'down')} ({e['M_minus_n']}) & "
                    f"{dec(e['M_plus_lo'], 4, 'down')} ({e['M_plus_n']}) \\\\\n"
                )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_states_tfim.tex")

    # Table: paired reversals (robust M > nominal M_upper and robust m_adv <
    # nominal r_FS on the same seed pair), per control structure.
    rn_csv = res / "cnot-python/robust_vs_nominal_0.999.csv"
    if have(rn_csv, out / "tab_reversal.tex"):
        pairs = {}
        for r in read(rn_csv):
            pairs.setdefault(r["seed"], {})[r["kind"]] = r
        seeds = sorted(s for s, v in pairs.items() if len(v) == 2)
        with (out / "tab_reversal.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{llcccc}\n\\hline\n")
            f.write(
                "structure & pair & $M^{\\mathrm{rob}}$ & "
                "$M^{\\mathrm{nom}}_{\\mathrm{upper}}$ & "
                "$m^{\\mathrm{rob}}_{\\mathrm{adv}}$ & "
                "$r^{\\mathrm{nom}}_{\\mathrm{FS}}$ \\\\\n"
                " & & \\multicolumn{4}{c}{(all in units of $10^{-3}$)} \\\\\n"
                "\\hline\n"
            )
            for k in ("X1", "X2"):
                for i, sd in enumerate(seeds, start=1):
                    rob, nom = pairs[sd]["robust"], pairs[sd]["nominal"]
                    if float(rob[f"M_{k}"]) > float(nom[f"Mupper_{k}"]) and float(
                        rob[f"madv_{k}"]
                    ) < float(nom[f"rfs_{k}"]):
                        f.write(
                            f"${k[0]}_{k[1]}$ & {i} & "
                            f"{dec(_exact(rob[f'M_{k}']) * 1000, 2, 'down')} & "
                            f"{dec(_exact(nom[f'Mupper_{k}']) * 1000, 2, 'up')} & "
                            f"{dec(_exact(rob[f'madv_{k}']) * 1000, 2, 'up')} & "
                            f"{dec(_exact(nom[f'rfs_{k}']) * 1000, 2, 'down')} "
                            "\\\\\n"
                        )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_reversal.tex")

    # Tables: targeted algorithm tests (crosstalk, rays).
    at = res / "algorithm-tests-python"
    ct_csv = at / "crosstalk_0.999.csv"
    if have(ct_csv, out / "tab_crosstalk.tex"):
        ct = read(ct_csv)
        with (out / "tab_crosstalk.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{rcccc}\n\\hline\n")
            f.write(
                "$\\kappa$ & Gram correlation & gauge gain & angular gain & "
                "min.\\ $\\F$ on boundaries \\\\\n\\hline\n"
            )
            for kap in sorted({float(r["kappa"]) for r in ct}, reverse=True):
                rr = [r for r in ct if float(r["kappa"]) == kap]

                def med(key, rr=rr):
                    return float(np.median([float(r[key]) for r in rr]))

                minF = min(
                    min(float(r["minF_gauge_boundary"]), float(r["minF_ang_boundary"]))
                    for r in rr
                )
                f.write(
                    f"{kap:g} & {med('gram_corr_max'):.4f} & "
                    f"{med('gain_gauge'):.2f} & {med('gain_ang'):.2f} & "
                    f"{dec(minF, 6, 'down')} \\\\\n"
                )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_crosstalk.tex")
    ry_csv = at / "rays_0.999.csv"
    if have(ry_csv, out / "tab_rays.tex"):
        labels = {
            "revival_lipschitz": "revival, Lipschitz step",
            "revival_angular": "revival, angular step",
            "touch": "touching curve",
            "noisy_band0": "noisy, no band",
            "noisy_band1e-09": "noisy, band $10^{-9}$",
        }
        with (out / "tab_rays.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lcccccc}\n\\hline\n")
            f.write(
                "ray & \\shortstack{first crossing\\\\ (noiseless)} & $M$ & "
                "$M_{\\mathrm{upper}}$ & status & "
                "unresolved & evaluations \\\\\n\\hline\n"
            )
            for r in read(ry_csv):
                f.write(
                    f"{labels[r['case']]} & {float(r['first_unsafe']):.8f} & "
                    f"{dec(r['M'], 8, 'down')} & {dec(r['M_upper'], 8, 'up')} & "
                    f"{r['reason']} & {r['n_unresolved']} & {r['n_evals']} \\\\\n"
                )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_rays.tex")

    # Table: bracket audit -- brackets achieved at the requested relative
    # width, without and with the evaluation band.
    ba_csv = res / "bracket-audit-python/brackets_0.999.csv"
    if have(ba_csv, out / "tab_audit.tex"):
        ba = read(ba_csv)
        with (out / "tab_audit.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{llrccccc}\n\\hline\n")
            f.write(
                "rule & band & runs & bracketed & unresolved & "
                "median width & max.\\ width & median evaluations \\\\\n\\hline\n"
            )
            names = {"angular": "angular", "precursor": "scalar, axes only"}
            for rule in ("angular", "precursor"):
                for band in sorted({float(r["band"]) for r in ba}):
                    rr = [
                        r for r in ba if r["rule"] == rule and float(r["band"]) == band
                    ]
                    w = np.array([float(r["rel_width"]) for r in rr])
                    ev = np.array([int(r["n_evals"]) for r in rr])
                    bl = "off" if band == 0 else fmt(band, 1)
                    f.write(
                        f"{names[rule]} & {bl} & {len(rr)} & "
                        f"{sum(r['reason'] == 'bracketed' for r in rr)} & "
                        f"{sum(r['reason'] == 'unresolved' for r in rr)} & "
                        f"{fmt(float(np.median(w)), 2)} & "
                        f"{fmt(float(w.max()), 2, 'up')} & "
                        f"{int(np.median(ev))} \\\\\n"
                    )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_audit.tex")
    # Tables: the sensitivity-aware, worst-case and input-specific
    # certificates on the CNOT ensemble (run_new_methods_example.py).
    nm_csv = res / "new-methods-python/new_methods_0.999.csv"
    if have(nm_csv, out / "tab_new_methods.tex"):
        nm = read(nm_csv)
        with (out / "tab_new_methods.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lcccccc}\n\\hline\n")
            n_ctrl = len({r["controller"] for r in nm})
            f.write(
                f"\\multicolumn{{7}}{{l}}{{ratios, median [min, max] over "
                f"{n_ctrl} controllers; floating point}} \\\\\n\\hline\n"
                "structure & static one-step & static, worst case & "
                "box & box, worst case & continued $M$ & evaluations \\\\\n\\hline\n"
            )
            for tag, lab in (("H0", "drift"), ("X1", "$X_1$"), ("X2", "$X_2$")):
                rr = [r for r in nm if r["structure"] == tag]

                def c(key, rr=rr):
                    return np.array([float(r[key]) for r in rr])

                f.write(
                    f"{lab} & {spread(c('r_chord') / c('r_path'), ratio=True)} & "
                    f"{spread(c('r_chord_wc') / c('r_path_wc'), ratio=True)} & "
                    f"{spread(c('box_chord') / c('box_path'), ratio=True)} & "
                    f"{spread(c('box_chord_wc') / c('r_path_wc'), ratio=True)} & "
                    f"{sci_up(deviation_from_one(c('M_chord'), c('M_path')))} & "
                    f"{spread(c('n_chord') / c('n_path'), ratio=True)} \\\\\n"
                )
            f.write(
                "\\hline\n\\multicolumn{7}{l}{each column: sensitivity-aware over "
                "path-length value of the same class (the worst-case box over "
                "the worst-case path radius);}\\\\\n"
                "\\multicolumn{7}{l}{continued $M$ and evaluations: "
                "sensitivity-aware over path-length continuation;}\\\\\n"
                "\\multicolumn{7}{l}{continued $M$: largest "
                "$|M_{\\mathrm{sa}}/M_{\\mathrm{path}}-1|$ over the controllers, "
                "rounded up (the two agree far below two decimals).}\\\\\n"
            )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_new_methods.tex")

    ig_csv = res / "new-methods-python/input_gauge_0.999.csv"
    if have(ig_csv, out / "tab_input_gauge.tex"):
        ig = read(ig_csv)
        with (out / "tab_input_gauge.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            f.write("\\begin{tabular}{lcc}\n\\hline\n")
            n_ctrl = len({r["controller"] for r in ig})
            f.write(
                "nominal rate & input-specific / diamond gauge & "
                "quadrature part \\\\\n\\hline\n"
            )
            for g in sorted({float(r["nominal_rate"]) for r in ig}):
                rr = [r for r in ig if float(r["nominal_rate"]) == g]
                ratio = np.array([float(r["ratio"]) for r in rr])
                quad = np.array([float(r["quadrature_part"]) for r in rr])
                diam = np.array([float(r["diamond_gauge"]) for r in rr])
                f.write(
                    f"{g:g} & {spread(ratio, ratio=True)} & "
                    f"{spread(quad / diam, ratio=True)} \\\\\n"
                )
            f.write(
                f"\\hline\n\\multicolumn{{3}}{{l}}{{median [min, max] over "
                f"{n_ctrl} controllers; floating point}} \\\\\n"
            )
            f.write("\\hline\n\\end{tabular}\n")
        print("wrote tab_input_gauge.tex")
    # Table: interval-enclosed margins, average case (trace amplitude) and
    # worst case over input states (scripts/certify_surveys.py). Lower
    # bounds are certified; each M bracket also has an enclosed witness.
    enc = [
        (
            "cnot-enclosed/cnot_margins_0.999.csv",
            "structure",
            "CNOT",
            ("H0", "X1", "X2"),
        ),
        (
            "multiparameter-margin-enclosed/rays_0.999.csv",
            "ray",
            "3-qubit",
            ("e0", "e1", "e2"),
        ),
        ("scaling-enclosed/scaling4q_margins_0.999.csv", "structure", "4-qubit", None),
        ("single-qubit-enclosed/single_qubit_0.999.csv", "structure", "1-qubit", None),
    ]
    if all(have(res / path, out / "tab_enclosed.tex") for path, *_ in enc):
        names = {"H0": "drift", "e0": "drift", "e1": "$H_1$", "e2": "$H_2$"}
        # Enclosed Kosut comparisons of each model, keyed by its structure
        # (the three-qubit rays e_j are the structures H_j).
        kosut = {
            "CNOT": ("cnot-enclosed/kosut_cnot_0.999.csv", {}),
            "3-qubit": (
                "multiparameter-margin-enclosed/kosut_threeq_0.999.csv",
                {"e0": "H0", "e1": "H1", "e2": "H2"},
            ),
            "4-qubit": ("scaling-enclosed/kosut_scaling4q_0.999.csv", {}),
            "1-qubit": ("single-qubit-enclosed/kosut_single_qubit_0.999.csv", {}),
        }
        with (out / "tab_enclosed.tex").open("w") as f:
            f.write(
                "% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n"
            )
            # Eight stacked columns: narrower gaps keep it within the text width.
            f.write(
                "\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{llcccccc}\n\\hline\n"
            )
            f.write(
                "model & structure & $M$ & $M_{\\mathrm{wc}}$ & "
                "$r_{\\mathrm{FS}}$ & $r_{\\mathrm{FS,wc}}$ & "
                "\\shortstack{$M_{\\mathrm{wc}}/$\\\\ $M^{\\mathrm{KLR}}_{\\mathrm{wc}}$} & "
                "\\shortstack{$r_{\\mathrm{FS,wc}}/$\\\\ "
                "$M^{\\mathrm{KLR}}_{\\mathrm{tv,wc}}$} "
                "\\\\\n\\hline\n"
            )
            for path, key, model, keep in enc:
                rows = read(res / path)
                kpath, kmap = kosut[model]
                krows = read(res / kpath)
                tags = keep or sorted({r[key] for r in rows})
                for tag in tags:
                    rr = [r for r in rows if r[key] == tag]

                    def c(k, rr=rr):
                        return np.array([float(r[k]) for r in rr])

                    kk = [r for r in krows if r["structure"] == kmap.get(tag, tag)]
                    kup = {
                        (r.get("controller"), r["structure"]): r
                        for r in read(res / KLR_UPPER[model])
                    }
                    cons = np.array(
                        [
                            float(
                                kup[(r.get("controller"), r["structure"])][
                                    "rfswc_over_KMtvwcup_lo"
                                ]
                            )
                            for r in kk
                        ]
                    )
                    if len(kk) != len(rr):
                        raise SystemExit(
                            f"ERROR: {kpath} does not match {path} on {tag}"
                        )

                    def kc(k, kk=kk):
                        return np.array([float(r[k]) for r in kk])

                    lab = names.get(tag, tag if tag[0] != "X" else f"$X_{tag[1:]}$")
                    f.write(
                        f"{model} ({len(rr)}) & {lab} & "
                        f"{spread(c('M_lo'), bound='down')} & "
                        f"{spread(c('Mwc_lo'), bound='down')} & "
                        f"{spread(c('rfs_lo'), bound='down')} & "
                        f"{spread(c('rfswc_lo'), bound='down')} & "
                        f"{spread(kc('Mwc_over_KMwc_lo'), ratio=True, bound='down')} & "
                        f"{ratio_bracket(cons, kc('rfswc_over_KMtvwc_hi'))} \\\\\n"
                    )
            f.write(
                "\\hline\n\\multicolumn{8}{l}{certified lower bounds, median "
                "[min, max] over the controllers; last column: over the upper and "
                "the}\\\\\n\\multicolumn{8}{l}{lower end of "
                "$M^{\\mathrm{KLR}}_{\\mathrm{tv,wc}}$, medians over "
                "[min, max]}\\\\\n\\hline\n\\end{tabular}\n"
            )
        print("wrote tab_enclosed.tex")
        cne = "cnot-enclosed/cnot_margins_0.999.csv"
        wc_table(
            out / "tab_cnot_wc.tex",
            "CNOT ensemble",
            [
                (lab, wc_columns(res, cne, "structure", tag))
                for tag, lab in (("H0", "drift"), ("X1", "$X_1$"), ("X2", "$X_2$"))
            ],
        )
        rays = "multiparameter-margin-enclosed/rays_0.999.csv"
        wc_table(
            out / "tab_tv_wc.tex",
            "three-qubit ensemble",
            [(f"$H_{j}$", wc_columns(res, rays, "ray", f"e{j}")) for j in range(3)],
        )
        sce = "scaling-enclosed/scaling4q_margins_0.999.csv"
        wc_table(
            out / "tab_scaling_wc.tex",
            "four-qubit ensemble",
            [
                (
                    "drift" if t == "H0" else f"$X_{t[1]}$",
                    wc_columns(res, sce, "structure", t),
                )
                for t in ("H0", "X1", "X2", "X3", "X4")
            ],
        )
        open_wc_table(res, out / "tab_open_wc.tex")
        search_table(res, out / "tab_search.tex")
        scaling_evidence_table(res, out / "tab_scaling_evidence.tex")
        brackets = out / "tab_trajectory_brackets.tex"
        if have(res / TRAJECTORY_WITNESSES, brackets):
            trajectory_bracket_table(res, brackets)
    print("wrote tab_multiparam.tex, tab_tv.tex, tab_tvbracket.tex")


#: The enclosed surveys behind the trajectory brackets: (name in the witness
#: file, table label, survey file, key column, key -> structure, structures).
TRAJECTORY_ENSEMBLES = (
    (
        "threeq",
        "3-qubit",
        "multiparameter-margin-enclosed/rays_0.999.csv",
        "ray",
        {"e0": "H0", "e1": "H1", "e2": "H2"},
        ("H0", "H1", "H2"),
    ),
    (
        "cnot",
        "CNOT",
        "cnot-enclosed/cnot_margins_0.999.csv",
        "structure",
        None,
        ("H0", "X1", "X2"),
    ),
    (
        "fourq",
        "4-qubit",
        "scaling-enclosed/scaling4q_margins_0.999.csv",
        "structure",
        None,
        ("H0", "X1", "X2", "X3", "X4"),
    ),
)

TRAJECTORY_WITNESSES = "adversarial-witnesses-enclosed/trajectory_witnesses_0.999.csv"


def trajectory_brackets(res):
    """Enclosed two-sided brackets of the uniform trajectory margin.

    Per (ensemble, structure, controller) and fidelity (``avg``
    trace amplitude, ``wc`` worst case over inputs). Lower end:
    certified trajectory-box radius (r_FS, Choi speed, or r_FS,wc,
    half-spread; certify_surveys.py). Upper end: max_k |delta_k| of
    an enclosed violating trajectory (certify_witnesses.py
    enclose-trajectories). Every surveyed row needs a confirmed
    witness and strictly ordered ends; anything else stops with
    the rows named.

    Returns [(label, structure, {case: (lower, upper) arrays})].
    """
    wit = {}
    for r in read(res / TRAJECTORY_WITNESSES):
        key = (r["ensemble"], r["structure"], int(r["controller"]), r["case"])
        wit[key] = r
    out, problems = [], []
    for name, label, path, key, names, structures in TRAJECTORY_ENSEMBLES:
        survey = {}
        for r in read(res / path):
            s = r[key] if names is None else names.get(r[key])
            if s is not None:
                survey[(s, int(r["controller"]))] = r
        for s in structures:
            ctrls = sorted(c for (t, c) in survey if t == s)
            if not ctrls:
                problems.append(f"{name} {s}: no rows in {path}")
                continue
            cases = {}
            for case, lo_col, hi_col in (
                ("avg", "rfs_lo", "rfs_hi"),
                ("wc", "rfswc_lo", "rfswc_hi"),
            ):
                lo, up = [], []
                for c in ctrls:
                    w = wit.get((name, s, c, case))
                    if w is None or w["found"] != "1" or w["violated"] != "1":
                        problems.append(
                            f"{name} {s} controller {c} {case}: no enclosed "
                            "violating trajectory"
                        )
                        continue
                    sv = survey[(s, c)]
                    a, rlo, rhi = (
                        float(w["amp_hi"]),
                        float(sv[lo_col]),
                        float(sv[hi_col]),
                    )
                    if not a > rhi:
                        what = "below" if a < rlo else "overlapping"
                        problems.append(
                            f"{name} {s} controller {c} {case}: witness amplitude "
                            f"{w['amp_hi']} {what} the certified radius "
                            f"[{sv[lo_col]}, {sv[hi_col]}]"
                        )
                        continue
                    lo.append(rlo)
                    up.append(a)
                cases[case] = (np.array(lo), np.array(up))
            out.append((f"{label} ({len(ctrls)})", s, cases))
        extra = {
            (s, c)
            for (e, s, c, _case) in wit
            if e == name and (s, c) not in survey and s in structures
        }
        if extra:
            problems.append(f"{name}: witnesses without a survey row {sorted(extra)}")
    if problems:
        raise SystemExit(
            "ERROR: the trajectory brackets are not complete and ordered:\n  "
            + "\n  ".join(problems)
            + "\nRerun certify_witnesses.py enclose-trajectories (and the "
            "enclosed surveys) before generating tab_trajectory_brackets.tex."
        )
    return out


def trajectory_bracket_table(res, path):
    """tab_trajectory_brackets.tex: the brackets of trajectory_brackets()."""
    groups = trajectory_brackets(res)
    with path.open("w") as f:
        f.write("% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n")
        f.write(
            "\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{llcccccc}\n\\hline\n"
        )
        f.write(
            " & & \\multicolumn{3}{c}{trace amplitude} & "
            "\\multicolumn{3}{c}{worst case over inputs} \\\\\n"
            "model & structure & $r_{\\mathrm{FS}}$ & $m_{\\mathrm{adv}}$ & "
            "\\shortstack{$m_{\\mathrm{adv}}/$\\\\ $r_{\\mathrm{FS}}$} & "
            "$r_{\\mathrm{FS,wc}}$ & $m_{\\mathrm{adv,wc}}$ & "
            "\\shortstack{$m_{\\mathrm{adv,wc}}/$\\\\ $r_{\\mathrm{FS,wc}}$} "
            "\\\\\n\\hline\n"
        )
        for label, s, cases in groups:
            lab = "drift" if s == "H0" else f"${s[0]}_{s[1:]}$"
            (lo, up), (lo_wc, up_wc) = cases["avg"], cases["wc"]
            f.write(
                f"{label} & {lab} & {spread(lo, bound='down')} & "
                f"{spread(up, bound='up')} & "
                f"{spread(up / lo, ratio=True)} & {spread(lo_wc, bound='down')} & "
                f"{spread(up_wc, bound='up')} & "
                f"{spread(up_wc / lo_wc, ratio=True)} \\\\\n"
            )
        f.write(
            "\\hline\n\\multicolumn{8}{l}{lower end: certified trajectory-box "
            "radius (enclosed lower bound); upper end: amplitude of an}\\\\\n"
            "\\multicolumn{8}{l}{enclosed violating trajectory; median "
            "[min, max] over the controllers}\\\\\n\\hline\n\\end{tabular}\n"
        )
    print(f"wrote {path.name}")


def open_wc_table(res, path):
    """Worst-case-over-inputs rate margins of the open-system examples.

    Worst-case channel fidelity (minimum over pure inputs with an
    ancilla) at process threshold F_T^2. M_wc: continued certified
    margin; r_0,wc: one-step radius; M_wc^hi: upper end from an
    enclosed witness input.
    """
    groups = []
    for model, ave, wc, tags in (
        (
            "three-qubit",
            "lindblad-margin-enclosed/open_rates_0.999.csv",
            "lindblad-margin-enclosed/open_rates_worst_0.999.csv",
            ("dephasing", "amp_damping", "diagonal"),
        ),
        (
            "CNOT",
            "cnot-enclosed/cnot_dephasing_0.999.csv",
            "cnot-enclosed/cnot_dephasing_worst_0.999.csv",
            ("dephasing",),
        ),
    ):
        for tag in tags:
            c = {
                "M": enclosed(res, ave, "structure", tag, "M_lo"),
                "Mwc": enclosed(res, wc, "structure", tag, "Mwc_lo"),
                "r0wc": enclosed(res, wc, "structure", tag, "r0wc_lo"),
                "Mwchi": enclosed(res, wc, "structure", tag, "Mwc_hi"),
            }
            if not len(c["M"]) == len(c["Mwc"]) > 0:
                raise SystemExit(f"ERROR: worst-case open rates do not match {ave}")
            lab = {"amp_damping": "amplitude damping"}.get(tag, tag)
            groups.append((f"{model} ({len(c['M'])}), {lab}", c))
    with path.open("w") as f:
        f.write("% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n")
        f.write("\\begin{tabular}{lccccc}\n\\hline\n")
        f.write(
            "\\multicolumn{6}{l}{rate margins; worst case over input states "
            "(with ancilla), threshold $F_T^2$} \\\\\n\\hline\n"
            "ensemble, channel & $M_{\\mathrm{wc}}$ & $r_{0,\\mathrm{wc}}$ & "
            "$M_{\\mathrm{wc}}^{\\mathrm{hi}}/M_{\\mathrm{wc}}$ & "
            "$M_{\\mathrm{wc}}/r_{0,\\mathrm{wc}}$ & "
            "$M_{\\mathrm{wc}}/M$ \\\\\n\\hline\n"
        )
        for lab, c in groups:
            f.write(
                f"{lab} & {spread(c['Mwc'], bound='down')} & "
                f"{spread(c['r0wc'], bound='down')} & "
                f"{spread(c['Mwchi'] / c['Mwc'], ratio=True)} & "
                f"{spread(c['Mwc'] / c['r0wc'], ratio=True)} & "
                f"{spread(c['Mwc'] / c['M'], ratio=True)} \\\\\n"
            )
        f.write(
            "\\hline\n\\multicolumn{6}{l}{enclosed lower bounds except the "
            "witness upper end $M_{\\mathrm{wc}}^{\\mathrm{hi}}$; median [min, max]"
            "}\\\\\n\\hline\n\\end{tabular}\n"
        )
    print(f"wrote {path.name}")


def search_table(res, path):
    """Continuation cost of the path, sensitivity-aware and KLR radius rules.

    Static margin along a ray is unique. Every valid radius rule
    with a violation search reaches it, so rules differ in cost.
    One-step radii at the nominal point, and evaluation and time
    ratios against the path rule, per structure, trace amplitude
    and worst case.
    """
    rows = read(res / "new-methods-python/klr_continuation_0.999.csv")
    same, total = continued_margin_agreement(rows)
    with path.open("w") as f:
        f.write("% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n")
        f.write(
            "\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{llcccccc}\n\\hline\n"
        )
        f.write(
            "\\multicolumn{8}{l}{CNOT ensemble ("
            + str(len({r["controller"] for r in rows}))
            + " controllers); ratios to the path-length rule, median [min, max]}"
            " \\\\\n\\hline\n"
            " & & \\multicolumn{2}{c}{one-step radius} & "
            "\\multicolumn{2}{c}{evaluations} & \\multicolumn{2}{c}{wall time} "
            "\\\\\n"
            "case & structure & sens.-aware & KLR & sens.-aware & KLR & "
            "sens.-aware & KLR \\\\\n\\hline\n"
        )
        for case, sfx in (("trace amp.", ""), ("worst case", "_wc")):
            for tag, lab in (("H0", "drift"), ("X1", "$X_1$"), ("X2", "$X_2$")):
                rr = [r for r in rows if r["structure"] == tag]

                def c(k, rr=rr, sfx=sfx):
                    return np.array([float(r[k + sfx]) for r in rr])

                f.write(
                    f"{case} & {lab} & "
                    f"{spread(c('r_chord') / c('r_path'), ratio=True)} & "
                    f"{spread(c('r_klr') / c('r_path'), ratio=True)} & "
                    f"{spread(c('n_chord') / c('n_path'), ratio=True)} & "
                    f"{spread(c('n_klr') / c('n_path'), ratio=True)} & "
                    f"{spread(c('t_chord') / c('t_path'), ratio=True)} & "
                    f"{spread(c('t_klr') / c('t_path'), ratio=True)} \\\\\n"
                )
        f.write(
            "\\hline\n\\multicolumn{8}{l}{the continued margins agree with the "
            f"path rule's on {same} of {total} ray--rule pairs (relative difference "
            "below $10^{-6}$);}\\\\\n"
            "\\multicolumn{8}{l}{wall times are machine-specific (concurrent "
            "jobs, floating point).}\\\\\n\\hline\n\\end{tabular}\n"
        )
    print(f"wrote {path.name}")


def scaling_evidence_table(res, path):
    """Cost of the Pauli-coefficient Gram and separable gauges against dense.

    Counted operations and stored numbers (machine independent)
    for the chain family. Dense sizes and leading-order counts.
    Agreement with dense computation where it ran. Wall-time
    scaling only in the footer.
    """
    ev = read(res / "scaling-evidence-python/scaling_evidence.csv")
    fits = read(res / "scaling-evidence-python/scaling_fits.csv")
    keep = {2, 4, 6, 8, 9, 10, 12, 16, 20, 32, 50}
    rows = [r for r in ev if r["family"] == "chain" and int(r["n"]) in keep]

    def num(x):
        return fmt(float(x), 2) if float(x) >= 1e5 else f"{float(x):.0f}"

    def fit(family, q, key):
        r = [r for r in fits if r["family"] == family and r["quantity"] == q][0]
        return float(r[key])

    with path.open("w") as f:
        f.write("% Auto-generated by scripts/gen_paper_xqrm_tables.py -- do not edit\n")
        f.write("\\begin{tabular}{rrrrrrrc}\n\\hline\n")
        f.write(
            "\\multicolumn{8}{l}{chain family, $\\tau=4$ intervals; Pauli route "
            "(left) against dense matrices (right)} \\\\\n\\hline\n"
            "$n$ & $p$ & lookups & products & stored & \\shortstack{dense\\\\ entries} & "
            "\\shortstack{dense ops\\\\ (half-spread)} & \\shortstack{agrees\\\\ with dense} "
            "\\\\\n\\hline\n"
        )
        for r in rows:
            if r["gram_relerr"] not in ("", "nan"):
                e = float(r["gram_relerr"])
                ok = "exact" if e == 0 else f"{e:.0e}"
            elif r["dense_hs"] == "1":
                ok = "half-spreads"
            else:
                ok = "--"
            f.write(
                f"{r['n']} & {r['p']} & {num(r['lookups'])} & {num(r['products'])} & "
                f"{num(r['stored_pauli'])} & {num(r['dense_entries'])} & "
                f"{num(r['ops_hs_dense'])} & {ok} \\\\\n"
            )
        f.write(
            "\\hline\n\\multicolumn{8}{l}{fitted exponents in $n$ ($n=8$--$50$): "
            f"lookups {fit('chain', 'lookups', 'exponent'):.2f} "
            f"(leakage family {fit('leakage', 'lookups', 'exponent'):.2f}), products "
            f"{fit('chain', 'products', 'exponent'):.2f} "
            f"({fit('leakage', 'products', 'exponent'):.2f});}}\\\\\n"
            "\\multicolumn{8}{l}{dense wall time grows as $2^{cn}$ with $c$ between "
            f"{min(fit(fa, q, 't_exponent') for fa in ('chain', 'leakage') for q in ('t_joint_dense_med', 't_hs_dense_med', 't_gram_dense_med', 't_chord_med')):.1f} "
            f"and {max(fit(fa, q, 't_exponent') for fa in ('chain', 'leakage') for q in ('t_joint_dense_med', 't_hs_dense_med', 't_gram_dense_med', 't_chord_med')):.1f}"
            " (machine-specific); gauge cost given the budget.}\\\\\n"
            "\\hline\n\\end{tabular}\n"
        )
    print(f"wrote {path.name}")


if __name__ == "__main__":
    main()

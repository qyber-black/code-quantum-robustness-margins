#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the figures of the xQRM paper from the driver results.

Writes results/paper-xqrm/figures/*.pdf, or --out DIR/figures, and
`make sync-xQRM` copies them:

  fig_margins       per controller: r_0, r_FS, M, M^K and M^K_tv
                    (H_1), brackets [r_FS, m_adv] for probed
                    controllers (multiparam_0.999_angular,
                    kosut_comparison_0.999_angular[_tv], fs_validity,
                    tv_bracket).
  fig_directions    free angular and cross-polytope radii against
                    M(d) and its upper bracket, one controller
                    (multiparam_0.999_angular).
  fig_single_qubit  analytic pi-pulse fidelity curves with every
                    certificate (single_qubit_0.999).
  fig_ratios        M/M^K and r_FS/M^K_tv (over the upper end of
                    M^K_tv, median over its lower end) on 3-qubit,
                    CNOT and 4-qubit ensembles (multiparam angular,
                    kosut_comparison, fs_validity, cnot_margins,
                    scaling4q_margins, klr_tv_upper_*).
  fig_open          open-system one-step and iterated margins against
                    reference crossings (open_margins, open_amp).
  fig_slice         resolved safe region and nested certified regions
                    in (mu_1, mu_2) (slice_ctrl<c>_0.999.npz,
                    multiparam angular).
  fig_validity      adversarial minimum fidelity against budget for
                    the violating controller
                    (budget_sweep_ctrl16_H1.csv).
  fig_mixed         mixed coherent-dissipative region in
                    (mu_1, gamma_z) (mixed_ctrl<c>.npz).
  fig_certificate   schematic of certified intervals, the bracket and
                    a witness along one ray of a safe set (no input).
  fig_not_joint     simultaneous steady and fluctuating detuning
  fig_not_pulses    constant and sensitivity-cancelled NOT pulses:
                    fidelity against static offset and sign-switch
                    amplitude, with floating-point propagation marked
                    at the enclosed brackets (tab_not_reversal from
                    gen_not_pulse_comparison; needs python-flint).

Options: --allow-missing skips figures whose inputs are absent.
--controller selects fig_directions, fig_slice and fig_mixed.

Okabe-Ito CVD-safe colours; marker shape also separates series. The
two explanatory figures use their own style (_explanatory_style).

Usage: python3 scripts/gen_paper_xqrm_figures.py [--allow-missing] [--controller N]
                                                [--out DIR]"""

from __future__ import annotations

import argparse
import re
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

# No CreationDate, so the PDFs are byte-reproducible.
PDF_METADATA = {"CreationDate": None}
# ruff: noqa: E402 -- matplotlib.use('Agg') above must execute before
# pyplot is imported, so these cannot shift to the top of the file.
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Ellipse
import numpy as np

from _paper import col, configure, have, read

from _drivers import DEFAULT_FT, WITNESS_CONTROLLER, WITNESS_STRUCTURE

ROOT = Path(__file__).resolve().parents[1]

BLUE, ORANGE, GREEN, PINK, VERMIL = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#D55E00",
)
GRAY = "#6e6e6e"
FT = DEFAULT_FT

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def klr_threeq(res: Path) -> dict:
    """Enclosed, centred KLR margins of the three-qubit ensemble.

    Keyed by (controller, structure). Upper ends KM_hi, KMtv_hi, the
    conservative side for a certificate/KLR ratio. Uncentred QRM
    files are not used for xQRM.
    """
    rows = read(res / "multiparameter-margin-enclosed/kosut_threeq_0.999.csv")
    return {
        (int(r["controller"]), r["structure"]): (float(r["KM_hi"]), float(r["KMtv_hi"]))
        for r in rows
    }


def fig_margins(res: Path, out: Path) -> None:
    mp = read(res / "multiparameter-margin-python/multiparam_0.999_angular.csv")
    klr = klr_threeq(res)
    fsv = read(res / "time-bandwidth-bound-python/fs_validity_0.999.csv")
    tvb = read(res / "multiparameter-margin-python/tv_bracket_0.999.csv")

    err = col(mp, "err")
    order = np.argsort(err)
    r0 = col(mp, "r0_H1")[order]
    M = np.minimum(col(mp, "M_+e1"), col(mp, "M_-e1"))[order]
    ctrl = [int(float(r["controller"])) for r in mp]
    MK = np.array([klr[(c, "H1")][0] for c in ctrl])[order]
    MKtv = np.array([klr[(c, "H1")][1] for c in ctrl])[order]
    rfs = np.full(len(mp), np.nan)
    for r in fsv:
        if r["structure"] == "H1":
            rfs[int(r["controller"]) - 1] = float(r["r_fs"])
    rfs = rfs[order]
    ctrl_ids = col(mp, "controller").astype(int)[order]
    pos_of = {c: x for x, c in enumerate(ctrl_ids)}

    x = np.arange(len(r0))
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    # Adversarial brackets [r_FS, m_adv] on M_tv for the probed controllers.
    first = True
    for r in tvb:
        px = pos_of[int(r["controller"])]
        lo, hi = float(r["r_fs"]), float(r["m_adv"])
        ax.plot(
            [px, px],
            [lo, hi],
            color=GRAY,
            lw=2.4,
            alpha=0.45,
            solid_capstyle="butt",
            zorder=1,
            label=r"bracket on $M_{\mathrm{tv}}$" if first else None,
        )
        first = False
    ax.plot(x, M, "o", ms=2.4, color=BLUE, zorder=3, label=r"$M$ (constant, iterated)")
    ax.plot(
        x,
        MK,
        "s",
        ms=2.4,
        color=GREEN,
        zorder=3,
        label=r"$M^{\mathrm{KLR}}$ (constant)",
    )
    ax.plot(
        x, r0, "^", ms=2.4, color=ORANGE, zorder=3, label=r"$r_0$ (threshold-local)"
    )
    ax.plot(
        x,
        MKtv,
        "D",
        ms=2.2,
        color=PINK,
        zorder=3,
        label=r"$M^{\mathrm{KLR}}_{\mathrm{tv}}$ (trajectory)",
    )
    ax.plot(
        x,
        rfs,
        "v",
        ms=2.4,
        color=VERMIL,
        zorder=3,
        label=r"$r_{\mathrm{FS}}$ (angular)",
    )
    ax.set_yscale("log")
    lo = min(r0.min(), MKtv.min())
    ax.set_ylim(bottom=lo / 7.0)  # room for the legend below the data
    ax.set_xlabel(r"controller (ordered by nominal error $\varepsilon_0$)")
    ax.set_ylabel(r"margin (structure $H_1$)")
    ax.legend(
        loc="lower center",
        ncol=2,
        frameon=False,
        borderpad=0.2,
        handletextpad=0.4,
        labelspacing=0.25,
        columnspacing=0.8,
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_margins.pdf", metadata=PDF_METADATA)
    plt.close(fig)


def fig_directions(res: Path, out: Path, controller: int = 1) -> None:
    mp = read(res / "multiparameter-margin-python/multiparam_0.999_angular.csv")
    row = next(r for r in mp if int(float(r["controller"])) == controller)
    surplus = float(row["fid"]) - FT
    L = np.array([float(row[f"L_H{j}"]) for j in range(3)])

    dir_names = [c[2:] for c in row if c.startswith("M_")]
    rang = np.array([float(row[f"rang_{n}"]) for n in dir_names])

    def unit(name):
        if name[1] == "e":  # +e0 etc.
            d = np.zeros(3)
            d[int(name[2])] = 1.0 if name[0] == "+" else -1.0
            return d
        signs = np.array([1.0 if ch == "p" else -1.0 for ch in name[4:]])
        return signs / np.sqrt(3.0)

    dirs = {n: unit(n) for n in dir_names}
    poly = np.array([surplus / (np.abs(dirs[n]) @ L) for n in dir_names])
    Md = np.array([float(row[f"M_{n}"]) for n in dir_names])
    M_upper = np.array([float(row[f"Mupper_{n}"]) for n in dir_names])

    order = np.argsort(Md)
    labels = [_direction_label(dir_names[i]) for i in order]

    x = np.arange(len(dir_names))
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    ax.vlines(
        x,
        Md[order],
        M_upper[order],
        color=GRAY,
        lw=2.0,
        alpha=0.45,
        label=r"bracket $[M(d), M_{\mathrm{upper}}(d)]$",
    )
    ax.plot(x, Md[order], "o", ms=3.0, color=BLUE, label=r"iterated $M(d)$")
    ax.plot(x, rang[order], "s", ms=2.6, color=GREEN, label="free angular radius")
    ax.plot(x, poly[order], "^", ms=3.0, color=ORANGE, label="cross-polytope radius")
    ax.set_yscale("log")
    ax.set_ylim(top=M_upper.max() * 3.5)  # room for the legend above the data
    ax.set_xticks(x)
    ax.set_xticklabels([f"${lab}$" for lab in labels], rotation=60, fontsize=6)
    ax.set_xlabel("direction $d$ (sorted by $M(d)$)")
    ax.set_ylabel(f"certified radius (controller {controller})")
    ax.legend(
        loc="upper left",
        frameon=False,
        borderpad=0.2,
        handletextpad=0.4,
        labelspacing=0.25,
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_directions.pdf", metadata=PDF_METADATA)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--allow-missing",
        action="store_true",
        help="skip artefacts whose inputs are absent (development only)",
    )
    ap.add_argument("--controller", type=int, default=1)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "paper-xqrm",
        help="artefact root (default results/paper-xqrm; make verify writes under build/)",
    )
    args = ap.parse_args()
    res = ROOT / "results"
    configure(res, args.allow_missing)
    out = args.out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_margins(res, out)
    fig_directions(res, out, args.controller)
    fig_single_qubit(res, out)
    fig_ratios(res, out)
    fig_open(res, out)
    fig_slice(res, out, args.controller)
    fig_validity(res, out)
    fig_mixed(res, out, args.controller)
    fig_certificate(out)
    fig_not_pulses(res, out)
    fig_not_joint(res, out)
    print("wrote the xQRM figures")


def fig_single_qubit(res: Path, out: Path) -> None:
    """Analytic pi-pulse fidelity curves with every certificate.

    Each bar carries its symbol above the axes. Bars that coincide share
    one label, and the hidden one shows as dashes on the other."""
    sq = read(res / "single-qubit-python/single_qubit_0.999.csv")
    OMEGA = np.pi

    def F_amp(d):
        return np.abs(np.cos(0.5 * np.pi * d))

    def F_det(d):
        og = np.sqrt(OMEGA**2 + (2 * d) ** 2)
        return np.abs(np.sin(0.5 * og)) * OMEGA / og

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5), sharey=True)
    for ax, row, F, name in zip(
        axes, sq, (F_amp, F_det), ("amplitude", "detuning"), strict=True
    ):
        # The benchmark uses delta Z/2. Plot the coefficient of Z.
        scale = 0.5 if name == "detuning" else 1.0
        crossing = scale * float(row["delta_star"])
        dmax = 1.35 * crossing
        d = np.linspace(0, dmax, 400)
        ax.plot(d, F(d), color="#333333", lw=1.2)
        ax.annotate(
            r"$F(\delta)$",
            (0.93 * dmax, F(0.93 * dmax)),
            xytext=(-3, -3),
            textcoords="offset points",
            ha="right",
            va="top",
        )
        ax.axhline(0.999, color=GRAY, lw=0.8, ls=":")  # F_T
        marks = [
            ("r0", ORANGE, r"$r_0$"),
            ("KM_tv", PINK, r"$M^{\mathrm{KLR}}_{\mathrm{tv}}$"),
            ("r_fs", VERMIL, r"$r_{\mathrm{FS}}$"),
            ("KM", GREEN, r"$M^{\mathrm{KLR}}$"),
            ("M", BLUE, r"$M$"),
        ]
        # Bars closer than 1e-4 of the axis cannot be told apart.
        groups = []
        for key, color, lab in sorted(marks, key=lambda m: float(row[m[0]])):
            x = scale * float(row[key])
            if groups and x - groups[-1][0] < 1e-4 * dmax:
                groups[-1][1].append((color, lab))
            else:
                groups.append((x, [(color, lab)]))
        # Label positions (axes fraction), moved apart where bars are close.
        gap = 0.115
        pos = [x / dmax for x, _ in groups]
        for _ in range(200):
            for k in range(len(pos) - 1):
                short = gap - (pos[k + 1] - pos[k])
                if short > 0:
                    pos[k] -= short / 2
                    pos[k + 1] += short / 2
        for (x, bars), at in zip(groups, pos, strict=True):
            for k, (color, _) in enumerate(reversed(bars)):
                ax.axvline(x, color=color, lw=1.1, ls="-" if k == 0 else (0, (4, 4)))
            ax.annotate(
                ", ".join(lab for _, lab in bars),
                (x / dmax, 1.0),
                xytext=(at, 1.07),
                xycoords="axes fraction",
                textcoords="axes fraction",
                ha="center",
                va="bottom",
                color=bars[-1][0],
                arrowprops={
                    "arrowstyle": "-",
                    "color": bars[-1][0],
                    "lw": 0.7,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
            )
        ax.plot([crossing], [0.999], "o", ms=4, color="#333333", zorder=5)
        ax.annotate(
            r"$\delta^\ast$",
            (crossing, 0.999),
            xytext=(5, 3),
            textcoords="offset points",
        )
        ax.set_xlabel(rf"$\delta$ ({name})")
        ax.set_xlim(0, dmax)
    axes[0].set_ylim(0.9970, 1.0002)
    axes[0].set_ylabel(r"fidelity $F$")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_single_qubit.pdf", metadata=PDF_METADATA)
    plt.close(fig)


def _direction_label(name: str) -> str:
    """Math label for a probed direction.

    Sign patterns encoded as ``p``/``m`` in the CSV (``diagmpp``) become
    ``d(-,+,+)``; coordinate directions become ``+e_j`` / ``-e_j``.
    """
    if name.startswith("diag"):
        return "d({})".format(",".join("+" if c == "p" else "-" for c in name[4:]))
    return name.replace("+e", "+e_").replace("-e", "-e_")


def fig_ratios(res: Path, out: Path) -> None:
    """Certificate-to-bound ratios over the three ensembles.

    M^KLR_tv is a bracket. Trajectory points divide r_FS by its
    certified upper end (klr_tv_upper_*: floating r_FS of fs_validity
    for three-qubit, enclosed ratios for CNOT and four-qubit): a
    lower bound on the fair ratio. Dashed line: median over the
    lower end, the ratio shown before.
    """
    data = []  # (label, M/MK, rfs/KMtv upper end, drift masks, rfs/KMtv lower end)
    mp_rows = read(res / "multiparameter-margin-python/multiparam_0.999_angular.csv")
    klr = klr_threeq(res)
    klr_up = {
        (int(r["controller"]), r["structure"]): float(r["KMtvup_hi"])
        for r in read(
            res / "multiparameter-margin-enclosed/klr_tv_upper_threeq_0.999.csv"
        )
    }
    ctrl = [int(float(r["controller"])) for r in mp_rows]
    fsv = read(res / "time-bandwidth-bound-python/fs_validity_0.999.csv")
    rfs3 = {}
    for r in fsv:
        rfs3.setdefault(r["structure"], {})[int(r["controller"])] = float(r["r_fs"])
    mk, rk, mkd, rkd, ro = [], [], [], [], []
    for j, tag in enumerate(("H0", "H1", "H2")):
        M = np.minimum(col(mp_rows, f"M_+e{j}"), col(mp_rows, f"M_-e{j}"))
        KM = np.array([klr[(c, tag)][0] for c in ctrl])
        ratio = M / KM
        mk.extend(ratio)
        mkd.extend([tag == "H0"] * len(ratio))
        for c in ctrl:
            if c in rfs3.get(tag, {}):
                rk.append(rfs3[tag][c] / klr_up[(c, tag)])
                ro.append(rfs3[tag][c] / klr[(c, tag)][1])
                rkd.append(tag == "H0")
    data.append(
        (
            "3-qubit",
            np.array(mk),
            np.array(rk),
            np.array(mkd),
            np.array(rkd),
            np.array(ro),
        )
    )
    for csvf, upper, label, tags in (
        (
            "cnot-python/cnot_margins_0.999.csv",
            "cnot-enclosed/klr_tv_upper_cnot_0.999.csv",
            "CNOT",
            ("H0", "X1", "X2"),
        ),
        (
            "scaling-python/scaling4q_margins_0.999.csv",
            "scaling-enclosed/klr_tv_upper_scaling4q_0.999.csv",
            "4-qubit",
            ("H0", "X1", "X2", "X3", "X4"),
        ),
    ):
        p = res / csvf
        if not have(p, out / "fig_ratios.pdf") or not have(
            res / upper, out / "fig_ratios.pdf"
        ):
            continue
        rows = read(p)
        # The enclosed ratios r_FS / M^KLR_tv over its upper and lower end.
        enc = {(int(r["controller"]), r["structure"]): r for r in read(res / upper)}
        ctl = [int(float(r["controller"])) for r in rows]
        mk = np.concatenate([col(rows, f"M_{t}") / col(rows, f"KM_{t}") for t in tags])
        rk = np.array(
            [float(enc[(c, t)]["rfs_over_KMtvup_lo"]) for t in tags for c in ctl]
        )
        ro = np.array(
            [float(enc[(c, t)]["rfs_over_KMtv_lo"]) for t in tags for c in ctl]
            # After certify_klr_upper.py, this copied optimistic ratio is
            # the kosut upper end, rounded up.
        )
        # The drift structure is the first tag; it forms a cluster of its own.
        drift = np.concatenate([np.full(len(rows), t == tags[0]) for t in tags])
        data.append((label, mk, rk, drift, drift, ro))

    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    rng = np.random.default_rng(0)
    medians = []
    for i, (_label, mk, rk, mkd, rkd, ro) in enumerate(data):
        for k, (v, drift, color, lab) in enumerate(
            (
                (mk, mkd, BLUE, r"$M/M^{\mathrm{KLR}}$ (constant)"),
                (
                    rk,
                    rkd,
                    VERMIL,
                    r"$r_{\mathrm{FS}}/M^{\mathrm{KLR}}_{\mathrm{tv}}$ (trajectory, "
                    r"upper end)",
                ),
            )
        ):
            center = i + (k - 0.5) * 0.36
            xs = center + rng.uniform(-0.09, 0.09, v.size)
            # The drift structure is drawn as an open square.
            ax.plot(
                xs[~drift],
                v[~drift],
                "o",
                ms=1.8,
                alpha=0.5,
                color=color,
                label=lab if i == 0 else None,
                zorder=3,
            )
            ax.plot(
                xs[drift],
                v[drift],
                "s",
                ms=2.4,
                mfc="none",
                mew=0.6,
                alpha=0.85,
                color=color,
                zorder=3,
            )
            medians.append((center, float(np.median(v)), color, "-"))
        # The trajectory ratio over the lower end of M^KLR_tv: median only.
        medians.append((i + 0.18, float(np.median(ro)), VERMIL, "--"))
        if i == 0:
            ax.plot(
                [],
                [],
                "--",
                lw=1.0,
                color=VERMIL,
                label=r"median over the lower end of $M^{\mathrm{KLR}}_{\mathrm{tv}}$",
            )
            # A marker convention spanning both colours, so the key stays neutral.
            ax.plot(
                [],
                [],
                "s",
                ms=2.4,
                mfc="none",
                mew=0.6,
                color=GRAY,
                label="drift structure",
            )
    for center, med, color, style in medians:
        ax.plot(
            [center - 0.16, center + 0.16],
            [med, med],
            style,
            color=color,
            lw=2.4 if style == "-" else 1.0,
            zorder=6,
            solid_capstyle="butt",
        )
    ax.axhline(1.0, color=GRAY, lw=0.8, ls=":")
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels([d[0] for d in data])
    ax.set_yscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.9)  # legend headroom
    ax.set_ylabel("ratio to time-bandwidth bound")
    ax.legend(
        loc="upper right",
        frameon=False,
        borderpad=0.2,
        handletextpad=0.4,
        labelspacing=0.25,
        fontsize=6.5,
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_ratios.pdf", metadata=PDF_METADATA)
    plt.close(fig)


def fig_open(res: Path, out: Path) -> None:
    """Open-system one-step and iterated margins against reference crossings."""
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    deph = read(res / "lindblad-margin-python/open_margins_0.999.csv")
    # Iterated: small filled markers. One-step: larger open markers
    # at higher zorder, so a coinciding point reads as a ring.
    ax.plot(
        col(deph, "M_gamma"),
        col(deph, "gamma_star"),
        "o",
        ms=2.4,
        color=BLUE,
        label=r"iterated, dephasing",
        zorder=3,
    )
    ax.plot(
        col(deph, "r0_gamma"),
        col(deph, "gamma_star"),
        "o",
        ms=4.4,
        mfc="none",
        mew=0.8,
        color=BLUE,
        zorder=4,
        label=r"one-step, dephasing",
    )
    amp_csv = res / "lindblad-margin-python/open_amp_0.999.csv"
    if have(amp_csv, out / "fig_open.pdf"):
        amp = read(amp_csv)
        ax.plot(
            col(amp, "M_amp"),
            col(amp, "amp_star"),
            "s",
            ms=2.4,
            color=VERMIL,
            label="iterated, amp. damping",
            zorder=3,
        )
        ax.plot(
            col(amp, "r0_amp"),
            col(amp, "amp_star"),
            "s",
            ms=4.4,
            mfc="none",
            mew=0.8,
            color=VERMIL,
            zorder=4,
            label=r"one-step, amp. damping",
        )
        ax.plot(
            col(amp, "M_diag"),
            col(amp, "g_star_diag"),
            "^",
            ms=2.4,
            color=GREEN,
            label="iterated, joint diagonal",
            zorder=3,
        )
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot(
        [lo, hi],
        [lo, hi],
        color=GRAY,
        lw=0.8,
        ls="--",
        label="exact ($y = x$)",
        zorder=1,
    )
    # Guide line y = 2x: the first-order factor 2 for amplitude damping.
    ax.plot(
        [lo, hi],
        [2.0 * lo, 2.0 * hi],
        color=GRAY,
        lw=0.8,
        ls=(0, (1, 1.5)),
        label=r"factor $2$ ($y = 2x$)",
        zorder=1,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Label every data tick; default log formatter leaves the
    # amplitude-damping cluster near 8e-5 unlabelled.
    ticks = [3e-5, 4e-5, 6e-5, 8e-5]
    ax.set_xticks(ticks)
    ax.set_xticklabels([rf"${t * 1e5:g}\times10^{{-5}}$" for t in ticks])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel(r"certified margin")
    ax.set_ylabel(r"reference threshold crossing")
    ax.legend(
        loc="lower right",
        frameon=False,
        borderpad=0.2,
        handletextpad=0.4,
        labelspacing=0.25,
        fontsize=6.5,
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_open.pdf", metadata=PDF_METADATA)
    plt.close(fig)


def fig_slice(res: Path, out: Path, controller: int = 1) -> None:
    """Numerically resolved safe region against the three nested certified
    free regions in the (mu_1, mu_2) plane."""
    npz_path = res / f"multiparameter-margin-python/slice_ctrl{controller}_0.999.npz"
    if not have(npz_path, out / "fig_slice.pdf"):
        return
    d = np.load(npz_path)
    mu1, mu2, F = d["mu1"], d["mu2"], d["F"]
    L, fid, FT_ = float(d["L"][1]), float(d["fid"]), float(d["FT"])
    L2 = float(d["L"][2])
    surplus = fid - FT_

    mp_rows = read(res / "multiparameter-margin-python/multiparam_0.999_angular.csv")
    row = next(r for r in mp_rows if int(float(r["controller"])) == controller)

    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    # Numerically resolved boundary of the safe region (F = FT contour).
    ax.contourf(
        mu1, mu2, (F.T >= FT_).astype(float), levels=[0.5, 1.5], colors=["#e8f0e8"]
    )
    ax.contour(mu1, mu2, F.T, levels=[FT_], colors="#333333", linewidths=1.2)
    # Nested free regions: the static angular gauge (outermost), joint
    # Frobenius gauge, cross-polytope (innermost).
    if "theta" in d:
        th, rj, ra = d["theta"], d["r_joint"], d["r_angular"]
        ax.fill(ra * np.cos(th), ra * np.sin(th), color=GREEN, alpha=0.20, lw=0)
        ax.plot(
            ra * np.cos(th),
            ra * np.sin(th),
            color=GREEN,
            lw=1.0,
            label="free angular gauge",
        )
        ax.plot(
            rj * np.cos(th),
            rj * np.sin(th),
            color=BLUE,
            lw=1.0,
            ls="--",
            label="free joint gauge",
        )
    # Certified free cross-polytope slice given by L1|m1| + L2|m2| <= surplus.
    a, b = surplus / L, surplus / L2
    ax.fill([a, 0, -a, 0], [0, b, 0, -b], color=ORANGE, alpha=0.35, lw=0)
    ax.plot(
        [a, 0, -a, 0, a], [0, b, 0, -b, 0], color=ORANGE, lw=1.0, label="free polytope"
    )
    # Directional margins in-plane (axes +-e1, +-e2).
    pts = [
        (float(row["M_+e1"]), 0),
        (-float(row["M_-e1"]), 0),
        (0, float(row["M_+e2"])),
        (0, -float(row["M_-e2"])),
    ]
    ax.plot(
        [p[0] for p in pts],
        [p[1] for p in pts],
        "o",
        ms=4,
        color=BLUE,
        label=r"directional $M(d)$",
        zorder=5,
    )
    ax.axhline(0, color=GRAY, lw=0.4)
    ax.axvline(0, color=GRAY, lw=0.4)
    ax.set_xlabel(r"$\mu_1$ (control structure $H_1$)")
    ax.set_ylabel(r"$\mu_2$ (control structure $H_2$)")
    ax.set_aspect("equal")
    ax.legend(
        loc="upper right",
        frameon=False,
        borderpad=0.2,
        handletextpad=0.4,
        labelspacing=0.25,
        fontsize=6.5,
    )
    # Inset: nested free regions, an order of magnitude inside the
    # resolved boundary.
    if "theta" in d:
        r_zoom = 1.25 * float(np.max(d["r_angular"]))
        axi = ax.inset_axes([0.075, 0.065, 0.33, 0.33])
        axi.fill(ra * np.cos(th), ra * np.sin(th), color=GREEN, alpha=0.20, lw=0)
        axi.plot(ra * np.cos(th), ra * np.sin(th), color=GREEN, lw=1.0)
        axi.plot(rj * np.cos(th), rj * np.sin(th), color=BLUE, lw=1.0, ls="--")
        axi.fill([a, 0, -a, 0], [0, b, 0, -b], color=ORANGE, alpha=0.35, lw=0)
        axi.plot([a, 0, -a, 0, a], [0, b, 0, -b, 0], color=ORANGE, lw=1.0)
        axi.set_xlim(-r_zoom, r_zoom)
        axi.set_ylim(-r_zoom, r_zoom)
        axi.set_aspect("equal")
        for axis in (axi.xaxis, axi.yaxis):
            axis.set_major_locator(
                mticker.MaxNLocator(nbins=3, symmetric=True, prune="both")
            )
        axi.tick_params(labelsize=5, length=2, pad=1)
        axi.spines[:].set_visible(True)
        axi.spines[:].set_linewidth(0.6)
        ax.indicate_inset_zoom(axi, edgecolor=GRAY, lw=0.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_slice.pdf", metadata=PDF_METADATA)
    plt.close(fig)


def fig_validity(res: Path, out: Path) -> None:
    """Adversarial min-fidelity against budget for the violating controller."""
    path = (
        res
        / "time-bandwidth-bound-python"
        / f"budget_sweep_ctrl{WITNESS_CONTROLLER}_{WITNESS_STRUCTURE}.csv"
    )
    if not have(path, out / "fig_validity.pdf"):
        return
    lines = path.read_text().splitlines()
    certs = {}
    for tok in lines[-1].lstrip("# ").split():
        if "=" in tok:
            k, v = tok.split("=")
            certs[k] = float(v)
    rows = [
        dict(zip(lines[0].split(","), line.split(","), strict=True))
        for line in lines[1:]
        if not line.startswith("#")
    ]
    m = np.array([float(r["m"]) for r in rows])

    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for q, color, mk in ((1, BLUE, "o"), (4, GREEN, "s"), (16, PINK, "D")):
        F = np.array([float(r[f"Fmin_x{q}"]) for r in rows])
        ax.plot(
            m,
            F,
            mk + "-",
            ms=2.6,
            lw=0.9,
            color=color,
            label=rf"adversary, $\times{q}$ grid",
        )
    ax.axhline(0.999, color="#333333", lw=0.8, ls=":")
    ax.annotate(r"$F_T$", (m[0], 0.99905), fontsize=7)
    for key, color, lab, y, side in (
        ("r0", ORANGE, r"$r_0$", 0.99908, "right"),
        ("KMtv", "#777777", r"$M^{\mathrm{KLR}}_{\mathrm{tv}}$", 0.99868, "left"),
        ("rfs", VERMIL, r"$r_{\mathrm{FS}}$", 0.99902, "right"),
        # Above the curves: at the bottom the refined adversaries cross it.
        ("KM", "#333333", r"$M^{\mathrm{KLR}}$", 0.99998, "left"),
    ):
        ax.axvline(certs[key], color=color, lw=1.0, ls="--")
        if side == "left":
            ax.annotate(
                lab,
                (certs[key] * 0.96, y),
                fontsize=6.5,
                color=color,
                ha="right",
                va="top",
            )
        else:
            ax.annotate(lab, (certs[key] * 1.04, y), fontsize=7, color=color)
    ax.set_ylim(0.99865, 1.00005)
    ax.set_xscale("log")
    ax.set_xticks([5e-4, 1e-3, 2e-3, 5e-3])
    ax.set_xticklabels(
        [
            r"$5\times10^{-4}$",
            r"$10^{-3}$",
            r"$2\times10^{-3}$",
            r"$5\times10^{-3}$",
        ]
    )
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel(r"sup-norm budget $m$")
    ax.set_ylabel(r"minimum fidelity found")
    ax.legend(
        loc="lower left",
        frameon=False,
        borderpad=0.2,
        handletextpad=0.4,
        labelspacing=0.25,
        fontsize=6.5,
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_validity.pdf", metadata=PDF_METADATA)
    plt.close(fig)


def fig_mixed(res: Path, out: Path, controller: int = 1) -> None:
    """Mixed coherent-dissipative region in the (mu_1, gamma_z) plane."""
    path = res / f"lindblad-margin-python/mixed_ctrl{controller}.npz"
    if not have(path, out / "fig_mixed.pdf"):
        return
    d = np.load(path)
    mu, g, F = d["mu"], d["gamma"], d["F"]
    ft_pro = float(d["FT"]) ** 2
    L_mu, L_g, s = float(d["L_mu"]), float(d["L_gamma"]), float(d["surplus"])

    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    ax.contourf(
        mu, g, (F.T >= ft_pro).astype(float), levels=[0.5, 1.5], colors=["#e8f0e8"]
    )
    ax.contour(mu, g, F.T, levels=[ft_pro], colors="#333333", linewidths=1.2)
    # Free mixed simplex L_mu |mu| + L_g gamma <= surplus, with gamma >= 0.
    a, b = s / L_mu, s / L_g
    ax.fill([a, 0, -a], [0, b, 0], color=ORANGE, alpha=0.35, lw=0)
    ax.plot(
        [a, 0, -a, a], [0, b, 0, 0], color=ORANGE, lw=1.0, label="free mixed simplex"
    )
    # Iterated directional margins.
    dmu = np.asarray(d["ray_dmu"], dtype=float)
    dg = np.asarray(d["ray_dgamma"], dtype=float)
    M = np.asarray(d["ray_M"], dtype=float)
    ax.plot(M * dmu, M * dg, "o", ms=4, color=BLUE, zorder=5, label="iterated margins")
    ax.axvline(0, color=GRAY, lw=0.4)
    ax.set_xlabel(r"$\mu_1$ (control structure $H_1$)")
    ax.set_ylabel(r"dephasing rate $\gamma_z$")
    ax.set_ylim(bottom=0)
    ax.legend(
        loc="upper right",
        frameon=False,
        borderpad=0.2,
        handletextpad=0.4,
        labelspacing=0.25,
        fontsize=6.5,
    )
    # Inset: free simplex is invisible at full scale (thin along the
    # coherent direction); zoom near the origin.
    axin = ax.inset_axes([0.06, 0.45, 0.34, 0.5])
    axin.contourf(
        mu, g, (F.T >= ft_pro).astype(float), levels=[0.5, 1.5], colors=["#e8f0e8"]
    )
    axin.fill([a, 0, -a], [0, b, 0], color=ORANGE, alpha=0.5, lw=0)
    axin.plot([a, 0, -a, a], [0, b, 0, 0], color=ORANGE, lw=1.0)
    axin.plot(M * dmu, M * dg, "o", ms=3, color=BLUE, zorder=5)
    axin.set_xlim(-2.5 * a, 2.5 * a)
    axin.set_ylim(0, 1.3 * b)
    axin.tick_params(labelsize=5)
    axin.set_title("origin zoom", fontsize=6)
    axin.spines[:].set_visible(True)
    ax.indicate_inset_zoom(axin, edgecolor=GRAY, lw=0.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_mixed.pdf", metadata=PDF_METADATA)
    plt.close(fig)


# Explanatory figures use Matplotlib defaults with 9 pt text, apart
# from the data-figure style set at the top of this file.
EX_BLUE, EX_RED, EX_INK = "#006699", "#bd4318", "#203344"


@contextmanager
def _explanatory_style():
    """Matplotlib defaults with 9 pt text; restore the module style afterwards."""
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        plt.rcParams.update(
            {"font.size": 9, "axes.labelcolor": EX_INK, "pdf.fonttype": 42}
        )
        yield


def fig_certificate(out: Path) -> None:
    """Two views of a safe set that has a disconnected interval along one ray."""
    with _explanatory_style():
        fig, (plane, ray) = plt.subplots(
            1, 2, figsize=(7.1, 2.55), width_ratios=[1, 1.45], layout="constrained"
        )
        for centre, width, height in [(0.05, 1.02, 1.16), (0.94, 0.28, 0.66)]:
            plane.add_patch(
                Ellipse((centre, 0), width, height, fc="#e0f1ea", ec="#3a7862")
            )
        plane.add_patch(Ellipse((0, 0), 0.54, 0.64, fc="#bfdeef", ec=EX_BLUE))
        plane.plot([0, 1.13], [0, 0], color=EX_INK, lw=1)
        plane.plot(1.13, 0, ">", color=EX_INK, ms=5)
        plane.plot(0, 0, "o", color=EX_INK, ms=4)
        plane.text(0, -0.11, "nominal", ha="center")
        plane.text(0, 0.12, r"$bK$", ha="center", color=EX_BLUE)
        plane.text(0.04, 0.4, "safe set", ha="center", color="#235840")
        plane.text(0.65, 0.06, r"$rd$", ha="center")
        plane.set(
            xlim=(-0.55, 1.2),
            ylim=(-0.67, 0.67),
            xlabel=r"offset $x_1$",
            ylabel=r"offset $x_2$",
            xticks=[],
            yticks=[],
        )
        x = np.linspace(0, 1.04, 500)

        def y(t):
            return 0.53 + 0.33 * np.tanh((0.56 - t) * (0.8 - t) * 60)

        ray.plot(x, y(x), lw=1.6, color=EX_INK)
        ray.axhline(0.53, ls="--", lw=1, color="0.4")
        ray.text(0.18, 0.56, r"threshold $f_T$")
        ray.annotate("", (0.04, y(0)), (0.04, 0.53), arrowprops={"arrowstyle": "<->"})
        ray.text(0.065, 0.68, "budget")
        for i, (start, end) in enumerate([(0, 0.27), (0.19, 0.41), (0.36, 0.51)]):
            ray.plot([start, end], [0.22 + i * 0.065] * 2, "|-", color=EX_BLUE, lw=2)
        ray.text(0.02, 0.085, "certified intervals", color=EX_BLUE)
        ray.axvspan(0.51, 0.68, color="#f6e8d6", zorder=-2)
        ray.plot(0.68, y(0.68), "x", color=EX_RED, ms=7, mew=2)
        ray.text(0.71, 0.18, "witness", color=EX_RED)
        ray.text(0.595, 0.935, "bracket", ha="center")
        ray.text(0.91, 0.64, "safe\nagain", ha="center")
        ray.set(
            xlim=(-0.02, 1.04),
            ylim=(0, 1.04),
            xlabel=r"distance $r$ along the ray",
            ylabel="fidelity",
            xticks=[0, 0.51, 0.68],
            xticklabels=["0", r"$\ell$", "$u$"],
            yticks=[],
        )
        fig.savefig(out / "fig_certificate.pdf", metadata=PDF_METADATA)
        plt.close(fig)


def fig_not_joint(res: Path, out: Path) -> None:
    """Union of the offset-centred and uniform trajectory certificates."""
    from text_claims import NOT_TABLE, not_pulse_brackets

    if not have(res / NOT_TABLE, out / "fig_not_joint.pdf"):
        return
    brackets = not_pulse_brackets(res)
    beta = np.arccos(DEFAULT_FT)
    x = np.linspace(0, np.sqrt(2 * beta), 3001)
    omega = np.hypot(np.pi / 2, x)
    constant = np.arccos(np.clip((np.pi / 2) * np.sin(omega) / omega, 0, 1))
    with _explanatory_style():
        fig, axes = plt.subplots(
            1, 2, figsize=(7.1, 2.65), sharey=True, layout="constrained"
        )
        for key, cost, name, colour, style in (
            ("cancelled", x**2 / 2, "Sensitivity-cancelled", EX_BLUE, "-"),
            ("constant", constant, "Constant", EX_RED, "--"),
        ):
            radius = brackets[key][1][0]
            height = np.maximum(beta - cost, radius - x)
            for ax in axes:
                ax.fill_between(x, 0, np.maximum(height, 0), color=colour, alpha=0.13)
                ax.plot(x, height, style, color=colour, label=name, lw=1.6)
        for ax, limit in zip(axes, (0.31, 0.075), strict=True):
            ax.set(xlim=(0, limit), ylim=(0, 0.075), xlabel=r"Offset bound $a$")
        axes[0].set_ylabel(r"Fluctuation bound $m$")
        axes[0].legend(frameon=False, loc="upper right", fontsize=8)
        axes[0].plot(0.2, 0.02, "o", color=EX_BLUE, ms=5)
        axes[1].plot(0.005, 0.06, "s", color=EX_RED, ms=5)
        fig.savefig(out / "fig_not_joint.pdf", metadata=PDF_METADATA)
        plt.close(fig)


def fig_not_pulses(res: Path, out: Path) -> None:
    """NOT-pulse fidelity curves, marked at the enclosed brackets.

    The curves illustrate a floating-point propagation. Every bracket
    endpoint comes from tab_not_reversal. Each curve must stay on the
    safe side at its lower end and fail at its witness.
    """
    table = res / "paper-xqrm" / "tables" / "tab_not_reversal.tex"
    if not have(table, out / "fig_not_pulses.pdf"):
        return
    # Imported here because only this figure needs python-flint
    # (the verified extra).
    from flint import ctx
    from scipy.integrate import solve_ivp

    from gen_not_pulse_comparison import THRESHOLD, limit_parameters

    def check(condition, message):
        if not condition:
            raise SystemExit(f"ERROR: fig_not_pulses: {message}")

    with ctx.workprec(128):
        a, u0 = map(float, limit_parameters())
    solution = solve_ivp(
        lambda t, v: [v[1], a * np.cos(2 * v[0])],
        [0, 1],
        [0, u0],
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )
    check(
        solution.success and abs(solution.y[0, -1] - np.pi / 2) < 1e-10,
        "the cancelled pulse does not reach pi/2",
    )
    rows = re.findall(r"\[([\d.]+), ([\d.]+)\]", table.read_text())
    check(len(rows) == 4, f"expected 4 brackets in {table.name}, found {len(rows)}")
    brackets = np.array(rows, dtype=float).reshape(2, 2, 2)
    check(
        np.array_equal(brackets[0, 0], brackets[0, 1]),
        "the constant pulse has different static and trajectory brackets",
    )
    threshold = float(THRESHOLD)
    with _explanatory_style():
        fig, (ctrl, static, switch) = plt.subplots(
            1, 3, figsize=(7.15, 2.55), layout="constrained"
        )
        t = np.linspace(0, 1, 401)
        for pulse, colour, style in [(0, EX_BLUE, "-"), (1, EX_RED, "--")]:
            u = (
                (lambda t: solution.sol(t)[1])
                if pulse
                else (lambda t: np.full_like(t, np.pi / 2))
            )
            ctrl.plot(
                t, u(t), style, color=colour, label=["Constant", "Cancelled"][pulse]
            )
            for mode, ax in enumerate([static, switch]):
                safe, witness = brackets[pulse, mode]
                grid = (
                    np.geomspace(0.03, 0.8, 300)
                    if not mode
                    else np.linspace(0, 0.083, 250)
                )
                x = np.r_[grid, safe, witness]

                def propagate(n, x=x, mode=mode, u=u):
                    # First column of exp(-ih(uX+dZ)) times the accumulated
                    # SU(2) matrix.
                    p, q = np.ones_like(x, complex), np.zeros_like(x, complex)
                    for j, drive in enumerate(u((np.arange(n) + 0.5) / n)):
                        d = -x if mode and j >= n // 2 else x
                        w = np.hypot(drive, d)
                        c, s = np.cos(w / n), -1j * np.sinc(w / (n * np.pi)) / n
                        p, q = (
                            (c + s * d) * p + s * drive * q,
                            s * drive * p + (c - s * d) * q,
                        )
                    return abs(q.imag)

                f = propagate(4096)
                check(
                    np.max(abs(f - propagate(2048))) < 1e-7,
                    "the propagation has not converged",
                )
                check(
                    f[-2] >= threshold > f[-1],
                    f"bracket [{safe}, {witness}] does not straddle the threshold",
                )
                ax.plot(grid, f[:-2], style, color=colour)
                if pulse or not mode:
                    ax.plot(safe, f[-2], "o", mfc="white", mec=colour, ms=5)
                    ax.plot(witness, f[-1], "x", color=colour, mew=1.5, ms=6)
        ctrl.set(xlabel="time", ylabel=r"control $u(t)$", xlim=(0, 1), ylim=(-3.6, 6.2))
        ctrl.legend(frameon=False, fontsize=8, loc="lower center")
        static.set(
            xscale="log",
            xlim=(0.03, 0.8),
            xlabel=r"static offset $x$",
            ylabel="amplitude",
        )
        static.set_xticks([0.04, 0.1, 0.3, 0.7], ["0.04", "0.1", "0.3", "0.7"])
        static.minorticks_off()
        switch.set(xlim=(0, 0.083), xlabel=r"sign switch, amplitude $m$")
        switch.set_xticks([0, 0.04, 0.08])
        for ax in (static, switch):
            ax.axhline(threshold, lw=0.9, color="0.4", ls=":", zorder=0)
            ax.set_ylim(0.99745, 1.00015)
            ax.set_yticks([0.998, 0.999, 1])
        switch.tick_params(labelleft=False)
        fig.savefig(out / "fig_not_pulses.pdf", metadata=PDF_METADATA)
        plt.close(fig)


if __name__ == "__main__":
    main()

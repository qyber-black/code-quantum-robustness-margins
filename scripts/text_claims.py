# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Data-dependent claims that the xQRM paper text states in words.

``make sync-xQRM`` regenerates tables, figures and macros, so their
numbers follow the data. A sentence such as "amplitude damping is
the channel on which the worst-case margin loses the most" does
not follow the data: a contradicting rerun would leave the text wrong while every
table updates. Each ``CLAIMS`` entry names such a sentence and
checks it against the results tree. ``check_claims`` raises with
the failing sentences; gen_paper_xqrm_macros.py calls it, so sync
stops instead of publishing a contradiction. Numbers in these
sentences are macros of gen_paper_xqrm_macros.py. Checks here are
about the words (orderings, "all", "below", "most", "close").

When the text changes, change the matching entry: the list is the
contract between prose and data. Run
``python scripts/text_claims.py`` to see every claim and whether it
holds. Each claim lists the results files it reads (``inputs``), so
tests can copy exactly those.
"""

from __future__ import annotations

import ast
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.999


def _rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _floats(rows, key):
    return [float(r[key]) for r in rows]


def _setting(script: str, name: str):
    """Literal module-level constant ``name`` of ``scripts/<script>``."""
    tree = ast.parse((ROOT / "scripts" / script).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {script}")


@dataclass(frozen=True)
class Claim:
    """One sentence of the paper and the check that supports it."""

    where: str
    sentence: str
    check: Callable[[Path], str | None]
    #: Results files (relative to the results root) the check reads.
    inputs: tuple[str, ...] = field(default=())


# Each check returns None when the data supports the sentence, otherwise a
# short reason naming the numbers that contradict it.

CNOT_REPLAY = "cnot-python/verified_cnot_0.999.json"
CNOT_REPLAY_WC = "cnot-python/verified_cnot_wc_0.999.json"


def _reversals(res: Path) -> str | None:
    for name in (CNOT_REPLAY, CNOT_REPLAY_WC):
        cases = json.loads((res / name).read_text())["cases"]
        if not any(c["status"] == "verified" for c in cases):
            return f"{name}: no verified reversal"
    return None


def _unverified_reasons(res: Path) -> str | None:
    allowed = {"static candidate intervals overlap", "no separating enclosures"}
    cases = json.loads((res / CNOT_REPLAY).read_text())["cases"]
    other = {c["reason"] for c in cases if c["status"] != "verified"} - allowed
    if other:
        return f"unverified trace-amplitude cases also fail for {sorted(other)}"
    return None


NEW_METHODS = "new-methods-python/new_methods_0.999.csv"


def _new_methods(res: Path) -> str | None:
    rows = _rows(res / NEW_METHODS)
    same = [abs(float(r["M_chord"]) / float(r["M_path"]) - 1) for r in rows]
    fewer = [float(r["n_chord"]) / float(r["n_path"]) for r in rows]
    larger = [float(r["r_chord"]) / float(r["r_path"]) for r in rows]
    if max(same) > 1e-3:
        return f"continued margins differ by up to {max(same):.2e} (relative)"
    if max(fewer) >= 1:
        return f"evaluation ratio reaches {max(fewer):.3f}"
    if min(larger) <= 1:
        return f"static one-step ratio falls to {min(larger):.4f}"
    box_wc = [float(r["box_chord_wc"]) / float(r["r_path_wc"]) for r in rows]
    if max(box_wc) > 1.25 or median(box_wc) > 1.16:
        return (
            f"worst-case box ratio is not small "
            f"(median {median(box_wc):.3f}, max {max(box_wc):.3f})"
        )
    search = _rows(res / KLR_CONTINUATION)
    wall = []
    for tk, tp in (("t_chord", "t_path"), ("t_chord_wc", "t_path_wc")):
        for s in sorted({r["structure"] for r in search}):
            wall.append(
                median(
                    float(r[tk]) / float(r[tp]) for r in search if r["structure"] == s
                )
            )
    # The range itself is a macro and varies between machines and runs.
    if min(wall) <= 1:
        return f"a sensitivity-aware wall-time median falls to {min(wall):.2f}"
    return None


KLR_CONTINUATION = "new-methods-python/klr_continuation_0.999.csv"


def _search_agree(res: Path) -> str | None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from _paper import continued_margin_agreement

    same, total = continued_margin_agreement(_rows(res / KLR_CONTINUATION))
    if same != total:
        return f"only {same} of {total} ray-rule pairs reach the same continued margin"
    return None


def _search_cost(res: Path) -> str | None:
    """'comparable' evaluation counts: medians within a factor 2 of
    the sensitivity-aware rule. 'much higher' cost per evaluation:
    median per-evaluation time at least 5 times that rule."""
    rows = _rows(res / KLR_CONTINUATION)
    for sfx in ("", "_wc"):
        for s in sorted({r["structure"] for r in rows}):
            rr = [r for r in rows if r["structure"] == s]

            def f(k, rr=rr, sfx=sfx):
                return _floats(rr, k + sfx)

            nk = median(a / b for a, b in zip(f("n_klr"), f("n_path"), strict=True))
            nc = median(a / b for a, b in zip(f("n_chord"), f("n_path"), strict=True))
            if not 0.5 <= nk / nc <= 2.0:
                return f"{s}{sfx}: KLR evaluations {nk:.2f} against {nc:.2f}"
            per = median(
                (tk / k) / (tc / c)
                for tk, k, tc, c in zip(
                    f("t_klr"), f("n_klr"), f("t_chord"), f("n_chord"), strict=True
                )
            )
            if per < 5:
                return f"{s}{sfx}: KLR cost per evaluation only {per:.1f} times"
    return None


NOT_TABLE = "paper-xqrm/tables/tab_not_reversal.tex"


def not_pulse_brackets(res: Path) -> dict[str, list[tuple[float, float]]]:
    """Static and trajectory brackets of tab_not_reversal.tex, as printed."""
    text = (res / NOT_TABLE).read_text()
    out = {}
    for line in text.splitlines():
        found = re.findall(r"\[([0-9.]+),\s*([0-9.]+)\]", line)
        if line.startswith("Constant"):
            out["constant"] = [(float(a), float(b)) for a, b in found]
        elif line.startswith("Sensitivity-cancelled"):
            out["cancelled"] = [(float(a), float(b)) for a, b in found]
    return out


def _not_pulse(res: Path) -> str | None:
    b = not_pulse_brackets(res)
    (cs, ct), (ls, lt) = b["constant"], b["cancelled"]
    if not ls[0] > 9 * cs[1]:
        return f"cancelled static lower end {ls[0]} does not exceed nine times {cs[1]}"
    if not ct[0] > lt[1]:
        return f"constant trajectory lower end {ct[0]} does not exceed {lt[1]}"
    if not (lt[1] - lt[0]) < (ct[1] - ct[0]):
        return "the cancelled trajectory bracket is not the narrower one"
    return None


CHORD_TABLE_WC = "paper-xqrm/tables/tab_chord_comparison_wc.tex"


def _chord_idle(res: Path) -> str | None:
    """The sensitivity-aware radius exceeds the path length and sits within
    2e-4 of the worst-case corollary of Berberich Eq. (59)."""
    rad = {}
    for line in (res / CHORD_TABLE_WC).read_text().splitlines():
        m = re.match(r"(.+?) & \$([0-9.]+)\\le a\\le ([0-9.]+)\$", line)
        if m:
            rad[m.group(1).strip()] = (float(m.group(2)), float(m.group(3)))
    need = (
        "Circuit bound",
        "Worst-case corollary of Eq. (59)",
        "Worst-case path length",
        "Worst-case sensitivity-aware bound",
        "Worst-case exact crossing",
    )
    if any(k not in rad for k in need):
        return f"rows {sorted(rad)} do not include {need}"
    circ, corr, path, sa, exact = (rad[k] for k in need)
    split = rad.get("Split angular circuit bound")
    if split is None or not (
        corr[1] < split[0] and split[0] <= sa[1] and sa[0] <= split[1]
    ):
        return f"split angular bound {split} inconsistent with {corr}, {sa}"
    if not sa[0] > circ[1]:
        return f"sensitivity-aware {sa} not above the circuit bound {circ}"
    rel = sa[0] / corr[1] - 1
    if not 0 < rel < 1e-4:
        return (
            f"sensitivity-aware {sa} relative to the Eq. 59 corollary {corr} "
            f"is {rel:.2e}, not a relative difference below 1e-4"
        )
    if not sa[0] > path[1]:
        return f"sensitivity-aware {sa} not above the path length {path}"
    if not sa[1] < exact[0]:
        return f"certified radius {sa} not below the exact crossing {exact}"
    return None


def _open_worst_case_order(res: Path) -> str | None:
    groups = {}
    for ave, wc, model in (
        (
            "lindblad-margin-enclosed/open_rates_0.999.csv",
            "lindblad-margin-enclosed/open_rates_worst_0.999.csv",
            "three-qubit",
        ),
        (
            "cnot-enclosed/cnot_dephasing_0.999.csv",
            "cnot-enclosed/cnot_dephasing_worst_0.999.csv",
            "CNOT",
        ),
    ):
        a = {
            (r["controller"], r["structure"]): float(r["M_lo"])
            for r in _rows(res / ave)
        }
        for r in _rows(res / wc):
            key = (model, r["structure"])
            groups.setdefault(key, []).append(
                float(r["Mwc_lo"]) / a[(r["controller"], r["structure"])]
            )
    med = {k: median(v) for k, v in groups.items()}
    worst = min(med, key=med.get)
    if worst[1] != "amp_damping":
        return f"largest loss is {worst} (median ratios {med})"
    return None


def _open_all_certified(res: Path) -> str | None:
    for path in (
        "lindblad-margin-enclosed/open_rates_worst_0.999.csv",
        "cnot-enclosed/cnot_dephasing_worst_0.999.csv",
    ):
        for r in _rows(res / path):
            if float(r["Fwcch0_lo"]) <= THRESHOLD**2 or r["Mwc_status"] != "bracketed":
                return f"{path}: controller {r['controller']} {r['structure']}"
    return None


KLR_THREEQ = "multiparameter-margin-enclosed/kosut_threeq_0.999.csv"
#: M^KLR_tv is a bracket. Lower end (KLR_THREEQ etc.): upper bounds
#: on the trajectory measures. Certified upper end: lower bounds
#: (scripts/certify_klr_upper.py). A sentence that the certified
#: radius EXCEEDS the time-bandwidth trajectory radius needs the
#: conservative ratio over the upper end (KLR_WC_CONS, KLR_TV_CONS)
#: above 1. The ratio over the lower end only shows it is not
#: excluded.
KLR_THREEQ_UP = "multiparameter-margin-enclosed/klr_tv_upper_threeq_0.999.csv"
KLR_QUBIT_UP = "single-qubit-enclosed/klr_tv_upper_single_qubit_0.999.csv"
KLR_CNOT_UP = "cnot-enclosed/klr_tv_upper_cnot_0.999.csv"
KLR_FOURQ_UP = "scaling-enclosed/klr_tv_upper_scaling4q_0.999.csv"
KLR_WC_CONS = "rfswc_over_KMtvwcup_lo"
KLR_TV_CONS = "rfs_over_KMtvup_lo"


def _klr_threeq(res: Path) -> str | None:
    """Static continuation still exceeds M^KLR. Trajectory ratios are
    a bracket: against the upper end the three-qubit worst-case
    medians lie below 1; against the lower end they remain above 1.
    The qubit detuning stays below 1 at both ends. The four-qubit
    drift is below 1 against the upper end on every controller."""
    rows = _rows(res / KLR_THREEQ)
    low = min(_floats(rows, "M_over_KM_lo"))
    if low <= 1:
        return f"three-qubit M_over_KM_lo falls to {low:.4f}"
    up = _rows(res / KLR_THREEQ_UP)
    for s in ("H0", "H1", "H2"):
        cons = [float(r[KLR_WC_CONS]) for r in up if r["structure"] == s]
        opt = [float(r["rfswc_over_KMtvwc_lo"]) for r in up if r["structure"] == s]
        if not cons or not opt:
            return f"three-qubit {s} trajectory ratios are missing"
        if not median(cons) < 1:
            return (
                f"three-qubit {s} conservative trajectory median "
                f"{median(cons):.4f} is not below 1"
            )
        if not median(opt) > 1:
            return (
                f"three-qubit {s} optimistic trajectory median "
                f"{median(opt):.4f} is not above 1"
            )
    detuning = [
        float(r[KLR_WC_CONS])
        for r in _rows(res / KLR_QUBIT_UP)
        if r["structure"] == "detuning"
    ]
    if not detuning:
        return "qubit detuning trajectory ratio is missing"
    if not median(detuning) < 1:
        return f"qubit detuning trajectory ratio {median(detuning):.4f} is not below 1"
    fourq = [
        float(r[KLR_WC_CONS])
        for r in _rows(res / KLR_FOURQ_UP)
        if r["structure"] == "H0"
    ]
    if not fourq:
        return "four-qubit drift trajectory ratios are missing"
    if not all(v < 1 for v in fourq):
        return (
            f"four-qubit drift conservative ratios below 1: "
            f"{sum(v < 1 for v in fourq)} of {len(fourq)}"
        )
    return None


#: Enclosed KLR comparisons. rfswc_over_KMtvwc_hi is the upper
#: enclosure of r_FS,wc_lo over the lower end of M^KLR_tv,wc. A value
#: below 1 certifies that KLR's lower end is larger
#: (gen_paper_xqrm_macros.py uses the same test).
KLR_KOSUT = {
    "3-qubit": KLR_THREEQ,
    "CNOT": "cnot-enclosed/kosut_cnot_0.999.csv",
    "4-qubit": "scaling-enclosed/kosut_scaling4q_0.999.csv",
    "1-qubit": "single-qubit-enclosed/kosut_single_qubit_0.999.csv",
}
KLR_UP = {
    "3-qubit": KLR_THREEQ_UP,
    "CNOT": KLR_CNOT_UP,
    "4-qubit": KLR_FOURQ_UP,
    "1-qubit": KLR_QUBIT_UP,
}


def _ctl(r: dict) -> int:
    """Controller of a row; the single-qubit files have one and no column."""
    return int(r.get("controller") or 1)


def _klr_rows(res: Path) -> str | None:
    """Per tab_enclosed row, resolved only if every controller agrees.
    Half-spread radius certifiably larger on exactly the single-qubit
    amplitude row (every conservative ratio, lower enclosure, above
    1). KLR's certified lower end larger on exactly the qubit
    detuning row (every optimistic ratio, upper enclosure, below 1).
    Four-qubit drift is unresolved although KLR is certifiably larger
    on some of its controllers, so it is among the unresolved rows
    the sentence counts."""
    opt_hi = {}
    for model, path in KLR_KOSUT.items():
        for r in _rows(res / path):
            if r.get("rfswc_over_KMtvwc_hi", "") == "":
                return f"{path}: no upper enclosure of rfswc_over_KMtvwc"
            opt_hi[(model, _ctl(r), r["structure"])] = float(r["rfswc_over_KMtvwc_hi"])
    resolved_hs, resolved_klr, opened = [], [], []
    for model, path in KLR_UP.items():
        rows = _rows(res / path)
        for s in sorted({r["structure"] for r in rows}):
            sel = [r for r in rows if r["structure"] == s]
            cons_v = [float(r[KLR_WC_CONS]) for r in sel]
            opt_v = [opt_hi[(model, _ctl(r), s)] for r in sel]
            if all(v > 1 for v in cons_v):
                resolved_hs.append((model, s))
            elif all(v < 1 for v in opt_v):
                resolved_klr.append((model, s))
            else:
                opened.append((model, s))
    if resolved_hs != [("1-qubit", "amplitude")]:
        return f"half-spread certifiably larger on {resolved_hs}, not the amplitude row only"
    if resolved_klr != [("1-qubit", "detuning")]:
        return f"KLR certifiably larger on {resolved_klr}, not the detuning row only"
    if ("4-qubit", "H0") not in opened:
        return "the four-qubit drift row is resolved, not unresolved"
    below = [
        v for (model, _c, s), v in opt_hi.items() if model == "4-qubit" and s == "H0"
    ]
    n_below = sum(v < 1 for v in below)
    if n_below == 0:
        return "KLR is certifiably larger on no four-qubit drift controller"
    return None


CIRCUIT = (
    "circuit-bound-enclosed/circuit_threeq_0.999.csv",
    "circuit-bound-enclosed/circuit_cnot_0.999.csv",
    "circuit-bound-enclosed/circuit_scaling4q_0.999.csv",
)


def _circuit_col(res: Path, column: str):
    out = []
    for path in CIRCUIT:
        rows = _rows(res / path)
        for s in sorted({r["structure"] for r in rows}):
            v = [float(r[column]) for r in rows if r["structure"] == s and r[column]]
            if v:
                out.append((path, s, v))
    return out


def _circuit_wc_coincide(res: Path) -> str | None:
    """Worst-case one-step sensitivity-aware radius and split angular bound
    coincide to a few per cent on every surveyed ensemble."""
    groups = _circuit_col(res, "rchordwc_over_MBswc")
    if not groups:
        return "no worst-case circuit-bound ratios"
    vals = [x for _p, _s, v in groups for x in v]
    lo, hi = min(vals), max(vals)
    if lo < 0.95 or hi > 1.02:
        return f"worst-case sensitivity-aware ratios run from {lo:.4f} to {hi:.4f}"
    box = [x for _p, _s, v in _circuit_col(res, "boxchordwc_over_MBtvwc") for x in v]
    if not box:
        return "no worst-case box circuit-bound ratios"
    blo, bhi = min(box), max(box)
    if blo < 0.99 or bhi > 1.03:
        return (
            f"worst-case box sensitivity-aware ratios run from {blo:.4f} to {bhi:.4f}"
        )
    return None


def _circuit_survey(res: Path) -> str | None:
    """Supplement sentences (i)-(iv) on the enclosed circuit-bound table."""
    wc = [x for _p, _s, v in _circuit_col(res, "rchordwc_over_MBswc") for x in v]
    if min(wc) < 0.95 or max(wc) > 1.02:
        return "worst-case static ratios leave the few-per-cent band"
    box = _circuit_col(res, "boxchordwc_over_MBtvwc")
    if not box:
        return "no worst-case box circuit-bound ratios"
    # The text quotes the medians by macro. This band is "similar radii",
    # the same few per cent that _circuit_wc_coincide allows each value.
    # The four-qubit worst-case box, enclosed after dyadic rounding in
    # certify_circuit_bound.py, puts the largest median just above 1.02.
    box_meds = [median(v) for _p, _s, v in box]
    if min(box_meds) < 1.00 or max(box_meds) > 1.03:
        return (
            "worst-case box medians "
            f"{min(box_meds):.4f}-{max(box_meds):.4f} are not 1.00-1.03"
        )
    avg_sa = [median(v) for _p, _s, v in _circuit_col(res, "rchord_over_MBs")]
    avg_box = [median(v) for _p, _s, v in _circuit_col(res, "boxchord_over_MBtv")]
    if min(avg_sa) <= 1 or min(avg_box) <= 1:
        return "an average-case circuit-bound median is not above 1"
    if max(avg_box) <= max(avg_sa):
        return "the average-case box factors do not exceed the static ones"
    # "grow with the dimension": every median on a larger ensemble exceeds
    # every median on a smaller one, for both average-case ratios.
    size = {"cnot": 2, "threeq": 3, "scaling4q": 4}
    for column in ("rchord_over_MBs", "boxchord_over_MBtv"):
        by = {}
        for path, _s, v in _circuit_col(res, column):
            ens = next(k for k in size if k in path)
            by.setdefault(ens, []).append(median(v))
        ordered = sorted(by, key=size.get)
        for smaller, larger in zip(ordered, ordered[1:], strict=False):
            if min(by[larger]) <= max(by[smaller]):
                return (
                    f"{column}: {larger} median {min(by[larger]):.4f} does not "
                    f"exceed every {smaller} median (max {max(by[smaller]):.4f})"
                )
    cnot = [
        median(v) for p, _s, v in _circuit_col(res, "rfswc_over_MBtvwc") if "cnot" in p
    ]
    if not cnot or max(cnot) >= 1:
        return "a CNOT worst-case path-length median is not below 1"
    fourq = [
        median(v)
        for p, s, v in _circuit_col(res, "rfswc_over_MBtvwc")
        if "scaling4q" in p and s == "H0"
    ]
    if not fourq or fourq[0] >= 1:
        return "the four-qubit drift path-length median is not below 1"
    m_meds = [median(v) for _p, _s, v in _circuit_col(res, "M_over_MBs")]
    mwc = [median(v) for _p, _s, v in _circuit_col(res, "Mwc_over_MBswc")]
    if min(m_meds) <= 1 or min(mwc) <= 1:
        return "a continued-margin circuit-bound median is not above 1"
    return None


TRAJ_WITNESS = "adversarial-witnesses-enclosed/trajectory_witnesses_0.999.csv"
TRAJ_SURVEY = {
    "threeq": (
        "multiparameter-margin-enclosed/rays_0.999.csv",
        "ray",
        {"e0": "H0", "e1": "H1", "e2": "H2"},
    ),
    "cnot": ("cnot-enclosed/cnot_margins_0.999.csv", "structure", None),
    "fourq": ("scaling-enclosed/scaling4q_margins_0.999.csv", "structure", None),
}


def _traj_gap_grows(res: Path) -> str | None:
    """Every four-qubit structure median of witness/radius exceeds every CNOT
    one, in both fidelity conventions."""
    wit = {
        (r["ensemble"], r["structure"], int(r["controller"]), r["case"]): r
        for r in _rows(res / TRAJ_WITNESS)
    }
    meds = {"cnot": {"avg": [], "wc": []}, "fourq": {"avg": [], "wc": []}}
    for ens, (path, key, names) in TRAJ_SURVEY.items():
        if ens not in meds:
            continue
        survey = {}
        for r in _rows(res / path):
            s = r[key] if names is None else names.get(r[key])
            if s is not None:
                survey[(s, int(r["controller"]))] = r
        structures = sorted({s for s, _c in survey})
        for s in structures:
            for case, lo_col in (("avg", "rfs_lo"), ("wc", "rfswc_lo")):
                ratios = []
                for (t, c), sv in survey.items():
                    if t != s:
                        continue
                    w = wit.get((ens, s, c, case))
                    if w is None or not sv.get(lo_col):
                        return f"missing witness or radius for {ens} {s} {c} {case}"
                    ratios.append(float(w["amp_hi"]) / float(sv[lo_col]))
                if not ratios:
                    return f"no {ens} {s} {case} trajectory-gap ratios"
                meds[ens][case].append(median(ratios))
    for case in ("avg", "wc"):
        if min(meds["fourq"][case]) <= max(meds["cnot"][case]):
            return (
                f"{case}: four-qubit gap median {min(meds['fourq'][case]):.4f} "
                f"does not exceed every CNOT median "
                f"(max {max(meds['cnot'][case]):.4f})"
            )
    return None


VALIDITY = "time-bandwidth-bound-python/validity_0.999.csv"


def _validity_grid(res: Path) -> str | None:
    viol = [r for r in _rows(res / VALIDITY) if r["violated"] == "1"]
    if len(viol) != 1:
        return f"{len(viol)} constant-class violations, not one"
    f = float(viol[0]["Fmin_m1_grid"])
    if not f < THRESHOLD:
        return f"the violation needs a refined grid (control grid min F {f})"
    return None


AUDIT = "bracket-audit-python/brackets_0.999.csv"


def _audit_unresolved(res: Path) -> str | None:
    banded = [r for r in _rows(res / AUDIT) if float(r["band"]) > 0]
    if not banded:
        return "no run with a positive evaluation band"
    bad = [r for r in banded if r["reason"] != "unresolved"]
    if bad:
        return f"{len(bad)} of {len(banded)} banded runs are {bad[0]['reason']}"
    return None


RAYS = "algorithm-tests-python/rays_0.999.csv"


def _noisy_band(res: Path) -> str | None:
    ry = {r["case"]: r for r in _rows(res / RAYS)}
    noisy = [k for k in ry if k.startswith("noisy_band")]
    zero = [k for k in noisy if float(k[len("noisy_band") :]) == 0]
    banded = [k for k in noisy if float(k[len("noisy_band") :]) > 0]
    if len(zero) != 1 or len(banded) != 1:
        return f"noisy cases {noisy}"
    z, b = ry[zero[0]], ry[banded[0]]
    if not float(z["M"]) > float(z["first_unsafe"]):
        return "with zero band the prefix does not pass the first crossing"
    if not float(b["M"]) <= float(b["first_unsafe"]):
        return "with the band the prefix still passes the first crossing"
    if not int(b["n_unresolved"]) > 0:
        return "the band leaves no probe unresolved"
    return None


DURATION = "cnot-python/duration_sweep_0.999.csv"


def _duration_sweep(res: Path) -> str | None:
    rows = _rows(res / DURATION)
    tfs = sorted({float(r["tf"]) for r in rows})

    def med(key, tf):
        return median(float(r[key]) for r in rows if float(r["tf"]) == tf)

    rfs = [med("rfs", t) for t in tfs]
    mm = [med("M", t) for t in tfs]
    if any(b >= a for a, b in zip(rfs, rfs[1:], strict=False)):
        return f"median r_FS does not fall with the gate time: {rfs}"
    if not mm[-1] / mm[0] > rfs[-1] / rfs[0]:
        return f"M falls by {mm[-1] / mm[0]:.3f}, r_FS by {rfs[-1] / rfs[0]:.3f}"
    shortest = min(_setting("run_duration_sweep.py", "DURATIONS"))
    if shortest in tfs:
        return f"the shortest attempted duration {shortest} has eligible controllers"
    return None


COHORT = "lindblad-margin-python/open_threshold_cohort.csv"


def _threshold_cohort(res: Path) -> str | None:
    for r in _rows(res / COHORT):
        if r["n_eligible"] != r["n_controllers"]:
            return f"{r['channel']} at {r['FT']}: {r['n_eligible']} of {r['n_controllers']}"
    return None


TFIM = "state-examples-enclosed/tfim_preparation_0.999.csv"
TFIM_FLOAT = "state-examples-python/tfim_preparation_0.999.csv"


def _tfim_below_margins(res: Path) -> str | None:
    for r in _rows(res / TFIM):
        m = min(float(r["M_minus_lo"]), float(r["M_plus_lo"]))
        for key in ("r_one_step_hi", "r_integrated_hi"):
            if float(r[key]) >= m:
                return f"L={r['L']}, h0={r['h0']}: {key} {r[key]} >= margin {m}"
    return None


def _tfim_chain_close(res: Path) -> str | None:
    """The chain bound is at least the exact angle and exceeds it by 0% at
    L=2, about 11-12% at L=3, and 24-30% at L=4."""
    bands = {2: (0.0, 0.005), 3: (0.10, 0.13), 4: (0.23, 0.31)}
    for r in _rows(res / TFIM_FLOAT):
        chain = float(r["chain_bound_at_r_integrated"])
        exact = float(r["angle_exact_at_r_integrated"])
        if chain < exact * (1 - 1e-9):
            return f"L={r['L']}, h0={r['h0']}: chain {chain} below exact {exact}"
        excess = chain / exact - 1
        lo, hi = bands[int(r["L"])]
        if not lo <= excess <= hi:
            return (
                f"L={r['L']}, h0={r['h0']}: chain excess {100 * excess:.1f}% "
                f"outside [{100 * lo:.0f}%, {100 * hi:.0f}%]"
            )
    return None


def _tfim_sector_spread(res: Path) -> str | None:
    for r in _rows(res / TFIM):
        n, h0 = int(r["L"]), float(r["h0"])
        s = h0 * n if n % 2 == 0 else (2 * h0 if n == 3 else None)
        if s is None:
            return f"L={n}: no stated half-spread"
        lo, hi = float(r["s_lo"]), float(r["s_hi"])
        if not (lo <= s * (1 + 1e-12) and s <= hi * (1 + 1e-12)):
            return f"L={n}, h0={h0}: s in [{r['s_lo']}, {r['s_hi']}], not {s}"
    return None


def _tfim_global_smaller(res: Path) -> str | None:
    """'radii smaller by factors from ... to ...': the radii scale
    with the gap, so the sector gap must exceed the global gap on
    every instance (certified ends). The range itself is the pair of
    macros xqStateTfimGlobalGapRatioMin/Max."""
    for r in _rows(res / TFIM):
        ratio = float(r["gap_lo"]) / float(r["gap_global_hi"])
        if not ratio > 1:
            return f"L={r['L']}, h0={r['h0']}: sector/global gap ratio {ratio:.3g} <= 1"
    return None


NOMINAL = (
    "multiparameter-margin-python/multiparam_0.999_angular.csv",
    "cnot-python/cnot_margins_0.999.csv",
    "scaling-python/scaling4q_margins_0.999.csv",
)


def _nominal_errors(res: Path) -> str | None:
    cap = _setting("_drivers.py", "DEFAULT_MAX_ERROR")
    for path in NOMINAL:
        worst = max(_floats(_rows(res / path), "err"))
        if worst > cap:
            return f"{path}: nominal error {worst:.3e} above {cap:g}"
    return None


COHORT_TABLES = (
    "multiparameter-margin-python/joint_gauge_0.999.csv",
    "lindblad-margin-python/open_margins_0.999.csv",
    "lindblad-margin-python/open_amp_0.999.csv",
)


def _cohort_sizes(res: Path) -> str | None:
    n = len({r["controller"] for r in _rows(res / NOMINAL[0])})
    for path in COHORT_TABLES:
        k = len({r["controller"] for r in _rows(res / path)})
        if k != n:
            return f"{path}: {k} controllers, not {n}"
    return None


HIGHPREC = "cnot-python/witness_highprec_0.999.json"


def _highprec(res: Path) -> str | None:
    d = json.loads((res / HIGHPREC).read_text())
    for c in d["cnot"]:
        if not (c["below_threshold"] and c["within_enclosure"]):
            return f"CNOT witness seed {c['seed']} {c['channel']} disagrees"
    for w in d["not_pulse"]["witnesses"]:
        if not w["below_threshold"]:
            return f"NOT-pulse witness {w['pulse']} {w['detuning']} disagrees"
    return None


CLAIMS = [
    Claim(
        "main, abstract",
        "enclosed CNOT calculations show that controller rankings can reverse "
        "between static and trajectory uncertainty",
        _reversals,
        (CNOT_REPLAY, CNOT_REPLAY_WC),
    ),
    Claim(
        "main, abstract and Noncommuting conditional errors",
        "the conditional idle combines the first-order terms before the norm, "
        "and the resulting radius differs from the worst-case corollary of "
        "Berberich Eq. 59 by a relative [ChordIdleRel]",
        _chord_idle,
        (CHORD_TABLE_WC,),
    ),
    Claim(
        "main, Introduction; supplement S2; tab:search caption",
        "every rule, including the time-bandwidth bound re-applied at successive "
        "centres, reaches the same continued margin on 600 of 600 CNOT ray-rule pairs",
        _search_agree,
        (KLR_CONTINUATION,),
    ),
    Claim(
        "supplement, Comparison with finite-time bounds",
        "KLR re-applied at successive centres [...] with evaluation counts "
        "comparable to the sensitivity-aware rule and a much higher cost per "
        "evaluation",
        _search_cost,
        (KLR_CONTINUATION,),
    ),
    Claim(
        "main, Discussion",
        "A row is resolved only if every controller agrees. The half-spread "
        "radius is certifiably larger on [RowsHs] row, the single-qubit amplitude "
        "row. KLR's certified lower end is larger on [RowsKlr] row, the qubit "
        "detuning. On the four-qubit drift row it is larger on [FourqDriftOptBelow] "
        "of [FourqDriftNum] controllers, so that row is unresolved. In all, "
        "[RowsOpen] rows are unresolved, including this one.",
        _klr_rows,
        (*KLR_UP.values(), *KLR_KOSUT.values()),
    ),
    Claim(
        "main, Introduction and Contributions",
        "in the worst case the one-step sensitivity-aware radius and its box "
        "form agree to a few per cent with the split angular comparison on "
        "all surveyed ensembles",
        _circuit_wc_coincide,
        CIRCUIT,
    ),
    Claim(
        "main, Discussion",
        "the gap grows from the CNOT ensemble to four qubits",
        _traj_gap_grows,
        (
            TRAJ_WITNESS,
            *(path for path, _k, _n in TRAJ_SURVEY.values()),
        ),
    ),
    Claim(
        "supplement, Comparison with finite-time bounds",
        "worst case, the one-step sensitivity-aware radius and the corollary "
        "coincide; the average-case factors come from the normalised Frobenius "
        "against the spectral norm and grow with the dimension; the path length "
        "charges motion that is later undone on CNOT and four-qubit drift; "
        "M/M^B records how far the one-step bound sits below the continued margin",
        _circuit_survey,
        CIRCUIT,
    ),
    Claim(
        "Supplement, CNOT search cost",
        "The sensitivity-aware rule needs fewer evaluations than the path rule "
        "but takes [SearchWallMin]-[SearchWallMax] times as long in median wall "
        "time on the machine used. The static one-step radius exceeds the path "
        "radius. The worst-case box gain is small.",
        _new_methods,
        (NEW_METHODS, KLR_CONTINUATION),
    ),
    Claim(
        "main, Sensitivity-cancelled NOT pulse",
        "The sensitivity-cancelled pulse tolerates more static detuning. The "
        "constant pulse tolerates more trajectory detuning. [...] The trajectory "
        "bracket of the cancelled pulse has width 0.0024, against 0.0031 for the "
        "constant pulse.",
        _not_pulse,
        (NOT_TABLE,),
    ),
    Claim(
        "main, Paired CNOT controllers",
        "Cases that remain unverified have either overlapping static candidate "
        "intervals or no separating enclosures.",
        _unverified_reasons,
        (CNOT_REPLAY,),
    ),
    Claim(
        "main, Scope and limitations",
        "Amplitude damping is the channel on which the worst-case margin loses the most.",
        _open_worst_case_order,
        (
            "lindblad-margin-enclosed/open_rates_0.999.csv",
            "lindblad-margin-enclosed/open_rates_worst_0.999.csv",
            "cnot-enclosed/cnot_dephasing_0.999.csv",
            "cnot-enclosed/cnot_dephasing_worst_0.999.csv",
        ),
    ),
    Claim(
        "main, Lindblad gauges (and the open-system review notes)",
        "every surveyed controller passes the nominal worst-case channel threshold "
        "and receives a bracketed worst-case rate margin",
        _open_all_certified,
        (
            "lindblad-margin-enclosed/open_rates_worst_0.999.csv",
            "cnot-enclosed/cnot_dephasing_worst_0.999.csv",
        ),
    ),
    Claim(
        "main, Code and data availability; supplement, Enclosed comparisons",
        "An independent 50-digit recomputation with mpmath agrees with the six "
        "enclosed average-case CNOT reversal witnesses and three NOT-pulse witnesses",
        _highprec,
        (HIGHPREC,),
    ),
    Claim(
        "supplement, Comparison with finite-time bounds",
        "On the tested three-qubit controllers, the static continuation estimates "
        "exceed M^KLR. Against the upper end of the trajectory bracket, the "
        "three-qubit worst-case trajectory ratios have medians [ThreeqConsMin]-"
        "[ThreeqConsMax]. Against the lower end they remain above 1. The qubit "
        "detuning ratio is [QubitDetuning] and the four-qubit drift ratio is "
        "[FourqDriftCons] against the upper end, with [FourqDriftConsBelow] of "
        "[FourqDriftNum] controllers below 1.",
        _klr_threeq,
        (KLR_THREEQ, KLR_THREEQ_UP, KLR_QUBIT_UP, KLR_FOURQ_UP),
    ),
    Claim(
        "supplement, Comparison with finite-time bounds; fig:validity caption",
        "The example in Fig. validity violates the threshold below the "
        "constant-class margin on the control grid.",
        _validity_grid,
        (VALIDITY,),
    ),
    Claim(
        "supplement, Floating-point benchmarks",
        "Synthesised pulses are admitted at nominal error at most 10^-4",
        _nominal_errors,
        NOMINAL,
    ),
    Claim(
        "supplement, Joint errors and directional continuation",
        "With evaluation band [...], all angular runs and all scalar runs in "
        "Table audit end unresolved",
        _audit_unresolved,
        (AUDIT,),
    ),
    Claim(
        "supplement, Joint errors and directional continuation",
        "with zero band [...] noise lets the prefix pass the true crossing [...]. "
        "The band restores soundness at the cost of unresolved probes.",
        _noisy_band,
        (RAYS,),
    ),
    Claim(
        "supplement, Transfer, scaling, and pulse duration",
        "The one-step trajectory radius falls as the gate time grows [...]. The "
        "continued static margin falls by less over this sweep. The shortest "
        "duration that was attempted produced no eligible synthesis",
        _duration_sweep,
        (DURATION,),
    ),
    Claim(
        "supplement, Dissipation and state preparation",
        "Decreasing the allowed surplus can exclude an imperfect nominal gate, but "
        "that exclusion does not occur in this fixed cohort.",
        _threshold_cohort,
        (COHORT,),
    ),
    Claim(
        "supplement, captions of tab:multiparam, tab:gauge, tab:open, tab:amp",
        "Entries are for a fixed set of 61 controllers (the three-qubit ensemble)",
        _cohort_sizes,
        (NOMINAL[0],) + COHORT_TABLES,
    ),
    Claim(
        "supplement, state preparation (TFIM)",
        "the certified one-step and integrated preparation radii stay below the "
        "continued margins M_+- on every instance",
        _tfim_below_margins,
        (TFIM,),
    ),
    Claim(
        "main, State-target counterparts; supplement, TFIM",
        "The chain evaluated at r_1^int exceeds the exact preparation angle by "
        "0% at L=2, about 11-12% at L=3, and 24-30% at L=4, and is not tabulated.",
        _tfim_chain_close,
        (TFIM_FLOAT,),
    ),
    Claim(
        "supplement, TFIM",
        "The half-spread s is that of h_0 sum X in the even sector: h_0 L for even "
        "L, and 2h_0 for L=3.",
        _tfim_sector_spread,
        (TFIM,),
    ),
    Claim(
        "supplement, TFIM",
        "The global gap, which is the parity splitting for h_0<1, would give radii "
        "smaller by factors from [GlobalGapRatioMin] to [GlobalGapRatioMax] on these "
        "instances.",
        _tfim_global_smaller,
        (TFIM,),
    ),
]


def check_claims(res: Path = ROOT / "results") -> list[tuple[Claim, str | None]]:
    """Evaluate every claim; return (claim, reason or None) pairs."""
    return [(c, c.check(res)) for c in CLAIMS]


def claim_inputs() -> list[str]:
    """Every results file the claims read, relative to the results root."""
    return sorted({p for c in CLAIMS for p in c.inputs})


def require_claims(res: Path = ROOT / "results") -> int:
    """Raise SystemExit naming every sentence the data no longer supports."""
    failed = [(c, why) for c, why in check_claims(res) if why is not None]
    if failed:
        lines = ["ERROR: the data contradict sentences of the paper text:"]
        for c, why in failed:
            lines.append(f"  [{c.where}] {c.sentence}\n    -> {why}")
        lines.append(
            "Change the text and the matching entry in scripts/text_claims.py."
        )
        raise SystemExit("\n".join(lines))
    return len(CLAIMS)


if __name__ == "__main__":
    ok = True
    for c, why in check_claims():
        ok &= why is None
        print(f"{'ok  ' if why is None else 'FAIL'} [{c.where}] {c.sentence}")
        if why is not None:
            print(f"     -> {why}")
    sys.exit(0 if ok else 1)

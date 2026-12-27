#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare an engine's adversarial trajectory witnesses with Python's.

Reads results/adversarial-witnesses-<engine>/trajectory_witnesses_<FT>.csv
and .json (run_adversarial_witnesses.m) and the Python reference.
The search is deterministic, so the decisions must match: text and counts
(found, start, levels) equal; evaluations to 2% (backtracking may
tie to rounding in a descent that finds nothing). Values (F0, m_adv,
F_adv, m_ray, m_const) to --rtol. Waveform entries to 1e-6 of the
sup norm. Worst-case states are not compared entrywise: each sums
two Schur vectors with engine-dependent phases; F_adv is their
overlap. Timing skipped. Exits 1 on any difference.

Usage: compare_adversarial_witnesses.py --engine octave [--rtol 1e-8]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXACT = (
    "ensemble",
    "controller",
    "seed",
    "structure",
    "case",
    "steps",
    "found",
    "start",
    "levels",
)
#: Relative evaluation-count tolerance. Armijo backtracking in a
#: descent that finds no violation can take a different number of
#: halvings when two values tie to rounding.
EVAL_RTOL = 0.02
#: Waveform-entry tolerance, relative to the sup norm. Interior
#: entries are descent iterates along flat directions and can move
#: by 1e-8 of the amplitude while m_adv and F_adv agree to 1e-10.
DELTA_RTOL = 1e-6
VALUES = ("F0", "m_adv", "F_adv", "m_ray", "m_const")


def _close(a: float, b: float, rtol: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-300)


def compare(a_dir: Path, b_dir: Path, ft: str, rtol: float) -> list[str]:
    stem = f"trajectory_witnesses_{ft}"
    bad = []
    for d in (a_dir, b_dir):
        for suffix in (".csv", ".json"):
            if not (d / (stem + suffix)).exists():
                return [f"missing {d / (stem + suffix)}"]
    ra = list(csv.DictReader((a_dir / f"{stem}.csv").open()))
    rb = list(csv.DictReader((b_dir / f"{stem}.csv").open()))
    if len(ra) != len(rb):
        return [f"row count {len(ra)} vs {len(rb)}"]
    worst = 0.0
    n_eval = 0
    for i, (x, y) in enumerate(zip(ra, rb, strict=True)):
        ea, eb = int(x["evaluations"]), int(y["evaluations"])
        if ea != eb:
            n_eval += 1
            if abs(ea - eb) > EVAL_RTOL * max(ea, eb):
                bad.append(f"row {i + 1} evaluations: {ea} vs {eb}")
        for k in EXACT:
            if x[k] != y[k]:
                bad.append(f"row {i + 1} {k}: {x[k]!r} vs {y[k]!r}")
        for k in VALUES:
            fx, fy = float(x[k]), float(y[k])
            if not _close(fx, fy, rtol):
                bad.append(f"row {i + 1} {k}: {fx!r} vs {fy!r}")
            elif not math.isnan(fx):
                worst = max(worst, abs(fx - fy) / max(abs(fx), abs(fy), 1e-300))
    wa = json.loads((a_dir / f"{stem}.json").read_text())["witnesses"]
    wb = json.loads((b_dir / f"{stem}.json").read_text())["witnesses"]
    if len(wa) != len(wb):
        return bad + [f"trajectory count {len(wa)} vs {len(wb)}"]
    for i, (p, q) in enumerate(zip(wa, wb, strict=True)):
        if (p["delta"] is None) != (q["delta"] is None):
            bad.append(f"trajectory {i + 1}: present in one engine only")
            continue
        if p["delta"] is None:
            continue
        da, db = np.asarray(p["delta"]), np.asarray(q["delta"])
        scale = max(float(np.max(np.abs(db))), 1e-300)
        if da.shape != db.shape or np.max(np.abs(da - db)) > DELTA_RTOL * scale:
            bad.append(f"trajectory {i + 1}: waveforms differ")
        # Arc state sums two Schur vectors with arbitrary phases, so
        # states may differ. Their overlap is F_adv, compared above.
        if (p["psi_re"] is None) != (q["psi_re"] is None):
            bad.append(f"trajectory {i + 1}: state in one engine only")
    print(
        f"{len(ra)} rows, {len(wa)} trajectories compared; largest relative "
        f"value difference {worst:.2e}; evaluation counts differ in {n_eval} "
        f"rows (within {EVAL_RTOL:.0%})"
    )
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", required=True, choices=("matlab", "octave"))
    ap.add_argument("--FT", default="0.999")
    ap.add_argument("--rtol", type=float, default=1e-8)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    bad = compare(
        args.results / f"adversarial-witnesses-{args.engine}",
        args.results / "adversarial-witnesses-python",
        args.FT,
        args.rtol,
    )
    for line in bad[:50]:
        print("  MISMATCH", line)
    if bad:
        print(f"FAILED: {len(bad)} differences ({args.engine} vs python)")
        sys.exit(1)
    print(f"OK: {args.engine} witnesses agree with python")


if __name__ == "__main__":
    main()

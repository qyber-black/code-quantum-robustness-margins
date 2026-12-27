# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Enclosed KLR trajectory brackets are ordered and match their floats.

scripts/certify_klr_upper.py writes the certified upper end of M^K_tv next
to the enclosed lower end. An upper end below the lower end would mean a
wrong bound. A ratio over the upper end above the ratio over the lower end
would mean swapped columns. The enclosure must agree with the floating
value up to nominal-fidelity rounding: the float uses F rounded to a
double; the enclosure uses its exact upper end. The upper end at the lower
end's shift bounds the same radius as the lower end, so it may not lie
below it. On the single-qubit amplitude row, A = (pi/2) X is constant at
shift 0. Certified lower bounds on the averaged and deviation measures may
not exceed ||A||_2 = pi/2 and 2 ||A||_2 = pi. A candidate vector used
without exact normalisation broke both by about 1e-16."""

from __future__ import annotations

import csv
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FILES = [
    ROOT / "results" / p
    for p in (
        "cnot-enclosed/klr_tv_upper_cnot_0.999.csv",
        "cnot-enclosed/klr_tv_upper_duration_0.999.csv",
        "multiparameter-margin-enclosed/klr_tv_upper_threeq_0.999.csv",
        "scaling-enclosed/klr_tv_upper_scaling4q_0.999.csv",
        "single-qubit-enclosed/klr_tv_upper_single_qubit_0.999.csv",
    )
]


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
def test_bracket_is_ordered_and_matches_the_float(path: Path):
    if not path.exists():
        pytest.skip(f"{path.name} not present")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows
    for r in rows:
        for sfx in ("", "wc"):
            lo = Fraction(r[f"KMtv{sfx}_lo"])
            up = Fraction(r[f"KMtv{sfx}up_hi"])
            assert lo <= up, r
            fl = float(r[f"KMtv{sfx}up_float"])
            assert abs(fl / float(up) - 1.0) < 1e-6, r
            cons, opt = (
                r[f"rfs{sfx}_over_KMtv{sfx}up_lo"],
                r[f"rfs{sfx}_over_KMtv{sfx}_lo"],
            )
            if cons and opt:
                assert Fraction(cons) <= Fraction(opt) * (1 + Fraction(1, 10**12)), r
        assert Fraction(r["KMtvup_shift_hi"]) <= Fraction(r["KMtvup_hi"]), r
        assert Fraction(r["KMtv_lo"]) <= Fraction(r["KMtvup_shift_hi"]), r


#: A rational upper bound on pi (pi = 3.14159265358979323846...).
PI_HI = Fraction("3.14159265358979324")


def test_single_qubit_amplitude_measures_within_the_norm():
    path = ROOT / "results/single-qubit-enclosed/klr_tv_upper_single_qubit_0.999.csv"
    if not path.exists():
        pytest.skip(f"{path.name} not present")
    with path.open(newline="") as f:
        (row,) = [r for r in csv.DictReader(f) if r["structure"] == "amplitude"]
    assert Fraction(row["wavgtrajsup_lo"]) <= PI_HI / 2
    assert Fraction(row["wdevtrajsup_lo"]) <= PI_HI

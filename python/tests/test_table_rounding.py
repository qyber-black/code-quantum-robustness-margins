# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Printed table values keep the rounding direction that their meaning needs.

A certified lower end prints rounded down; an upper end or witness
prints rounded up; a [min, max] range rounds outward. Every check is
exact: it compares the printed decimal with the source float in
rationals.
"""

from __future__ import annotations

import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import gen_paper_xqrm_macros as macros  # noqa: E402
import gen_paper_xqrm_tables as tables  # noqa: E402


def _value(cell: str) -> Fraction:
    """Numeric value printed in a cell such as "$2.84 \\times 10^{-2}$" or "0.28"."""
    m = re.fullmatch(r"\$?([-0-9.]+)(?: \\times 10\^\{(-?\d+)\})?\$?", cell)
    assert m, cell
    return Fraction(m.group(1)) * Fraction(10) ** int(m.group(2) or 0)


def _samples(n=2000, seed=7):
    rng = np.random.default_rng(seed)
    x = 10.0 ** rng.uniform(-12, 4, n)
    # Values on a printed decimal, or within roundoff of one.
    edges = [0.29, 0.58, 1.0, 0.0043, 2.85e-2, 9.995e-3, 1.0 - 1e-16, 1.0 + 2e-16]
    return [*x.tolist(), *edges]


@pytest.mark.parametrize("sig", [1, 2, 3, 4])
def test_fmt_directed_bounds_the_value(sig):
    for x in _samples():
        down = _value(tables.fmt(x, sig, "down"))
        up = _value(tables.fmt(x, sig, "up"))
        assert down <= Fraction(x) <= up, (x, sig, down, up)


@pytest.mark.parametrize("places", [1, 2, 4, 6, 8])
def test_dec_directed_bounds_the_value(places):
    for x in _samples():
        down = _value(tables.dec(x, places, "down"))
        up = _value(tables.dec(x, places, "up"))
        assert down <= Fraction(x) <= up, (x, places, down, up)
        assert up - down <= Fraction(1, 10**places)


def test_decimal_below_its_float_rounds_down_a_step():
    # Binary storage of 0.29 sits just below 29/100.
    assert Fraction(0.29) < Fraction(29, 100)
    assert tables.dec(0.29, 2, "down") == "0.28"
    assert tables.dec(0.29, 2, "up") == "0.29"
    assert tables.dec(0.29, 2) == "0.29"


def test_outward_and_two_decimal_helpers_are_exact():
    for x in _samples():
        assert Fraction(tables._outward(x, -1)) <= Fraction(x)
        assert Fraction(tables._outward(x, 1)) >= Fraction(x)
        assert Fraction(tables._floor2(x)) <= Fraction(x) <= Fraction(tables._ceil2(x))
        assert Fraction(macros._floor_to(x, 2)) <= Fraction(x)
        assert Fraction(macros._ceil_to(x, 2)) >= Fraction(x)


def test_ratio_one_up_to_roundoff_prints_outward():
    # A ratio one ulp from 1 widens the bracket; no tolerance is applied.
    cell = tables.spread([1.0 - 2**-53, 1.0, 1.0 + 2**-52], ratio=True)
    assert "[0.99, 1.01]" in cell


def test_single_controller_cell_follows_its_bound():
    lower = 0.028472874812479176  # certified lower end
    assert _value(tables.spread([lower], bound="down")) <= Fraction(lower)
    assert _value(tables.spread([lower], bound="up")) >= Fraction(lower)
    assert tables.spread([lower], bound="down") == "$2.84 \\times 10^{-2}$"
    assert tables.spread([1.0449], ratio=True, bound="down") == "1.04"
    assert tables.ratio_bracket([1.0449], [1.0449]) == "1.04--1.05"


def test_median_min_max_rounds_the_extremes_outward():
    v = np.array([4.006e-5, 4.37e-5, 4.4449e-5])
    med, lo, hi = (c.strip() for c in tables.median_min_max(v).split("&"))
    assert _value(lo) <= Fraction(v.min()) and _value(hi) >= Fraction(v.max())
    assert lo == "$4.00 \\times 10^{-5}$" and hi == "$4.45 \\times 10^{-5}$"
    assert med == "$4.37 \\times 10^{-5}$"


def test_deviation_from_one_is_exact_and_rounded_up():
    num = [1.0 + 7.91e-9, 1.0 - 8.006e-9, 1.0]
    dev = tables.deviation_from_one(num, [1.0, 1.0, 1.0])
    assert dev == max(abs(Fraction(x) - 1) for x in num)
    cell = tables.sci_up(dev)
    assert _value(cell) >= dev
    assert cell == "$8.1 \\times 10^{-9}$"
    assert tables.sci_up(Fraction(0)) == "$0$"
    with pytest.raises(ValueError):
        tables.sci_up(Fraction(-1))

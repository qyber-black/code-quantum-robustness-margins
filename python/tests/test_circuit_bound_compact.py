# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""certify_circuit_bound.compact rounds long exact rationals outward.

Lower ends (``_lo`` and ratios) round down, and everything else rounds up. Short values
stay exact, so cached parts remain sound and small.
"""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import pytest

pytest.importorskip("flint")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import certify_circuit_bound as cb  # noqa: E402


def test_compact_rounds_outward_and_keeps_short_values():
    long_ = Fraction(3**3000 + 1, 2**4000 + 7)  # numerator and denominator > 4096 bits
    short = Fraction(1, 3)
    cols = {
        "box_B_wc_hi": long_,
        "box_chord_wc_lo": long_,
        "boxchordwc_over_MBtvwc": long_,
        "box_A_wc_hi": short,
    }
    out = cb.compact(cols)
    assert out["box_B_wc_hi"] >= long_
    assert out["box_chord_wc_lo"] <= long_
    assert out["boxchordwc_over_MBtvwc"] <= long_  # a ratio is a lower end
    assert out["box_A_wc_hi"] is short
    for k in ("box_B_wc_hi", "box_chord_wc_lo"):
        assert out[k].denominator.bit_length() < 600
        assert abs(out[k] - long_) <= abs(long_) * Fraction(1, 2**200)

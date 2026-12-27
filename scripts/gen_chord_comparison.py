# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Enclose and tabulate the xQRM comparison for noncommuting conditional idle."""

import argparse
from fractions import Fraction
from pathlib import Path

from flint import acb, acb_mat, arb, ctx
from xqrm_enclosures import ball, bounds, constant_interaction_box_check, evolution


def results():
    """Radii as Arb balls, in units of phase on one of the two intervals."""
    threshold = ball(Fraction(999, 1000))
    beta = threshold.acos()
    sqrt2 = arb(2).sqrt()
    b = 1 / sqrt2
    return (
        ("Circuit bound", 2 * beta.sin() / (sqrt2 + (2 + 4 * beta.sin()).sqrt())),
        ("Choi path length", beta / sqrt2),
        ("Sensitivity-aware Choi bound", 2 * beta / (1 + (1 + 4 * b * beta).sqrt())),
        ("Exact crossing", (2 * threshold - 1).sqrt().acos()),
    )


def worst_case_results():
    """Worst case over input states: half-spread speeds, numerical-range target.

    Half-spread 1 (eigenvalues 0, 0, +-1), so path length 2a.
    Endpoint xA + zB: half-spread sqrt(x^2 + z^2) <= sqrt(2) a;
    ||[A, B]||_2 = 2 gives remainder a^2. Exact worst-case amplitude
    of I (+) B, B = exp(-i z Z) exp(-i x X) in SU(2):
    cos(phi) = Re Tr(B)/2 = cos x cos z while nonnegative, because
    the numerical range is the convex hull of 1 and exp(+-i phi).
    """
    threshold = ball(Fraction(999, 1000))
    beta = threshold.acos()
    sqrt2 = arb(2).sqrt()
    # Our corollary of Berberich Eq. (59): ||R-I||_2 <= eps gives
    # worst-case amplitude >= 1 - eps^2/2, hence eps <= 2 sin(beta/2).
    eps = 2 * (beta / 2).sin()
    # The ensemble comparator converts only the commutator error into
    # an arc. The left side increases strictly on this interval.
    lo, hi = Fraction(0), Fraction(1)
    for _ in range(80):
        mid = (lo + hi) / 2
        a = ball(mid)
        arc = sqrt2 * a + 2 * (a * a / 2).asin()
        if arc < beta:
            lo = mid
        elif arc > beta:
            hi = mid
        else:
            break
    if hi - lo > Fraction(1, 10**12):
        raise ArithmeticError("unresolved split angular comparison")
    return (
        ("Circuit bound", 2 * beta.sin() / (sqrt2 + (2 + 4 * beta.sin()).sqrt())),
        (
            "Worst-case corollary of Eq. (59)",
            2 * eps / (sqrt2 + (2 + 4 * eps).sqrt()),
        ),
        ("Split angular circuit bound", ball(lo).union(ball(hi))),
        ("Worst-case path length", beta / 2),
        (
            "Worst-case sensitivity-aware bound",
            2 * beta / (sqrt2 + (2 + 4 * beta).sqrt()),
        ),
        ("Worst-case exact crossing", threshold.sqrt().acos()),
    )


def check_worst_case(chord_radius, exact_radius):
    """Check worst-case bound at the box corner and crossing bracket."""
    threshold = Fraction(999, 1000)
    beta = ball(threshold).acos()
    scale = 10**6
    lo, _ = bounds(chord_radius)
    safe = ball(Fraction(lo * scale // 1, scale))
    if not arb(2).sqrt() * safe + safe * safe < beta:
        raise ArithmeticError("the worst-case sensitivity-aware bound failed")
    lower, upper = bounds(exact_radius)
    for phase, is_safe in [
        (Fraction(lower * scale // 1, scale), True),
        (Fraction(-(-upper * scale // 1), scale), False),
    ]:
        for sign in (-1, 1):
            x = acb_mat([[0, 1], [1, 0]])
            z = acb_mat([[1, 0], [0, -1]])
            block = evolution([-acb(0, 1) * x, -sign * acb(0, 1) * z], phase, 2)
            amplitude = (block[0, 0] + block[1, 1]).real / 2
            lo_f, hi_f = bounds(amplitude)
            if not (lo_f >= threshold if is_safe else hi_f < threshold):
                raise ArithmeticError("the worst-case crossing bracket did not verify")


def check_model(chord_radius, exact_radius):
    """Check complete phase box and crossing bracket from the matrices."""
    ax = acb_mat([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    az = acb_mat([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]])
    threshold = Fraction(999, 1000)
    chord_lo, _ = bounds(chord_radius)
    chord_safe = Fraction(chord_lo * 10**6 // 1, 10**6)
    zero = acb_mat(4, 4)
    box = constant_interaction_box_check(
        [[ax, zero], [zero, az]], [1, 1], [chord_safe] * 2, 1, threshold
    )
    if not box.certified:
        raise ArithmeticError(
            "the Gram and commutator enclosure did not certify the phase box"
        )
    lower, upper = bounds(exact_radius)
    scale = 10**6
    safe = Fraction(lower * scale // 1, scale)
    unsafe = Fraction(-(-upper * scale // 1), scale)
    for phase, is_safe in [(safe, True), (unsafe, False)]:
        for sign in (-1, 1):
            U = evolution([-acb(0, 1) * ax, -sign * acb(0, 1) * az], phase, 4)
            lo, hi = bounds(abs(sum(U[k, k] for k in range(4)) / 4))
            if not (lo >= threshold if is_safe else hi < threshold):
                raise ArithmeticError(
                    "matrix propagation did not verify the crossing bracket"
                )


def render(worst_case=False):
    rows = worst_case_results() if worst_case else results()
    if worst_case:
        check_worst_case(rows[-2][1], rows[-1][1])
    else:
        check_model(rows[-2][1], rows[-1][1])
    lines = [
        r"\begin{tabular}{lc}",
        r"\hline",
        r"Method & Phase radius enclosure \\",
        r"\hline",
    ]
    scale = 10**6
    for label, value in rows:
        lo, hi = bounds(value)
        lower = lo * scale // 1
        upper = -(-hi * scale // 1)
        lines.append(
            rf"{label} & ${lower / scale:.6f}\le a\le {upper / scale:.6f}$ " + r"\\"
        )
    return "\n".join([*lines, r"\hline", r"\end{tabular}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--worst-case",
        type=Path,
        help="also write the worst-case-over-inputs table to this path",
    )
    args = parser.parse_args()
    with ctx.workprec(128):
        # make maintainer-clean removes results/, and this rule is the
        # first to need the tables directory.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render(), encoding="ascii")
        if args.worst_case:
            args.worst_case.parent.mkdir(parents=True, exist_ok=True)
            args.worst_case.write_text(render(worst_case=True), encoding="ascii")

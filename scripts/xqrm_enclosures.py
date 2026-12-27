# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ball-arithmetic bounds for xQRM gauge-budget inequalities.

Ball matrices must enclose the declared model entries. Lindblad checks
also assume the admitted parameter domain generates CPTP propagators.
Nonnegative lower slack proves a gauge-budget inequality; negative lower
slack leaves it unresolved.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from flint import acb_mat, arb, fmpq


def ball(value):
    q = Fraction(value)
    return arb(fmpq(q.numerator, q.denominator))


def endpoint(value):
    mantissa, exponent = map(int, value.man_exp())
    return Fraction(mantissa) * Fraction(2) ** exponent


def bounds(value):
    if not value.is_finite():
        raise ArithmeticError("non-finite interval")
    return endpoint(value.lower()), endpoint(value.upper())


def fidelity_interval(value):
    lo, hi = bounds(value)
    lo, hi = max(Fraction(0), lo), min(Fraction(1), hi)
    if lo > hi:
        raise ArithmeticError("interval misses physical fidelity range")
    return lo, hi


def angular_budget(lower, threshold):
    lower, threshold = Fraction(lower), Fraction(threshold)
    if not 0 < threshold < lower <= 1:
        raise ValueError("require a strictly safe nominal fidelity enclosure")
    centre = arb(0) if lower == 1 else ball(lower).acos()
    return ball(threshold).acos() - centre


def evolution(generators, duration, size):
    result = acb_mat([[int(i == j) for j in range(size)] for i in range(size)])
    for generator in generators:
        result = (ball(duration) * generator).exp() * result
    return result


def frobenius_upper(matrix):
    # A rounded sum of squared absolute-value balls can straddle zero,
    # even for an exact zero matrix. Sum rational upper endpoints instead.
    squared_upper = sum(bounds(abs(entry))[1] ** 2 for entry in matrix.entries())
    return ball(squared_upper).sqrt()


def assembly_corrected_diamond_bound(
    represented_bound, model_generator, stored_generator, n
):
    """Transfer a verified stored-matrix bound to the model in the same basis."""
    if n <= 0 or model_generator.nrows() != n * n or model_generator.ncols() != n * n:
        raise ValueError("superoperator dimension does not agree with system dimension")
    bound = Fraction(represented_bound)
    if bound < 0:
        raise ValueError("diamond norm upper bound must be nonnegative")
    residual = model_generator - stored_generator
    # Diamond norm <= n times the spectral norm <= n times the Frobenius norm.
    return bounds(ball(bound) + n * frobenius_upper(residual))[1]


@dataclass(frozen=True)
class GaugeCheck:
    gauge_upper: Fraction
    budget_lower: Fraction

    @property
    def certified(self):
        return self.gauge_upper <= self.budget_lower


def _check(gauge, budget):
    return GaugeCheck(bounds(gauge)[1], bounds(budget)[0])


def _intervals(structures, durations, size, width):
    intervals = tuple(zip(structures, durations, strict=True))
    if size < 1 or width < 1 or not intervals:
        raise ValueError("require positive dimensions and at least one interval")
    for row, duration in intervals:
        if Fraction(duration) <= 0 or len(row) != width:
            raise ValueError(
                "each interval needs a positive duration and all structures"
            )
        if any(h.nrows() != size or h.ncols() != size for h in row):
            raise ValueError("inconsistent matrix dimension")
    return intervals


def _pair(offset, half_widths):
    offset, half_widths = (
        tuple(map(Fraction, offset)),
        tuple(map(Fraction, half_widths)),
    )
    if len(offset) != len(half_widths) or any(m < 0 for m in half_widths):
        raise ValueError(
            "offset and nonnegative width vectors must have the same length"
        )
    return offset, half_widths


def _combine(row, offset):
    combined = acb_mat(row[0].nrows(), row[0].ncols())
    for matrix, value in zip(row, offset, strict=True):
        combined += ball(value) * matrix
    return combined


def static_chord_check(generators, durations, nominal_lower, threshold):
    """Certify one static perturbation in a piecewise-constant relative frame.

    Each interval matrix encloses the Hermitian interaction-picture error,
    including the perturbation amplitude, throughout its interval. The
    remainder counts commutators with earlier intervals and, for a varying
    generator enclosure, within the interval, where s < t contributes area
    duration**2 / 2. Returned slack uses the smaller of the
    sensitivity-aware bound and the original path bound.
    """
    generators = tuple(generators)
    if not generators:
        raise ValueError("require at least one interaction-picture interval")
    n = generators[0].nrows()
    intervals = _intervals([(h,) for h in generators], durations, n, 1)
    primitive = acb_mat(n, n)
    identity = acb_mat([[int(i == j) for j in range(n)] for i in range(n)])
    path, remainder = arb(0), arb(0)
    for (generator,), duration in intervals:
        step = ball(duration) * (generator - generator.trace() / n * identity)
        path += frobenius_upper(step)
        remainder += frobenius_upper(primitive * step - step * primitive)
        # Ball products treat the two factors independently, so this encloses
        # the commutator of any two generators in the interval enclosure.
        remainder += frobenius_upper(step * step - step * step) / 2
        primitive += step

    scale = arb(n).sqrt()
    chord = (frobenius_upper(primitive) + remainder / 2) / scale
    gauge_upper = min(bounds(chord)[1], bounds(path / scale)[1])
    return GaugeCheck(gauge_upper, bounds(angular_budget(nominal_lower, threshold))[0])


def constant_interaction_box_check(
    structures, durations, widths, nominal_lower, threshold
):
    """Enclose the Gram and commutator bound for a box of trajectories.

    Each interval's matrices enclose its Hermitian interaction-picture
    structures, assumed constant on that interval. Widths bound the
    magnitude of each independently measurable error coefficient.
    """
    widths = tuple(map(Fraction, widths))
    if not widths or any(m < 0 for m in widths) or not structures or not structures[0]:
        raise ValueError(
            "require nonnegative widths and at least one structure and interval"
        )
    n = structures[0][0].nrows()
    intervals = _intervals(structures, durations, n, len(widths))
    identity = acb_mat([[int(i == j) for j in range(n)] for i in range(n)])
    steps = [
        [
            ball(Fraction(dt) * m) * (A - A.trace() / n * identity)
            for A, m in zip(row, widths, strict=True)
        ]
        for row, dt in intervals
    ]
    entries = [step.entries() for row in steps for step in row]
    gram_upper = sum(
        bounds(abs(sum((a.conjugate() * b).real for a, b in zip(x, y, strict=True))))[1]
        for x in entries
        for y in entries
    )
    commutator = arb(0)
    for k, row in enumerate(steps):
        for earlier in steps[:k]:
            commutator += sum(
                frobenius_upper(A * B - B * A) for A in earlier for B in row
            )
        commutator += sum(frobenius_upper(A * B - B * A) for A in row for B in row) / 2
    gauge = (ball(gram_upper).sqrt() + commutator / 2) / arb(n).sqrt()
    return _check(gauge, angular_budget(nominal_lower, threshold))


def coherent_checks(
    structures,
    durations,
    offset,
    half_widths,
    nominal_lower,
    threshold,
    *,
    trajectory=None,
):
    """Bound the three static Hamiltonian gauges and uniform trajectory box.

    Supply the declared Hamiltonian structures as Hermitian matrices
    enclosed entrywise, and a rigorous nominal trace-amplitude lower bound.
    """
    offset, half_widths = _pair(offset, half_widths)
    if not structures or not offset or not structures[0]:
        raise ValueError("require at least one Hamiltonian structure")
    n = structures[0][0].nrows()
    intervals = _intervals(structures, durations, n, len(offset))
    identity = acb_mat([[int(i == j) for j in range(n)] for i in range(n)])
    scale = arb(n).sqrt()
    joint, separable, box = arb(0), arb(0), arb(0)
    for row, duration in intervals:
        centred = [h - (h.trace() / n) * identity for h in row]
        dt = ball(duration)
        joint += dt * frobenius_upper(_combine(centred, offset)) / scale
        separable += dt * sum(
            ball(abs(x)) * frobenius_upper(h) / scale
            for h, x in zip(centred, offset, strict=True)
        )
        vertex_upper = max(
            bounds(frobenius_upper(_combine(centred, vertex)) / scale)[1]
            for vertex in product(*[(-m, m) for m in half_widths])
        )
        box += dt * ball(vertex_upper)
    angle = angular_budget(nominal_lower, threshold)
    surplus = ball(Fraction(nominal_lower) - Fraction(threshold))
    slope = ball(1 - Fraction(threshold) ** 2).sqrt()
    checks = {
        "static_separable_lipschitz": _check(slope * separable, surplus),
        "static_joint_lipschitz": _check(slope * joint, surplus),
        "static_angular": _check(joint, angle),
        "trajectory_box_angular": _check(box, angle),
    }
    if trajectory is not None:
        path = arb(0)
        for (row, dt), sample in zip(intervals, trajectory, strict=True):
            matrix = _combine(row, sample)
            path += (
                ball(dt)
                * frobenius_upper(matrix - matrix.trace() / n * identity)
                / scale
            )
        checks["trajectory_integrated_angular"] = _check(path, angle)
    return checks


def lindblad_checks(
    structures,
    durations,
    offset,
    half_widths,
    nominal_lower,
    threshold,
    n,
    *,
    trajectory=None,
):
    """Bound the joint static and uniform separable Lindblad gauges.

    Uses the dimension-scaled Frobenius bound on the diamond norm. The
    inputs must enclose Lindblad generator structures in an orthonormal
    Hilbert--Schmidt representation, with an admitted CPTP domain and a
    rigorous nominal process-fidelity lower bound.
    """
    if not 0 < Fraction(threshold) < Fraction(nominal_lower) <= 1:
        raise ValueError("require a strictly safe nominal fidelity enclosure")
    offset, half_widths = _pair(offset, half_widths)
    intervals = _intervals(structures, durations, n * n, len(offset))
    joint, box = arb(0), arb(0)
    for row, duration in intervals:
        factor = ball(duration) * n / 2
        joint += factor * frobenius_upper(_combine(row, offset))
        box += factor * sum(
            ball(m) * frobenius_upper(h) for h, m in zip(row, half_widths, strict=True)
        )
    budget = ball(Fraction(nominal_lower) - Fraction(threshold))
    checks = {
        "static_joint_diamond": _check(joint, budget),
        "trajectory_separable_diamond": _check(box, budget),
    }
    if trajectory is not None:
        path = arb(0)
        for (row, dt), sample in zip(intervals, trajectory, strict=True):
            path += ball(dt) * n / 2 * frobenius_upper(_combine(row, sample))
        checks["trajectory_integrated_diamond"] = _check(path, budget)
    return checks

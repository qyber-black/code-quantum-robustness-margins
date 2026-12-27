# SPDX-License-Identifier: AGPL-3.0-or-later
"""Enclose the static and measurable-trajectory detuning margins of two NOT pulses."""

import argparse
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from flint import acb, arb, ctx
from xqrm_enclosures import ball, bounds

THRESHOLD = Fraction(999, 1000)
STEPS = 1024
TAYLOR_ORDER = 6
COORD_SCALE = 10**7
FIDELITY_SCALE = 10**12


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def turning_integrals(k):
    """Regularised positive and turning contributions to I1 and J1."""

    def positive(x, analytic):
        return 1 / (k + x.sin()).sqrt(analytic=analytic)

    def turning(v, analytic):
        z = k * (1 - v * v)
        return 2 * k.sqrt() / (1 - z * z).sqrt(analytic=analytic)

    def integral(f, end):
        return acb.integral(f, 0, end, abs_tol=arb("1e-23")).real

    end = arb.pi() / 2
    return (
        integral(positive, end),
        integral(turning, 1),
        integral(lambda x, flag: x.sin() * positive(x, flag), end)
        - 2 * integral(lambda v, flag: k * (1 - v * v) * turning(v, flag), 1),
    )


def limit_parameters():
    k0, k1 = arb("0.46236605148207"), arb("0.46236605148210")
    p0, t0, j0 = turning_integrals(k0)
    p1, t1, j1 = turning_integrals(k1)
    require(j0 > 0 and j1 < 0, "did not isolate the root of J1")
    # Positive integral decreases in k. Regularised turning integral:
    # sqrt(k) and the reciprocal denominator both increase.
    I1 = (p1 + 2 * t0).union(p0 + 2 * t1)
    a = I1 * I1
    k = k0.union(k1)
    require(a > 0 and a < 20 and (a * (1 + k)).sqrt() < 6, "invalid tube constants")
    return a, -(k * a).sqrt()


def phase_jet(phi, u, a, order):
    """Taylor coefficients from the polynomial system for u, sin(2 phi), cos(2 phi)."""
    sine, cosine = (2 * phi).sin(), (2 * phi).cos()
    phase = [phi]
    speed, sines, cosines = [u], [sine], [cosine]
    for n in range(order):
        phase.append(speed[n] / (n + 1))
        speed.append(a * cosines[n] / (n + 1))
        sines.append(2 * sum(speed[j] * cosines[n - j] for j in range(n + 1)) / (n + 1))
        cosines.append(
            -2 * sum(speed[j] * sines[n - j] for j in range(n + 1)) / (n + 1)
        )
    return phase, speed


def evaluate(coeffs, remainder, t):
    value = remainder
    for c in reversed(coeffs):
        value = c + t * value
    return value


def limit_midpoints():
    """Enclose the exact continuous pulse's interaction generators at the midpoints."""
    a, speed = limit_parameters()
    h, phi = arb(1) / STEPS, arb(0)
    nodes = []
    for _ in range(STEPS):
        p, u = phase_jet(phi, speed, a, TAYLOR_ORDER)
        # Conservation of u^2 - a sin(2 phi) gives |u| <= 6.
        # The ODE then gives |u'| <= 20. These tubes hold on the full step.
        p_tube, u_tube = phase_jet(
            phi + arb(0, 6 * h), speed + arb(0, 20 * h), a, TAYLOR_ORDER + 1
        )
        mid = evaluate(p, p_tube[-1], h / 2)
        nodes.append(((2 * mid).sin(), (2 * mid).cos()))
        phi = evaluate(p, p_tube[-1], h)
        speed = evaluate(u, u_tube[-1], h)
    require(phi.overlaps(arb.pi() / 2), "ODE enclosure disagrees with nominal target")
    return nodes


def limit_fidelity(nodes, amplitude, switching=False):
    """Frozen-midpoint propagation with an operator-norm remainder."""
    x = ball(amplitude)
    step = x / STEPS
    co, si = step.cos(), step.sin()
    w, qx, qy, qz = arb(1), arb(0), arb(0), arb(0)
    for i, (s, c) in enumerate(nodes):
        sign = -1 if switching and i >= STEPS // 2 else 1
        vy, vz = sign * si * s, sign * si * c
        w, qx, qy, qz = (
            co * w - vy * qy - vz * qz,
            co * qx + vy * qz - vz * qy,
            co * qy + vy * w + vz * qx,
            co * qz + vz * w - vy * qx,
        )
    # ||G'|| <= 12, ||G''|| <= 184. Local Duhamel error:
    # |x| ||G''|| h^3/24 + x^2 ||G'|| h^3/6. Unitarity adds step errors.
    error = (abs(x) * 184 / 24 + x * x * 12 / 6) / STEPS**2
    return abs(w + arb(0, error.upper()))


def limit_box_coefficients(nodes, directions=4096):
    """Upper enclosures of A_tv / m and B_tv / m^2 for the limit control.

    G(t) = cos(theta) Z + sin(theta) Y, theta = 2 phi. A unit
    traceless Hermitian E pairs with G through in-plane unit
    direction alpha, so
    sqrt(2) A_tv / m = sqrt(2) max_alpha int |cos(theta - alpha)|
    and the normalisation cancels. ||[G(s), G(t)]||_F = 2 sqrt(2)
    |sin(theta(t) - theta(s))| gives
    B_tv / m^2 = int_0^1 int_0^t |sin(theta(t) - theta(s))| ds dt.
    Both integrands change at most at rate |theta'| = 2|u| <= 12 in
    each time argument, bounding quadrature between enclosed
    midpoints. In alpha the first integrand is 1-Lipschitz, bounding
    the maximum between grid directions.
    """
    n = len(nodes)
    h = arb(1) / n
    slope = arb(12)
    best = Fraction(0)
    for i in range(directions):
        alpha = arb.pi() * i / directions
        ca, sa = alpha.cos(), alpha.sin()
        total = arb(0)
        for s_m, c_m in nodes:
            total += abs(c_m * ca + s_m * sa)
        best = max(best, bounds(total * h + slope * h * h * n / 4)[1])
    a_coef = ball(best) + arb.pi() / (2 * directions)
    cross = arb(0)
    for q in range(1, n):
        s_q, c_q = nodes[q]
        for p in range(q):
            s_p, c_p = nodes[p]
            cross += abs(s_q * c_p - c_q * s_p)
    pairs = n * (n - 1) // 2
    b_coef = h * h * cross + 6 * h**3 * pairs + 6 * h**3 * n
    return ball(bounds(a_coef)[1]), ball(bounds(b_coef)[1])


def constant_fidelity(amplitude):
    p = arb.pi() / 2
    x = ball(amplitude)
    omega = (p * p + x * x).sqrt()
    return abs(p * omega.sin() / omega)


def evidence():
    beta = ball(THRESHOLD).acos()
    const_safe, const_unsafe = Fraction("0.0679"), Fraction("0.071")
    limit_static_safe, limit_static_unsafe = Fraction("0.66"), Fraction("0.67")
    limit_tv_safe, limit_tv_unsafe = Fraction("0.0516"), Fraction("0.054")

    # Constant pulse: dual endpoint 2m/pi; pairwise commutator
    # remainder m^2/pi on the time triangle.
    m = ball(const_safe)
    require((2 * m + m * m) / arb.pi() < beta, "constant trajectory lower bound failed")
    require(
        constant_fidelity(const_unsafe) < ball(THRESHOLD), "constant witness failed"
    )
    nodes = limit_midpoints()
    # Sensitivity-aware box bound A_tv + B_tv for the limit control,
    # exceeding its path-length radius beta.
    a_coef, b_coef = limit_box_coefficients(nodes)
    m = ball(limit_tv_safe)
    require(
        a_coef * m + b_coef * m * m < beta,
        "limit trajectory sensitivity-aware bound failed",
    )
    require(
        limit_fidelity(nodes, limit_static_unsafe) < ball(THRESHOLD),
        "limit static witness failed",
    )
    limit_tv_f = limit_fidelity(nodes, limit_tv_unsafe, switching=True)
    require(limit_tv_f < ball(THRESHOLD), "limit trajectory witness failed")

    # Limit-pulse first-order sensitivity cancels. ||G||=1, so the
    # constant-offset commutator remainder is at most x^2/2.
    covered = Fraction("0.29")
    first_angle = ball(covered) ** 2 / 2
    require(first_angle < beta, "initial static prefix failed")
    first_lower, _ = bounds(first_angle.cos())
    prefix = [(0, covered, covered, first_lower)]
    # Path-length speed versus static offset is one at every centre,
    # so each radius certifies an interval.
    for _ in range(4096):
        if covered >= limit_static_safe:
            break
        lower, _ = bounds(limit_fidelity(nodes, covered))
        lower = Fraction(lower * FIDELITY_SCALE // 1, FIDELITY_SCALE)
        require(lower > THRESHOLD, "cannot continue from the current static centre")
        rad, _ = bounds(beta - ball(lower).acos())
        step = Fraction(rad * COORD_SCALE // 1, COORD_SCALE)
        require(step > 0, "static prefix has stalled")
        endpoint = min(limit_static_safe, covered + step)
        prefix.append((covered, step, endpoint, lower))
        covered = endpoint
    require(covered >= limit_static_safe, "did not enclose the requested static prefix")
    require(
        limit_static_safe > const_unsafe and const_safe > limit_tv_unsafe,
        "the enclosed margins do not reverse",
    )
    return (
        (const_safe, const_unsafe, const_safe, const_unsafe),
        (limit_static_safe, limit_static_unsafe, limit_tv_safe, limit_tv_unsafe),
        prefix,
        bounds(constant_fidelity(const_unsafe))[1],
        bounds(limit_tv_f)[1],
    )


def qubit_trajectory_cap(threshold=THRESHOLD, *, planar=False):
    """Enclose the first crossing of c*m - m^3/6 above sin(arccos(threshold)).

    The two opposite sign profiles cancel the even Dyson terms. Projection
    averaging gives c=1/2 on the sphere and 2/pi in a fixed plane. The cubic
    increases on [0,1] in both cases. Retain a strictly violating upper end.
    """
    require(0 < threshold < 1, "invalid amplitude threshold")
    c = 2 / arb.pi() if planar else ball(Fraction(1, 2))
    target = (1 - ball(threshold) ** 2).sqrt()

    def excess(m):
        return c * ball(m) - ball(m**3 / 6) - target

    lo, hi = Fraction(0), Fraction(1)
    require(excess(hi) > 0, "threshold too low for the qubit trajectory cap")
    for _ in range(48):
        mid = (lo + hi) / 2
        gap = excess(mid)
        if gap > 0:
            hi = mid
        elif gap < 0:
            lo = mid
        else:
            break
    return hi


def render_table(const, limit):
    def decimal(value):
        return str(Decimal(value.numerator) / Decimal(value.denominator))

    def row(label, brackets):
        a, b, c, d = map(decimal, brackets)
        return rf"{label} & $[{a}, {b}]$ & $[{c}, {d}]$ " + r"\\"

    return "\n".join(
        [
            r"\begin{tabular}{lcc}",
            r"\hline",
            r"Pulse & Static bracket & Trajectory bracket \\",
            r"\hline",
            row("Constant", const),
            row("Sensitivity-cancelled", limit),
            r"\hline",
            r"\end{tabular}",
            "",
        ]
    )


def emit(path, content, check):
    if check:
        require(
            path.read_text(encoding="ascii") == content,
            f"stale comparison artefact: {path}",
        )
    else:
        # After make maintainer-clean the tables directory may be absent.
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with ctx.workprec(128):
        report = evidence()
        emit(args.output, render_table(*report[:2]), args.check)

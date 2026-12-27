# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests of the specialised Kosut-Lidar-Rabitz bound (arXiv:2507.01215)."""

import re
from pathlib import Path

import numpy as np
import pytest
from qrobustness import gate_fidelity, propagator
from qrobustness.kosut import (
    T_OMEGA_MAX,
    fidelity_bound,
    fidelity_bound_at,
    margin,
    shift_model,
    shifted_rates,
    spectral_centre,
    threshold_time_bandwidth,
    time_bandwidth,
    uncertainty_rates,
)
from scipy.linalg import expm

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)


def _random_pwc(seed=0, tau=5, dt=0.3):
    """A reproducible piecewise-constant control sequence on a single qubit."""
    rng = np.random.default_rng(seed)
    H_list = []
    for _ in range(tau):
        f = rng.normal(size=2)
        H_list.append(0.5 * SZ + f[0] * SX + f[1] * SY)
    return H_list, dt


def test_fidelity_bound_monotone_and_endpoints():
    """The bound equals 1 at zero, is non-increasing, and is clamped to 0
    past the time-bandwidth product where it becomes vacuous.
    """
    assert fidelity_bound(0.0) == pytest.approx(1.0)
    ys = np.linspace(0.0, T_OMEGA_MAX, 50)
    F = np.array([fidelity_bound(y) for y in ys])
    assert np.all(np.diff(F) <= 1e-15)
    assert fidelity_bound(T_OMEGA_MAX) == 0.0
    assert fidelity_bound(2.0 * T_OMEGA_MAX) == 0.0


def test_threshold_inversion_is_exact():
    """Inverting the bound at a threshold reproduces that threshold exactly.

    A nominal error tightens it, and no headroom certifies nothing.
    """
    for FT in (0.9, 0.99, 0.999, 0.9999):
        y = threshold_time_bandwidth(FT)
        assert fidelity_bound(y) == pytest.approx(FT, abs=1e-12)
    # Nominal error tightens the effective threshold value.
    assert threshold_time_bandwidth(0.999, 1e-4) < threshold_time_bandwidth(0.999)
    # No headroom left -> nothing certifiable.
    assert threshold_time_bandwidth(0.999, 2e-3) == 0.0
    H_list, dt = _random_pwc()
    rates = uncertainty_rates(H_list, [SX for _ in H_list], dt)
    assert margin(rates, 0.999, nominal_error=2e-3) == 0.0


def test_rates_scale_and_margin_inverts_bound():
    """The rates match their definitions on a known structure.

    The time-bandwidth product is even and increasing in |delta|. The
    margin sits exactly where the bound meets the threshold.
    """
    H_list, dt = _random_pwc()
    dH_list = [0.3 * SX for _ in H_list]
    rates = uncertainty_rates(H_list, dH_list, dt)

    assert rates.T == pytest.approx(len(H_list) * dt)
    assert rates.w_unc == pytest.approx(0.3 * np.linalg.norm(SX, 2))
    assert rates.w_avg >= 0 and rates.w_dev >= 0
    # T*Omega_bnd is symmetric in delta and is strictly increasing in |delta|.
    assert time_bandwidth(rates, 0.0) == pytest.approx(0.0)
    assert time_bandwidth(rates, -0.02) == pytest.approx(time_bandwidth(rates, 0.02))
    assert time_bandwidth(rates, 0.01) < time_bandwidth(rates, 0.02)

    FT = 0.999
    M = margin(rates, FT)
    assert M > 0
    assert fidelity_bound_at(rates, M) == pytest.approx(FT, rel=1e-9)
    assert fidelity_bound_at(rates, 1.01 * M) < FT


def test_unc_rate_matches_direct_definition():
    """w_unc, w_avg, w_dev agree with a brute-force sample in the
    interaction picture.
    """
    H_list, dt = _random_pwc(seed=3, tau=4)
    dH_list = [0.5 * SY for _ in H_list]
    rates = uncertainty_rates(H_list, dH_list, dt, n_quad=40, n_dev=201)

    # Brute-force <Htil> by dense sampling with explicit expm.
    n = 400
    samples = []
    P = np.eye(2, dtype=complex)
    for k, H in enumerate(H_list):
        for s in np.linspace(0.0, dt, n, endpoint=False):
            US = expm(-1j * H * s) @ P
            samples.append(US.conj().T @ dH_list[k] @ US)
        P = expm(-1j * H * dt) @ P
    Havg = sum(samples) / len(samples)

    assert np.linalg.norm(Havg, 2) == pytest.approx(rates.w_avg, rel=1e-3)
    dev = max(np.linalg.norm(S - Havg, 2) for S in samples)
    assert dev == pytest.approx(rates.w_dev, rel=1e-2)


def test_bound_holds_against_true_fidelity():
    """The specialised bound must lower-bound the perturbed fidelity."""
    H_list, dt = _random_pwc(seed=7, tau=6)
    Hhat = SZ
    dH_list = [Hhat for _ in H_list]
    rates = uncertainty_rates(H_list, dH_list, dt)
    Uf = propagator(H_list, dt)  # nominal is exact: F_nom = 1

    for delta in (1e-4, 1e-3, 5e-3, 1e-2, 3e-2):
        Fp = gate_fidelity(propagator([H + delta * Hhat for H in H_list], dt), Uf)
        Flb = fidelity_bound_at(rates, delta)
        assert Fp >= Flb - 1e-12


def test_margin_is_conservative_versus_true_threshold_crossing():
    """Their implied margin must not exceed the true radius to the fidelity
    threshold.
    """
    H_list, dt = _random_pwc(seed=11, tau=6)
    Hhat = SZ
    dH_list = [Hhat for _ in H_list]
    rates = uncertainty_rates(H_list, dH_list, dt)
    Uf = propagator(H_list, dt)
    FT = 0.999

    M = margin(rates, FT)
    Fp = gate_fidelity(propagator([H + M * Hhat for H in H_list], dt), Uf)
    assert Fp >= FT


def test_zero_perturbation_gives_infinite_margin():
    """No uncertainty means no bound to exhaust.

    The margin is infinite, not a large finite number.
    """
    H_list, dt = _random_pwc(seed=5, tau=3)
    dH_list = [np.zeros((2, 2), dtype=complex) for _ in H_list]
    rates = uncertainty_rates(H_list, dH_list, dt)
    assert rates.w_unc == 0.0
    assert margin(rates, 0.999) == float("inf")


def test_input_validation():
    """Empty, mismatched or degenerate inputs raise.

    They do not produce a rate that would be meaningless in silence.
    """
    H_list, dt = _random_pwc(tau=2)
    with pytest.raises(ValueError):
        uncertainty_rates([], [], dt)
    with pytest.raises(ValueError):
        uncertainty_rates(H_list, [SX], dt)
    with pytest.raises(ValueError):
        uncertainty_rates(H_list, [SX, SX], 0.0)
    with pytest.raises(ValueError):
        threshold_time_bandwidth(1.0)
    with pytest.raises(ValueError):
        fidelity_bound(-0.1)


def test_csv_headers_match_matlab_peer():
    """The two drivers must agree on CSV column names and on order."""
    root = Path(__file__).resolve().parents[2]
    m = (root / "matlab/+qrobustness/+compat/kosut_csv_headers.m").read_text()
    tags = re.search(r"tags = \{([^}]*)\}", m).group(1)
    per = re.search(r"per = \{([^}]*)\}", m).group(1)
    tags = re.findall(r"'([^']+)'", tags)
    per = re.findall(r"'([^']+)'", per)
    matlab_headers = ["controller", "fid", "err"] + [
        f"{f}_{t}" for t in tags for f in per
    ]

    src = (root / "scripts/run_time_bandwidth_bound_comparison.py").read_text()
    ns: dict = {}
    for line in src.splitlines():
        if line.startswith(("STRUCTURES =", "PER_STRUCTURE =")):
            exec(line, ns)  # noqa: S102 - trusted repo source
    py_headers = ["controller", "fid", "err"] + [
        f"{f}_{t}" for t in ns["STRUCTURES"] for f in ns["PER_STRUCTURE"]
    ]
    assert py_headers == matlab_headers


def test_margin_stable_in_commuting_limit():
    """w_dev ~ 0 (structure commutes with the nominal evolution) must not
    trigger cancellation in the closed-form root. This is a regression for
    the single-qubit amplitude example, where the naive quadratic formula
    returned a margin ~3x the true threshold crossing.
    """
    H = 0.5 * np.pi * SX
    r = uncertainty_rates([H] * 8, [H] * 8, 1.0 / 8)
    assert r.w_dev < 1e-12
    m = margin(r, 0.999)
    y2 = threshold_time_bandwidth(0.999) ** 2
    assert m == pytest.approx(y2 / (4.0 * r.T * r.w_avg), rel=1e-9)
    # The margin must not exceed the analytic constant crossing value
    # delta* = (2/pi) arccos(FT) for the pi-pulse amplitude error.
    assert m <= 2.0 / np.pi * np.arccos(0.999)


def test_samples_follow_the_capped_grid():
    """n_dev_max below the requested density is reported on the grid that
    was used.
    """
    H = [0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)]
    dH = [np.eye(2, dtype=complex)]
    rates = uncertainty_rates(
        H, dH, 1.0, n_dev=3, n_dev_max=4, dev_samples_per_cycle=50.0, adaptive_dev=False
    )
    # Eigenvalue range 1, so one cycle is 2*pi. The cap leaves 4 points, 3 steps.
    assert rates.n_dev_used == 4
    assert rates.dev_samples_per_cycle == pytest.approx(6 * np.pi)
    assert rates.dev_resolved is False


# --- Centred structures and the trajectory bounds (shared with MATLAB) -------

PI_PULSE = 0.5 * np.pi * SX


def _two_qubit_case():
    """CNOT-like drift pi Z1Z2 + pi (Z1 - Z2)/10 with closed-form controls (no RNG)."""
    eye = np.eye(2, dtype=complex)
    Z1, Z2 = np.kron(SZ, eye), np.kron(eye, SZ)
    X1, X2 = np.kron(SX, eye), np.kron(eye, SX)
    drift = np.pi * Z1 @ Z2 + np.pi * (Z1 - Z2) / 10
    H_list = [
        drift + np.sin(1.7 * k) * X1 + np.cos(2.3 * k + 0.5) * X2 for k in range(1, 6)
    ]
    return H_list, drift, X1


def test_centred_rates_shared_reference():
    """Reference values shared with test_kosut_bound.m (centred option)."""
    r = uncertainty_rates([PI_PULSE] * 8, [SZ / 2] * 8, 1 / 8, centred=True)
    assert r.centred
    assert r.w_avg_traj_gram == pytest.approx(0.40652048783163114, rel=1e-10)
    assert r.w_avg_traj_dual_lo == pytest.approx(0.31829015398985355, rel=1e-10)
    assert r.w_avg_traj_dual == pytest.approx(0.3183678900159216, rel=1e-10)
    assert margin(r, 0.999, uncertainty="trajectory") == pytest.approx(
        0.13183565288082533, rel=1e-10
    )

    H_list, drift, X1 = _two_qubit_case()
    r = uncertainty_rates(H_list, [drift] * 5, 0.3, centred=True)
    assert r.w_unc == pytest.approx(1.1 * np.pi, rel=1e-12)
    assert r.w_avg == pytest.approx(3.3180592415465617, rel=1e-10)
    assert r.w_dev == pytest.approx(3.6881054842010492, rel=1e-8)
    assert r.w_avg_traj_tri == pytest.approx(3.455751918948772, rel=1e-10)
    assert r.w_avg_traj_gram == pytest.approx(5.2830054658486985, rel=1e-10)
    assert np.isnan(r.w_avg_traj_dual)
    assert margin(r, 0.999) == pytest.approx(0.008681751436752327, rel=1e-8)
    assert margin(r, 0.999, uncertainty="trajectory") == pytest.approx(
        0.00826310866888119, rel=1e-8
    )

    dH = [np.sin(1.7 * k) * X1 + 0.3 * np.eye(4) for k in range(1, 6)]
    r = uncertainty_rates(H_list, dH, 0.3, centred=True)
    assert r.w_unc == pytest.approx(0.9916648104524686, rel=1e-12)
    assert r.w_avg == pytest.approx(0.49339602625295476, rel=1e-10)
    assert r.w_avg_traj_tri == pytest.approx(0.6931242117138261, rel=1e-10)
    assert r.w_avg_traj_gram == pytest.approx(0.9840577942153951, rel=1e-10)
    assert margin(r, 0.999, uncertainty="trajectory") == pytest.approx(
        0.04059088157189057, rel=1e-8
    )

    Hq = [
        0.5 * SZ + np.sin(1.7 * k) * SX + np.cos(2.3 * k + 0.5) * SY
        for k in range(1, 6)
    ]
    r = uncertainty_rates(Hq, [SZ + 0.7 * np.eye(2)] * 5, 0.3, centred=True)
    assert r.w_unc == pytest.approx(1.0, rel=1e-14)
    assert r.w_avg_traj_gram == pytest.approx(0.9782434494669925, rel=1e-10)
    assert r.w_avg_traj_dual_lo == pytest.approx(0.9582431646947277, rel=1e-10)
    assert r.w_avg_traj_dual == pytest.approx(0.958477196488349, rel=1e-10)
    assert r.w_avg_traj == r.w_avg_traj_dual


def test_default_rates_are_uncentred():
    """centred=False keeps the raw structure and the triangle bound."""
    H_list, drift, _ = _two_qubit_case()
    r = uncertainty_rates(H_list, [drift] * 5, 0.3)
    assert not r.centred
    assert r.w_unc == pytest.approx(1.2 * np.pi, rel=1e-12)
    assert r.w_avg_traj == r.w_avg_traj_tri
    assert np.isnan(r.w_avg_traj_gram) and np.isnan(r.w_avg_traj_dual)


def test_centring_is_a_global_phase():
    """A scalar structure shift leaves fidelity unchanged, so the centred
    bound applies to the same fidelity and lower-bounds it."""
    H_list, dt = _random_pwc(seed=7, tau=6)
    Hhat = SZ + 0.7 * np.eye(2)
    raw = uncertainty_rates(H_list, [Hhat] * 6, dt)
    cen = uncertainty_rates(H_list, [Hhat] * 6, dt, centred=True)
    assert cen.w_unc == pytest.approx(1.0) and raw.w_unc == pytest.approx(1.7)
    assert margin(cen, 0.999) > margin(raw, 0.999)
    Uf = propagator(H_list, dt)
    for delta in (1e-3, 1e-2, 3e-2, margin(cen, 0.999)):
        Fp = gate_fidelity(propagator([H + delta * Hhat for H in H_list], dt), Uf)
        Fc = gate_fidelity(propagator([H + delta * SZ for H in H_list], dt), Uf)
        assert Fp == pytest.approx(Fc, abs=1e-12)
        assert Fp >= fidelity_bound_at(cen, delta) - 1e-12


def _box_average_norm(H_list, dH_list, dt, signs):
    """||T^-1 int delta Htil dt||_2 for delta piecewise constant on equal sub-steps."""
    q = len(signs) // len(H_list)
    N = H_list[0].shape[0]
    h = dt / q
    acc = np.zeros((N, N), dtype=complex)
    P = np.eye(N, dtype=complex)
    i = 0
    for H, A in zip(H_list, dH_list, strict=True):
        for j in range(q):
            # Midpoint rule on a fine step: the error is far below the bound gaps.
            n_mid = 8
            for m in range(n_mid):
                s = (j + (m + 0.5) / n_mid) * h
                U = expm(-1j * H * s) @ P
                acc += signs[i] * (h / n_mid) * (U.conj().T @ A @ U)
            i += 1
        P = expm(-1j * H * dt) @ P
    return float(np.linalg.norm(acc, 2)) / (len(H_list) * dt)


def test_trajectory_bounds_dominate_sign_trajectories():
    """Every trajectory bound exceeds ||<delta Htil>|| of random sign trajectories,
    and the qubit dual bracket contains the pi-pulse supremum 1/pi."""
    rng = np.random.default_rng(1)
    H_list, drift, X1 = _two_qubit_case()
    for dH in (
        [drift] * 5,
        [np.sin(1.7 * k) * X1 + 0.3 * np.eye(4) for k in range(1, 6)],
    ):
        r = uncertainty_rates(H_list, dH, 0.3, centred=True)
        cen = [A - spectral_centre(A) * np.eye(4) for A in dH]
        best = max(
            _box_average_norm(H_list, cen, 0.3, rng.choice([-1.0, 1.0], 5 * 16))
            for _ in range(20)
        )
        assert best <= r.w_avg_traj_tri * (1 + 1e-12)
        assert best <= r.w_avg_traj_gram * (1 + 1e-12)

    r = uncertainty_rates([PI_PULSE] * 8, [SZ / 2] * 8, 1 / 8, centred=True)
    assert r.w_avg_traj_dual_lo <= 1 / np.pi <= r.w_avg_traj_dual
    # The maximising sign pattern: delta = sign(cos(pi t)) on the pi pulse.
    signs = np.sign(np.cos(np.pi * (np.arange(8 * 64) + 0.5) / (8 * 64)))
    value = _box_average_norm([PI_PULSE] * 8, [SZ / 2] * 8, 1 / 8, signs)
    assert value == pytest.approx(1 / np.pi, rel=1e-3)
    assert value <= r.w_avg_traj_dual


def test_centred_trajectory_margin_survives_bang_bang():
    """At M^K_tv (centred, dual bound) the worst sign trajectory keeps F >= F_T."""
    r = uncertainty_rates([PI_PULSE] * 8, [SZ / 2] * 8, 1 / 8, centred=True)
    m = margin(r, 0.999, uncertainty="trajectory")
    n = 8 * 64
    Uf = propagator([PI_PULSE], 1.0)
    for shift in np.linspace(0.0, 1.0, 11):
        signs = np.sign(np.cos(np.pi * ((np.arange(n) + 0.5) / n - shift)))
        Hs = [PI_PULSE + m * s * SZ / 2 for s in signs]
        assert gate_fidelity(propagator(Hs, 1.0 / n), Uf) >= 0.999


# --- The margin-maximising shift (shared with MATLAB) -------------------------


def _margins(rates_by_class):
    return {c: margin(r, 0.999, uncertainty=c) for c, r in rates_by_class.items()}


def test_shifted_rates_shared_reference():
    """Reference values shared with test_kosut_bound.m (shifted_rates)."""
    H_list, drift, X1 = _two_qubit_case()
    eye4 = np.eye(4)
    Z1 = np.kron(SZ, np.eye(2))
    cases = {
        "drift": (
            [drift] * 5,
            -0.1943427259002963,
            0.008994543683517304,
            -0.3141592653589793,
            0.00826310866888119,
        ),
        "X1": (
            [np.sin(1.7 * k) * X1 for k in range(1, 6)],
            -0.0003171228692867844,
            0.05661532139347991,
            0.0,
            0.04059088157189057,
        ),
        "var": (
            [np.sin(1.7 * k) * Z1 + 0.2 * k * eye4 for k in range(1, 6)],
            -3.6204835263259345e-06,
            0.1229884860903243,
            0.0,
            0.040590881571890565,
        ),
    }
    for name, (dH, d_c, m_c, d_t, m_t) in cases.items():
        out = shifted_rates(H_list, dH, 0.3, 0.999)
        m = _margins(out)
        assert m["constant"] == pytest.approx(m_c, rel=1e-9), name
        assert m["trajectory"] == pytest.approx(m_t, rel=1e-9), name
        assert out["constant"].shift == pytest.approx(d_c, abs=1e-8), name
        assert out["trajectory"].shift == pytest.approx(d_t, abs=1e-8), name
    assert out["constant"].shift_family == "mid"
    out = shifted_rates([PI_PULSE] * 8, [SZ / 2 + 0.3 * np.eye(2)] * 8, 1 / 8, 0.999)
    m = _margins(out)
    assert m["constant"] == pytest.approx(0.13330886092846275, rel=1e-9)
    assert m["trajectory"] == pytest.approx(0.13183565288082533, rel=1e-9)
    assert out["trajectory"].shift == pytest.approx(0.3, abs=1e-8)


def test_shifted_margin_never_below_raw_or_centred():
    """The searched shift is at least as good as d = 0 and the centring,
    w_dev is invariant, and the constant margin keeps F >= F_T."""
    H_list, drift, X1 = _two_qubit_case()
    Z1 = np.kron(SZ, np.eye(2))
    for dH in (
        [drift] * 5,
        [np.sin(1.7 * k) * X1 for k in range(1, 6)],
        [np.sin(1.7 * k) * Z1 + 0.2 * k * np.eye(4) for k in range(1, 6)],
    ):
        out = shifted_rates(H_list, dH, 0.3, 0.999)
        raw = uncertainty_rates(H_list, dH, 0.3, shift=0.0)
        mid = uncertainty_rates(H_list, dH, 0.3, centred=True)
        for cls, r in out.items():
            m = margin(r, 0.999, uncertainty=cls)
            assert m >= margin(raw, 0.999, uncertainty=cls) * (1 - 1e-12)
            assert m >= margin(mid, 0.999, uncertainty=cls) * (1 - 1e-12)
        # A constant shift leaves w_dev invariant; the mid family changes it.
        ref = raw if out["constant"].shift_family == "const" else mid
        assert out["constant"].w_dev == pytest.approx(ref.w_dev, rel=1e-9)
        Uf = propagator(H_list, 0.3)
        m = margin(out["constant"], 0.999)
        for sgn in (-1.0, 1.0):
            Hp = [H + sgn * m * A for H, A in zip(H_list, dH, strict=True)]
            assert gate_fidelity(propagator(Hp, 0.3), Uf) >= 0.999


def test_shift_model_matches_recomputed_rates():
    """The explicit shift model reproduces uncertainty_rates at a shift."""
    H_list, drift, _ = _two_qubit_case()
    base = uncertainty_rates(H_list, [drift] * 5, 0.3, shift=0.0)
    model = shift_model(H_list, [drift] * 5, 0.3, base.w_dev)
    for d in (-1.3, -0.2, 0.0, 0.7):
        r = uncertainty_rates(H_list, [drift] * 5, 0.3, shift=d)
        assert model.w_unc(d) == pytest.approx(r.w_unc, rel=1e-12)
        assert model.w_avg(d) == pytest.approx(r.w_avg, rel=1e-12)
        assert model.w_avg_traj(d) == pytest.approx(r.w_avg_traj, rel=1e-12)
        assert r.w_dev == pytest.approx(base.w_dev, rel=1e-9)


def test_klr_radius_fn_shared_reference():
    """Shared with test_kosut_bound.m: the KLR continuation radius."""
    from qrobustness.kosut import klr_radius_fn

    H_list, drift, _ = _two_qubit_case()
    rad = klr_radius_fn(
        lambda s: [H + s * drift for H in H_list], [drift] * 5, 0.3, 0.999
    )
    assert rad(1.0, 0.0) == pytest.approx(0.008994543683517304, rel=1e-9)
    assert rad(0.9999, 0.004) == pytest.approx(0.006218416643643891, rel=1e-9)
    assert rad(0.9995, -0.003) == pytest.approx(0.002702144327224823, rel=1e-9)
    assert rad(0.999, 0.0) == 0.0
    # The radius at the nominal is the constant-class shifted margin.
    out = shifted_rates(H_list, [drift] * 5, 0.3, 0.999, classes=("constant",))
    assert set(out) == {"constant"}
    with pytest.raises(ValueError):
        shifted_rates(H_list, [drift] * 5, 0.3, 0.999, classes=("bogus",))


# --- The upper end of M^K_tv: lower bounds on the trajectory measures --------


def _numeric_form(H_list, dH_list, dt, v, d, n=400):
    """T^-1 int |<v|A(t) - d I|v>| dt by the midpoint rule on n steps per interval."""
    N = H_list[0].shape[0]
    P = np.eye(N, dtype=complex)
    acc = 0.0
    for H, A in zip(H_list, dH_list, strict=True):
        for j in range(n):
            U = expm(-1j * H * (j + 0.5) * dt / n) @ P
            acc += abs(np.real(v.conj() @ (U.conj().T @ A @ U) @ v) - d) * dt / n
        P = expm(-1j * H * dt) @ P
    return acc / (len(H_list) * dt)


def test_trajectory_lower_bounds_below_every_upper_bound():
    """The lower bounds lie below the triangle, Gram and dual upper bounds,
    the piece sum below the integral it bounds, and lo <= hi."""
    from qrobustness.kosut import (
        margin_upper,
        trajectory_margin_bracket,
        trajectory_refined,
    )

    H_list, drift, X1 = _two_qubit_case()
    Z1 = np.kron(SZ, np.eye(2))
    for dH in (
        [drift] * 5,
        [np.sin(1.7 * k) * X1 for k in range(1, 6)],
        [np.sin(1.7 * k) * Z1 + 0.2 * k * np.eye(4) for k in range(1, 6)],
    ):
        r = uncertainty_rates(H_list, dH, 0.3, centred=True, traj_lower=True)
        for ub in (r.w_avg_traj_tri, r.w_avg_traj_gram, r.w_avg_traj):
            assert r.w_avg_traj_lo <= ub * (1 + 1e-12)
        assert r.w_dev_traj_lo <= r.w_dev_traj * (1 + 1e-12)
        assert margin_upper(r, 0.999) >= margin(r, 0.999, uncertainty="trajectory")
        b = trajectory_margin_bracket(H_list, dH, 0.3, 0.999)
        assert b.lo <= b.hi_at_shift <= b.hi
        cen = [A - spectral_centre(A) * np.eye(4) for A in dH]
        pc, v, _, value = trajectory_refined(H_list, cen, 0.3, 0.0)
        assert value <= _numeric_form(H_list, cen, 0.3, v, 0.0) * (1 + 1e-6)
    Hq = [0.5 * SZ + np.sin(1.7 * k) * SX + np.cos(2.3 * k) * SY for k in range(1, 6)]
    r = uncertainty_rates(
        Hq, [SZ + 0.7 * np.eye(2)] * 5, 0.3, centred=True, traj_lower=True
    )
    assert r.w_avg_traj_dual_lo <= r.w_avg_traj_dual
    assert r.w_avg_traj_lo <= r.w_avg_traj_dual * (1 + 1e-12)
    # The grid maximum and the ascent both bound the same supremum from below,
    # and the dual bracket is tight to cos(rho), so they nearly agree.
    assert r.w_avg_traj_lo == pytest.approx(r.w_avg_traj_dual_lo, rel=2e-3)


def test_trajectory_lower_bound_exact_cases():
    """Exact on the pi-pulse detuning (1/pi, the dual bracket's value) and on a
    commuting structure, where the bracket of M^K_tv closes."""
    from qrobustness.kosut import trajectory_margin_bracket

    r = uncertainty_rates(
        [PI_PULSE] * 8, [SZ / 2] * 8, 1 / 8, centred=True, traj_lower=True
    )
    assert r.w_avg_traj_lo == pytest.approx(1 / np.pi, rel=1e-6)
    assert r.w_avg_traj_dual_lo <= r.w_avg_traj_lo <= r.w_avg_traj_dual
    # The spike gives w_unc + Omega, the triangle bound, up to the midpoint
    # sampling of the largest |<w|A(t)|w> - d|.
    assert r.w_dev_traj_lo <= 0.5 + 1 / np.pi
    assert r.w_dev_traj_lo == pytest.approx(0.5 + 1 / np.pi, rel=1e-4)
    # Commuting: A(t) = A, sup over the box is ||A||, attained by delta = 1.
    b = trajectory_margin_bracket([PI_PULSE] * 8, [PI_PULSE] * 8, 1 / 8, 0.999)
    assert b.w_avg_traj_lo == pytest.approx(np.pi / 2, rel=1e-12)
    assert b.w_dev_traj_lo == pytest.approx(np.pi, rel=1e-12)
    assert b.hi == pytest.approx(b.lo, rel=1e-12)


def test_trajectory_bracket_shared_reference():
    """Reference values shared with test_kosut_bound.m (trajectory bracket)."""
    from qrobustness.kosut import trajectory_margin_bracket

    H_list, drift, X1 = _two_qubit_case()
    Z1 = np.kron(SZ, np.eye(2))
    cases = {
        "drift": (
            [drift] * 5,
            0.00826310866888119,
            0.008896846594723971,
            0.008595125862059499,
            3.318059241546561,
            6.765106187899949,
        ),
        "X1": (
            [np.sin(1.7 * k) * X1 for k in range(1, 6)],
            0.04059088157189057,
            0.0525947783750503,
            0.05258766358966527,
            0.5251325992596539,
            1.508462104766941,
        ),
        "var": (
            [np.sin(1.7 * k) * Z1 + 0.2 * k * np.eye(4) for k in range(1, 6)],
            0.040590881571890565,
            0.043722364930595524,
            0.0437014747239679,
            0.641051464297261,
            1.6219244833015773,
        ),
    }
    for name, (dH, lo, hi, hi_d, w_lo, dev_lo) in cases.items():
        b = trajectory_margin_bracket(H_list, dH, 0.3, 0.999)
        assert b.lo == pytest.approx(lo, rel=1e-9), name
        assert b.hi == pytest.approx(hi, rel=1e-6), name
        assert b.hi_at_shift == pytest.approx(hi_d, rel=1e-8), name
        assert b.w_avg_traj_lo == pytest.approx(w_lo, rel=1e-8), name
        assert b.w_dev_traj_lo == pytest.approx(dev_lo, rel=1e-8), name
        assert b.pieces == 32, name


def test_trajectory_upper_end_is_attained_by_a_trajectory():
    """At the lower end's shift the upper end is the KLR radius of an explicit
    admissible trajectory. That trajectory is the sign pattern of a
    candidate with a short flipped piece at the deviation midpoint. Its
    measures, computed by brute force on a fine grid, are at least the lower
    bounds. Every candidate's radius bound is therefore at least the true
    radius of its trajectory, which is at least m*. For the minimising
    candidate they agree, so the upper end cannot be lowered without another
    trajectory.
    """
    from qrobustness.kosut import _margin_value, trajectory_margin_bracket

    H_list, drift, X1 = _two_qubit_case()
    y = threshold_time_bandwidth(0.999)
    # Odd, so sample n // 2 of a piece is its midpoint, where the bound is taken.
    n = 33
    for dH in ([drift] * 5, [np.sin(1.7 * k) * X1 for k in range(1, 6)]):
        b = trajectory_margin_bracket(H_list, dH, 0.3, 0.999)
        model, d = b.models[b.family], b.shift
        q, h, T = model.q, model.h, model.T
        # A(t) - d I at n midpoints of every piece.
        P = np.eye(4, dtype=complex)
        A = []
        for H, S in zip(H_list, dH, strict=True):
            Sd = S - d * np.eye(4)
            for i in range(q * n):
                U = expm(-1j * H * (i + 0.5) * h / n) @ P
                A.append(U.conj().T @ Sd @ U)
            P = expm(-1j * H * 0.3) @ P
        A = np.array(A)
        true_radii = []
        for cand in model.candidates:
            e = np.repeat(cand.signs(d), n)
            X = np.tensordot(e, A, 1) * (h / n) / T
            om, dev = model.measures(cand, d)
            c = (cand.G @ cand.signs(d) - d * h * cand.signs(d).sum()) / T
            up, down = cand.amax - d + np.abs(c), d - cand.amin + np.abs(c)
            i = int(np.argmax(np.maximum(up, down)))
            j, a = (
                (cand.jmax[i], cand.amax[i])
                if up[i] >= down[i]
                else (cand.jmin[i], cand.amin[i])
            )
            s = -np.sign(c[i] * (a - d)) or 1.0
            spike = int(j) * n + n // 2
            om_true = np.linalg.norm(X, 2)
            dev_true = max(
                np.linalg.norm((s if t == spike else e[t]) * A[t] - X, 2)
                for t in range(len(A))
            )
            assert om_true >= om * (1 - 1e-9)
            assert dev_true >= dev * (1 - 1e-9)
            r_true = _margin_value(T, model.w_unc(d), om_true, dev_true, y)
            assert r_true <= _margin_value(T, model.w_unc(d), om, dev, y) * (1 + 1e-9)
            true_radii.append(r_true)
        assert min(true_radii) == pytest.approx(b.hi_at_shift, rel=1e-6)
        assert b.lo <= min(true_radii)

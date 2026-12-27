# Changelog

> SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>\
> SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>\
> SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>\
> SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>\
> SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>\
>
> SPDX-License-Identifier: AGPL-3.0-or-later

This file lists notable changes to the project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Version numbers follow
[semantic versioning](https://semver.org/).

## [1.1.0]

Not released. Changes since 1.0.3.

### Added

- Joint static regions, trajectory-box certificates, Lindblad and signed-rate
  margins, state-target certificates, and worst-case-over-inputs forms.
- Sensitivity-aware ray and box bounds, including dual-grid and Gram
  evaluations, and the input-specific Lindblad gauge.
- An optional amplification factor for time-local generators from the
  logarithmic norm, `amplification_rate` and `integrated_amplification`, which
  does not depend on the choice of the jump operators (Python only).
- The Kosut-Lidar-Rabitz time-bandwidth bound, with a certified trajectory
  bracket, and the Berberich et al. circuit bound, including the enclosed
  comparison tables.
- Arb enclosures of the reported margins, witnesses, and comparison ratios,
  and an independent mpmath check of the enclosed unsafe witnesses.
- Deterministic adversarial trajectory witnesses and Pauli-sum scaling
  evidence.
- MATLAB/Octave peers of the library and the xQRM drivers, including NumPy's
  random stream and SciPy's L-BFGS-B.
- Macros for the xQRM text that record an enclosed cap on the trajectory margin
  of every exact qubit gate, and the NOT-pulse detunings in physical units.
- `scripts/text_claims.py` checks of data-dependent sentences in the xQRM
  text.

### Changed

- xQRM comparisons use centred structures and the shift that maximises each
  time-bandwidth margin.
- Ensemble tables report median [min, max].
- `make install`, `test`, `run`, `verify`, and `sync` are the build entry
  points.

### Fixed

- The KLR upper end now divides each quadratic form by the enclosed vector
  norm, and the trajectory comparison uses the certified upper end of
  `M^K_tv`.
- MATLAB/Octave driver labels, continuation, and verified diamond norms.

### Removed

- `docs/theory.md`, `docs/time-bandwidth-bound.md` and
  `docs/margin-solvers-notes.md`.
- The `data/legacy/` comparison and `rebase-legacy-reference`.

## [1.0.3] - 2026-10-27

- Add margin audits and generated table keys; improve plots across engines.
- Align MATLAB/Octave's certified bracket refinement with Python.

## [1.0.2] - 2026-08-03

Aligns `structure_constant` with the paper, records which Algorithm 1 stop
fired, and adds the Table I rank statistic. Case-study margins are
bit-for-bit unchanged.

### Changed

- `structure_constant` (both engines) centres the perturbation on
  `\overline{\hat{H}}_\mu = \hat{H}_\mu - N^{-1}(\operatorname{Tr} \hat{H}_\mu) I`
  before the Frobenius norm, as `C_{\hat{H}}` specifies, and requires a
  square Hermitian matrix. The trace part is a global phase, and the
  trace-amplitude fidelity ignores it. Earlier margins stay valid.
  Non-traceless structures tighten, for example a single-level detuning.
  `H_0`, `H_1` and `H_2` are traceless, so published numbers are unchanged.
  Adds `qrobustness.traceless` (Python and MATLAB).
- Legends in `plot_margins_vs_sensitivity` (both engines) sit at the top
  left, clear of the data.

### Added

- `status_minus` and `status_plus` (`result.status_*` in MATLAB) name the
  Algorithm 1 stop: `eta_band`, `domain_truncated` or `iteration_limit`.
  They are set on the default path, with or without `margin_tol`.
  `domain_truncated` is the distance to the edge of `omega`, not a resolved
  margin. `converged_*` cannot separate the two, and remains.
  `safeguard_*` records the bisection safeguard. `reason_*` remains the
  optional `margin_tol` outcome.
- `focal_tests_<FT>.csv` and `qrobustness.compat.kendall_tau_b`
  (MATLAB/Octave) cross-check `M_j` against `|\zeta_j|`. Table I stays
  descriptive: Pearson `r` and Spearman `\rho`, with no inferential claim.
  The CSV adds Spearman `\rho` and Kendall `\tau_b`, each with a
  Holm-corrected two-sided `p`. Either statistic gives the same reading:
  appreciable for `H_0`, weak for `H_1`, negligible for `H_2`. MATLAB,
  Octave and SciPy share one closed-form `\tau_b` p-value, so the Python
  and MATLAB CSVs are byte-identical.

### Fixed

- `iterative_margin` (both engines) counts from 1, so `k_max` is the number
  of trial points per direction, as in Algorithm 1. The limit does not bind
  on the case study (default 10 000; every direction stops in the `\eta`
  band), so reported values are unchanged.
- The paper is a sibling repository. `PAPER_ROOT` points at that checkout.
  Publishing is `sync-paper-qrm` (alias `sync-paper`) and ships the Python
  tree.
  `verify_paper_consistency` takes the paper from `--paper-source`,
  `$QRM_PAPER_SOURCE` or the sibling checkout, and skips paper checks on a
  code-only clone.
- `pip` and `pytest` run as modules, so a moved checkout does not need the
  venv console scripts.
- `optimize_controller` runs under Octave via core `optimset` and `fminunc`
  (same quasi-Newton objective and gradient). No Octave Forge package, and
  no emulation of the MATLAB Optimization Toolbox. The `output` struct is
  read without a `message` field. The Octave suite passes 15/15.

## [1.0.1] - 2026-08-02

Corrects optional `margin_tol` refinement, Kosut's target-gate composition,
and the Table I correlations. The default Algorithm 1 path, the ensemble,
the margins and the figures are unchanged.

### Changed

- Table I (`correlations_<FT>.tex`) and the MATLAB `correlations_<FT>.csv`
  use `|\zeta_j|`. `M_j` is invariant if the parameter axis is reversed.
  Signed `\zeta_j` changes sign, and that sign hid the comparison. Fig. 3
  already plotted `|\zeta|`. Pearson `\epsilon_0` against `|\zeta_0|` rises
  from 0.44 to 0.69, and `M_0` against `|\zeta_0|` from -0.35 to -0.58.
  Control-structure correlations stay weak. `margins_table_<FT>.csv` still
  stores signed `\zeta_j` and is bit-for-bit unchanged, as are the margins.

### Fixed

- `kosut.margin` and `kosut.threshold_time_bandwidth` (both engines) absorb
  `eps_0` by
  `F_{\mathrm{eff}} = \cos(\arccos \mathcal{F}_T - \arccos \mathcal{F}_0)`,
  as `kosut.effective_threshold`. Theorem 1 bounds fidelity to the achieved
  gate. The certificate is against the target. `arccos` of the fidelity is
  the angle between the Choi states, so the angles add. The old sum
  `F_T + eps_0` was not conservative. `absorption='additive'` and
  `--absorption additive` reproduce pre-1.0.1 numbers. Implied `M^K`
  shrinks. `docs/time-bandwidth-bound.md` and the README give the new
  comparison. `nominal_error` must lie in `[0, 1]` (`1 - eps_0` is a
  fidelity). Values outside that interval are rejected, not clamped. Both
  engines test the closed form and the collinear single-qubit rotation
  that saturates it. The layer is supplementary, outside
  `make reproduce-QRM-margins`, and no paper claim depends on it.
- In `kosut.margin` (both engines) the positive root of
  `a*m^2 + b*m = y^2` is `2 y^2 / (b + sqrt(b^2 + 4 a y^2))`. This avoids
  catastrophic cancellation for `a*y^2 << b^2`, where the structure nearly
  commutes with the nominal evolution, and drops the `a <= 0` branch.
- The Kosut margin is the constant structured-parameter case, not a
  supremum-norm time-varying margin. A sign-modulated trajectory inside the
  same budget can defeat the coherent averaging behind `Omega_avg`.
- With `margin_tol`, a safe sample advances the certified lower end only
  when `(F - F_T)/L_{\hat{H}}` covers the gap, or continuation bridges it.
  The bracket is the first boundary of the nominal safe component. The old
  bisection could promote a later safe island and report the inflated
  margin as `bracketed`. If continuation falls behind, `partial` is a
  rigorous bracket wider than `margin_tol`. The default path is unchanged.
  Refined case-study margins are bit-for-bit identical. Single-crossing
  rays stay `bracketed`.

## [1.0.0] - 2026-07-30

Initial release.

### Core

- Gate propagator and normalised gate fidelity. Sensitivity bound and
  Lipschitz constant `L_{\hat{H}}`. Differential sensitivity `\zeta`.
  One-dimensional robustness margin (Algorithm 1, plus optional solvers).
  GRAPE synthesis.
- Python is the reference. MATLAB and Octave are peers under `docs/api.md`,
  with cross-engine comparison and golden fixtures in `data/reference/`.
- Full reproduction of the three-qubit case study.

### Segment derivative

- `\partial U^{(k)}/\partial\mu` is a divided difference in the eigenbasis of
  piecewise-constant `H^{(k)}`, exact to roundoff. One eigendecomposition
  per interval makes `U^{(k)}` and the derivative exactly consistent.
  `propagator()` uses `expm`, so the two fidelity routes can differ at
  about `1e-15`.
- `method='quadrature'` (Gauss-Legendre) cross-checks the closed form.
  `n_quad` applies only there. `method='exact'` accepts `n_quad` and leaves
  it unused.

### Error control

As released, `docs/theory.md` classed each quantity as exact to roundoff or
certified. Two were approximated.

- **`M`.** Distance to an evaluated point with `F >= F_T`: a lower bound,
  conservative, never optimistic. `eta` is a fidelity band, not a margin
  band. Uncertainty in `\mu` is of order `\eta/|\zeta|` and grows without
  bound as `\zeta \to 0` (the flat, highly robust case). On the case study,
  `eta=1e-6` leaves about `5e-4` relative error in `M`. `margin_tol`
  refines until `(M_{\mathrm{upper}} - M)/M <= margin_tol`, about `1e-10`
  after 90 further fidelity evaluations. `MarginResult` carries `M_upper*`,
  `margin_uncertainty`, `reason_*` and `certificate` (`segment` for
  `algorithm1` and `lipschitz_*`; `endpoint` for `doubling` and
  `newton_probe`, which probe beyond the Lipschitz radius). Paper drivers
  use the default, so published tables are the `eta` values.
- **Kosut `w_dev`.** `\Omega_{\mathrm{avg}}^{\mathrm{dev}}` is a supremum
  over `t`. Sampling can only fall short, and a smaller `w_dev` makes the
  implied margin larger, so the residual is optimistic. The grid follows
  the Bohr bandwidth of the interaction-picture operator. Brent polishes
  candidate maxima. Sweeps stop at `dev_tol`. Certificates: a Lipschitz
  bound from `d\tilde{H}/ds = i[H, \tilde{H}]`, and an isospectral bracket
  `\|\tilde{H}(t)\| = \|\hat{H}^{(k)}\|`. The average
  `\langle\tilde{H}\rangle` uses the same divided difference, so `w_avg`
  is exact. `uncertainty_rates` accepts `n_quad` and leaves it unused.

### Conventions

- Result trees are named for the method (`results/lipschitz-margin-*`,
  `results/time-bandwidth-bound-*`). The only paper-aware part of the build
  is the `PAPER_*` block in the `Makefile`, with the `sync-paper-*` and
  `verify-paper-*` targets.
- `load_problem` returns `n_qubits` and `dim` (`2**n_qubits`) separately.
  `lipschitz_constant` expects the Hilbert-space dimension.
- Sources and docs are ASCII, with LaTeX-like maths. British spelling in
  prose. Identifiers stay as written. All three engines write CSV with LF.
- `data/controllers/` is a frozen ensemble from earlier optimisation runs.
  `optimize_controller` repeats the workflow, not that run. See `README.md`.

### Supplementary

- Kosut-Lidar-Rabitz time-bandwidth bound
  ([arXiv:2507.01215](https://arxiv.org/abs/2507.01215)), for a closed
  system with a purely coherent scalar perturbation:
  `python/src/qrobustness/kosut.py`, `matlab/+qrobustness/+kosut/`,
  `run_time_bandwidth_bound_comparison`,
  `scripts/compare_time_bandwidth_bound.py` and the
  `time-bandwidth-bound*` targets. Experimental, and outside
  `make reproduce-QRM-margins`. No paper claim depends on it. Agreement of
  the three engines is a consistency check, not an accuracy check.
  `docs/time-bandwidth-bound.md` records the specialisation, the caveats
  and the numerical accuracy.

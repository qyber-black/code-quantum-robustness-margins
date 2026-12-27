# API reference

Python is the reference implementation (`import qrobustness`). MATLAB and
Octave provide the peer package `+qrobustness` with the same names, inputs,
and outputs. A Python dataclass is a struct in the peer. The papers hold the
mathematics and the results. The symbols below come from the papers.

## Conventions

- Units with hbar = 1; dense complex matrices; Hamiltonians Hermitian.
- Piecewise-constant controls on tau intervals of length Delta = t_f/tau;
  `H_list` is the list of interval Hamiltonians H^(k), `dt` is Delta.
- Propagator U(t_f) = U^(tau) ... U^(1), U^(k) = exp(-i Delta H^(k)).
- Gate fidelity F = |Tr(U_f^dagger U)|/N (trace amplitude); `FT` is the
  threshold F_T. Process fidelity F^pro = F^2 for unitaries.
- A structure is a list `Hhat_list` (or `dH_list`) of interval
  perturbations \hat H^(k); the perturbed generator is H^(k) + mu \hat H^(k).
- Open systems use column-stacked superoperators.

## Defaults

| Symbol | Argument | Default |
| :--- | :--- | :--- |
| F_T | `FT` | none (drivers use 0.999) |
| eta (continuation band) | `eta` | `1e-6` |
| eps (relative bracket tolerance) | `margin_tol` | `None` (no bracket) |
| eps_num (evaluation band) | `eval_tol` | `0` |
| K_max (continuation steps per ray) | `k_max` | `10000` |
| Omega (admissible ray interval) | `omega` | `(-inf, inf)` |

## Margins: `iterative_margin`

`iterative_margin(fidelity_fn, L, FT, mu0=0, eta=1e-6, omega=(-inf, inf),
k_max=10000, method="algorithm1", root_solver="toms748", zeta_fn=None,
return_diagnostics=False, margin_tol=None, safe_radius_fn=None,
eval_tol=0, safe_radius_at_fn=None)` returns a `MarginResult`.

Along each ray from `mu0` the continuation steps by the safe radius.
The default radius is (F - F_T)/L. `safe_radius_fn` supplies another, for
example the angular radius. `safe_radius_at_fn(F, mu)` also receives the
centre, so a certificate can be recomputed there (the sensitivity-aware
Choi bound or the input-specific Lindblad gauge); its radius must cover
the admissible part of [mu - r, mu + r]. The walk stops when the fidelity surplus is
below `eta`. With `margin_tol` it then searches outward for an unsafe point
and refines the bracket [M, M_upper]. With `eval_tol = 0`, a point is safe when F >= F_T. With `eval_tol > 0`, a
point is safe only when F > F_T + eval_tol. The continuation and the bracket
use that same test. A point is unsafe only if F < F_T - eval_tol. A point
between those bounds is unresolved. With `eval_tol > 0` every safe radius
is taken at F - eval_tol, the lowest fidelity the evaluation allows.

| `method` | step | overshoot polish | certificate |
| :--- | :--- | :--- | :--- |
| `algorithm1` (default) | safe radius | bisection | segment |
| `lipschitz_brent`, `lipschitz_toms748` | safe radius | Brent / TOMS748 | segment |
| `doubling` | geometric probe | `root_solver` | endpoint |
| `newton_probe` | Newton probe via `zeta_fn` | `root_solver` | endpoint |

`MarginResult` fields:

| field | meaning |
| :--- | :--- |
| `M_minus`, `M_plus`, `M` | certified margins per ray and their minimum (lower bounds) |
| `mu_minus`, `mu_plus` | end points of the continuation |
| `status_minus`, `status_plus` | continuation stop: `eta_band`, `domain_truncated` (margin is at least the distance to the edge of `omega`), `iteration_limit`, `stalled` (no safe point beyond the last; possible with `eval_tol > 0`) |
| `M_upper_minus`, `M_upper_plus`, `M_upper` | evaluated unsafe witnesses (`inf` if none) |
| `margin_uncertainty` | `M_upper - M` |
| `reason_minus`, `reason_plus` | bracket outcome: `bracketed` (width <= eps), `partial` (valid bracket, wider), `unresolved` (an in-band probe stopped refinement), `boundary` (edge of `omega` reached while safe), `exhausted` (no unsafe point found), `zero_gauge` (direction leaves the dynamics unchanged) |
| `n_unresolved` | probes inside the evaluation band |
| `certificate` | `segment` or `endpoint` |
| `converged_*`, `safeguard_*` | continuation converged; overshoot polish was needed |
| `n_evals`, `n_evals_minus`, `n_evals_plus`, `n_steps` | with `return_diagnostics`: evaluations in total (both rays plus `mu0`), per ray, and continuation steps |

The paper statuses correspond as follows: resolved = `bracketed`;
lower certificate only = `boundary`, `exhausted`, `zero_gauge`;
unresolved = `unresolved`; `partial` is a valid bracket wider than eps.

## Modules

Functions marked (s) are reached through their submodule
(`qrobustness.states`, `qrobustness.openstates`, `qrobustness.kosut`,
`qrobustness.berberich`, `qrobustness.paulisum`); the package also
exports every other function at package level.

### `core`

| function | in | out |
| :--- | :--- | :--- |
| `propagator(H_list, dt)` | interval Hamiltonians | U(t_f) |
| `gate_fidelity(U, Uf)` | unitaries | F |
| `lipschitz_constant(FT, N, C_H)` | F_T, dimension N, C_{\hat H} | L = B_T C_{\hat H}, B_T = sqrt((1 - F_T^2)/N) |
| `traceless(Hhat)` | matrix | traceless part |
| `structure_constant(kind, Hhat, dt, tau, controls=None)` | `kind` "drift" or "control" | C_{\hat H} of the centred structure |
| `perturbed_hamiltonians`, `dH_structure`, `make_fidelity_fn` | QRM case-study model (H0, H1, H2, u1, u2) | perturbed H_list, structure list, F(mu) |
| `differential_sensitivity(H_list, dH_list, dt, Uf, n_quad=32, method="exact")` | structure at the evaluation point | zeta = dF/dmu; `method="quadrature"` uses `n_quad` Gauss-Legendre nodes |
| `segment_eig`, `segment_propagator`, `dU_dmu_exact`, `dU_dmu_integral`, `gauss_legendre_01` | interval data | per-interval propagator and derivative |
| `iterative_margin(...)` | see above | `MarginResult` |
| `fidelity_vs_delta(fidelity_fn, delta_grid)` | grid | (grid, F) for plots |
| `load_problem(path)`, `load_controllers(path, max_error=1e-4)` | MAT file, controller CSV | dict `H0, H1, H2, Uf, n_qubits, dim`; list of controllers with eps_0 <= `max_error` |

### `multiparam`

| function | out |
| :--- | :--- |
| `structure_constants(specs, dt, tau, FT, N)` | (C_j, L_j) for specs `("drift", H)` / `("control", H, u)` |
| `safe_polytope(centre, L, F, FT)` | `SafePolytope` sum_j L_j \|x_j\| <= F - F_T (`axis_radii`, `inradius_l2`, `inradius_linf`, `contains`, `boundary_point`) |
| `joint_gauge(Hhat_lists, dt)` | `JointGauge`: C_joint(x) = Delta sum_k sqrt(x^T P^(k) x) (`C`, `L_dir`, `contains`, `boundary_radius`, `inradius_certified`) |
| `angular_gauge(Hhat_lists, dt)` | `AngularGauge`: C^stat_FS(x) = Delta sum_k sqrt(x^T Q^(k) x), budget arccos F_T - arccos F (`C`, `budget`, `contains`, `boundary_radius`, `inradius_certified`) |
| `directional_margin(fidelity_fn, L, FT, d, mu0=None, L_dir=None, angular_gauge=None, build_H_list=None, Hhat_lists=None, dt=None, chord_q=8, **kw)` | `MarginResult` along mu0 + s d; with `angular_gauge` it steps by the angular radius; with `build_H_list` it recomputes the sensitivity-aware bound at each centre |
| `chord_radius_fn(build_H_list, Hhat_lists, dt, mu0, d, FT, q=8)` | radius(F, s): the larger of the path and sensitivity-aware radii at the centre mu0 + s d |
| `make_multiparam_fidelity_fn`, `make_ray_fn` | F(mu) on the joint model, F(s) on a ray |
| `axis_directions(p)`, `diagonal_directions(p)`, `sphere_directions(p, n, seed)` | direction designs |
| `SafeUnion` | union of certified polytopes |

### Numerical status of static gauge results

`C`, `contains`, the radii and the inradii estimate mathematical bounds in
floating point. Use them to locate candidates. To verify a static displacement
with a joint or angular gauge, compare `g.cost_upper(x)` (MATLAB and Octave
`qrobustness.lengthspace.path_gauge_upper(g, x)`) with an independently
enclosed **lower** bound on the corresponding cost budget. For an angular
gauge this is the remaining Choi angle. For a joint gauge divide the
amplitude surplus by an upper bound on the threshold slope per unit
unnormalised Frobenius cost. An overlap between the bounds is inconclusive.

The upper bound assumes finite Hermitian binary64 matrices, real binary64
offsets and duration, nearest rounding and gradual underflow. It encloses
the combined operator component by component, then rounds the squared norm,
square root and time sum outwards. It covers the stored inputs. Model
uncertainty and nominal fidelity error need separate bounds. The ordinary
directional estimate also returns to the operators near Gram cancellation.
A bare Gram matrix cannot resolve a numerical null direction.

### `lengthspace`

`interval_grams(Hhat_lists, make_traceless=False, normalise=False)` (P^(k);
Q^(k) with both flags), `angle_budget(F0, FT)` (arccos F_T - arccos F_0),
`margin_from(budget, speed)` (budget/speed, `inf` at zero speed),
`refine(H_list, Hhat_list, q)` (q-fold interval refinement), `PathGauge`,
`traceless`. For the sensitivity-aware (chord) bound along a static ray,
`static_chord_coefficients(generators, durations)` returns the path
coefficient, the first-order endpoint coefficient `a` and the commutator
coefficient `b` for interaction-picture generators that are constant on
each interval, and `quadratic_radius(a, b, budget)` returns the largest `r`
with `a r + b r^2 <= budget`. Both use floating point; the interval version
is `static_chord_check` in `scripts/xqrm_enclosures.py`. For a general
piecewise-constant nominal, `chord_ray_coefficients(H_list, Hhat_lists, dt,
d, q=8)` returns `ChordCoefficients` (`path`, `a`, `b`, `correction`,
`radius(budget)`); the commutator integral is bounded on `q` pieces per
interval by the midpoint value plus a slope term, and `correction` is that
added part. `interaction_pieces(H_list, Hhat_lists, dt, q)` gives the
interaction-picture structures on those pieces.

### `paulisum` (s)

This module computes Gram data and separable weights of Hermitian Pauli sums
from their coefficients, with no `2^n` matrix. A Pauli sum is a dict from a label over
`IXYZ` (qubit 1 leftmost, the most significant tensor factor) to a real
coefficient; the MATLAB peer uses a struct with `labels` and `coeffs`.
Since Tr(P_a P_b)/N = delta_ab, Q_ij = Re Tr(Hbar_i Hbar_j)/N is the sum of
c_ia c_ja over the common non-identity labels.

| function | out |
| :--- | :--- |
| `pauli_sum(labels, coeffs)` | canonical sum: repeated labels added, zeros dropped, sorted |
| `scaled(op, c)`, `traceless_part(op)` | c op; op without the identity string |
| `choi_speed(op)` | \|\|Hbar\|\|_F/sqrt(N) = sqrt(sum_{a != I} c_a^2) |
| `half_spread_bound(op)` | (sum_{a != I} \|c_a\|, exact): an upper bound on \|\|H\|\|_c, equal to it for at most one non-identity string |
| `gram(ops)`, `interval_grams(op_lists)` | Q for p sums; Q^(k) per interval, as `lengthspace.interval_grams(..., True, True)` on the matrices; pass to `PathGauge` |
| `separable_weights(op_lists, dt)` | (w, s, exact): Choi weights, half-spread upper bounds, and where s_j is exact |
| `gram_cost(op_lists)` | label lookups, coefficient products, Gram entries, terms and numbers stored by `interval_grams` |
| `to_matrix(op, n=None)` | dense matrix, for validation on small n |

The joint half-spread of a sum needs its extreme eigenvalues and is not
computed here. The budget is also omitted, because it needs F(U_0) or F_wc(U_0).

### `timevarying`

| function | out |
| :--- | :--- |
| `uniform_margin(L, F, FT)` | r_0 = (F - F_T)/sum L_j |
| `fs_margin(Hhat_list, dt, F0, FT, r0=0)` | `FSMargin`: speed s, theta_0, r_FS |
| `fs_margin_joint(Hhat_lists, dt, F0, FT)` | trajectory box gauge (vertex and separable) |
| `tv_fidelity_and_gradient(H_list, Hhat_list, delta, dt, Uf)` | F[delta] and its gradient for a piecewise-constant trajectory |
| `adversarial_fidelity(H_list, Hhat_list, dt, Uf, m, ...)` | smallest fidelity found, the trajectory, and the number of fidelity evaluations |
| `toggling_frame_integral(H_list, dHhat_list, dt)` | toggling-frame integral of a structure |
| `chord_box(H_list, Hhat_lists, dt, m, q=8, grid_n=None, max_grid=200000)` | `ChordBox`: A_tv from the dual supremum on a certified sphere grid (`A_dual`, qubit-sized) and from the Gram double integral (`A_gram`, any N), B_tv, the path box gauge; `bound()` and `radius(budget)` for the scaled box |
| `traceless_hermitian_basis(N)` | orthonormal basis used by the dual grid |
| `adversarial_upper_bound(H_list, Hhat_list, dt, Uf, FT, r0, m_hi, rel_tol=0.01, seed=None, n_starts=4, starts="legacy", maxiter=200)` | `TVBracket` [r_0, m_adv]; `n_evals` counts fidelity evaluations; m_adv is a found violating budget (heuristic search), not a certificate |

### `adversary` (s)

This module returns upper ends of the uniform time-varying margin M_tv: explicit
piecewise-constant waveforms whose fidelity is below F_T, in the average
case and in the worst case over input states. The search is deterministic (no random
starts), so the MATLAB/Octave peer `+adversary` takes the same decisions;
`scripts/run_adversarial_witnesses.py` runs it on the three ensembles and
`scripts/certify_witnesses.py enclose-trajectories` encloses the result.

| function | out |
| :--- | :--- |
| `trajectory_value(H_list, S_list, delta, dt, Uf, case="avg")` | `(F, psi)`: trace amplitude, or (`case="wc"`) the worst-case value at the arc state and that state |
| `trajectory_value_and_gradient(...)` | `(F, g, psi)`; in the worst case the gradient at the fixed arc state, which is the gradient of cos(L/2) where the arc ends are simple |
| `arc_state(W)` | worst-case value and minimising state (sum of the Schur vectors at the ends of the shortest arc) of a unitary W |
| `sensitivity_gram(H_list, S_list, dt)` | toggling-frame Gram matrix Re Tr(Abar_k Abar_l)/N at delta = 0 |
| `witness_directions(g0, gram, n_gram=2, n_square=6)` | fixed sign directions: first-order vertex, constants, Gram eigenvector signs, square waves with j sign changes |
| `descend_box(fun, x0, m, target, maxiter=100)` | projected gradient descent with Armijo backtracking on [-m, m]^tau |
| `ray_crossing(value, x, target, steps=50)` | violating end of the bisected crossing along the ray of x |
| `trajectory_witness(H_list, S_list, dt, Uf, FT, case="avg", *, m_cap=1, rel_tol=5e-3, maxiter=100, margin=1e-10, warm=None, n_gram=2, n_square=6, gram=None)` | `TrajectoryWitness`: `found`, `m_adv` = max_k abs(delta_k), `F_adv`, `delta`, `psi`, `m_ray`, `m_const`, `start`, `levels`, `evaluations`, `F0`; a floating proposal, enclosed separately |

### `lindblad`

Builders `hamiltonian_superop`, `dissipator`, `generator(H, Vs, gammas)`,
`channel(G_list, dt)`, `unitary_superop`; `process_fidelity`,
`average_gate_fidelity`; `frechet_derivative(G, E, dt)`; Choi
`choi_matrix`, `superop_from_choi`, `choi_roundtrip_exact`; diamond norms
`diamond_norm(S, solver)` (SDP, needs `qrobustness[open]`),
`diamond_norm_free(S)` (no solver), `common_rate_local_dnorm(n)` (2n for
common-rate local dephasing and amplitude damping),
`hamiltonian_part(S)` / `hamiltonian_dnorm(S)` (Rump-verified
lambda_max - lambda_min for -i[B, .]), `local_ops`, `local_dephasing_ops`.
Each diamond-norm function returns a `DiamondNorm` whose
`value_certified` is a verified upper bound; a failed verification raises
`VerificationFailure`. Margins: `open_structure_constants(G_structs, dt)`
(C^op_j, L^op_j; `dt` is a scalar or one length per interval), `make_open_fidelity_fn`, `open_margin(fidelity_fn, L,
FT_pro, omega=(0, inf))` (F_T^pro = F_T^2). Input-specific gauge:
`input_gauge(G_list, Ghat_lists, dt, x=None, m=None, rho0=None, q=8,
amplification=1, dnorm=None, nominal_amplification=None)` (`InputGauge`: a floating-point upper estimate on
(1/2) int \|\|(G_delta - G_0)(rho_0(t))\|\|_1 dt for a static displacement or
a trajectory box, Choi input by default). `amplification` bounds the perturbed
backward propagators. `nominal_amplification` independently bounds nominal
forward propagation (use 1 for a CPTP nominal). If it is omitted the
midpoint input and its velocity give a local exponential bound for the
quadrature remainder. The implementation keeps the smaller of the midpoint bound and
a diamond-norm estimate made with the same norm upper bounds.
`input_radius_fn(build_G_list,
Ghat_lists, dt, mu0, d, FT, ...)` (radius(F, s) recomputed at each
centre). Time-local: `integrated_negativity(rates, dt, jump_norms=None)` (Gamma)
weights the negative rates by the squared spectral-norm upper bounds of the
fixed jumps. Omitting the norms assumes they are all at most one.
`time_local_factor(Gamma)` returns exp(2 Gamma). As an option,
`integrated_amplification(L_list, dt)` returns (1/2) int mu(L(t)) dt for use as
Gamma, with the logarithmic norm mu of the generator in the diamond norm. It does
not depend on the choice of the jumps, which may change in time and need no norm
bound. `amplification_rate(L, solver)` (`AmplificationRate`: verified upper bound
`value` on mu(L), solver optimum `raw`, feasible matrix `X`) solves the SDP and
needs `qrobustness[open]`. Coherence times
`dephasing_time`, `relaxation_time`, `coherence_time`, `rates_from_times`.

### `states` (s) and `openstates` (s)

`half_spread(H, basis=None)` (||X||_c), `state_speed(Hhat_list, dt)` (C^st),
`state_speed_joint(Hhat_lists, dt, x)`, `propagate_state`, `state_fidelity`
(f = \|<chi\|psi>\|), `fs_angle`, `state_lipschitz_constant(FT, C)`,
`state_angular_margin(fidelity_fn, C, FT, angular=True, **kw)`,
`trajectory_radius(budget, speed)`; preparation:
`nondegenerate_eigenvector(H, index=0, symmetry=None)` (state, eigenvalue, gap gamma),
`preparation_speed(dH, psi0, gap, bound="sigma", basis=None)` (sigma/gamma or
\|\|dH\|\|_c/gamma, a bound on C_prep), `gapped_preparation_radius(budget, gap,
prep_spread, evolution_speed=0)`, and without an eigenvector branch
`eigen_link_angle(phi, H_next, index=0, mu=None, symmetry=None)` (two-point
arcsin(min(1, \|\|(H' - mu) phi\|\| / g)) bound) and
`preparation_chain_angle(H_preps, index=0, phi0=None, symmetry=None)` (sum over a chain).
Symmetry sectors: `symmetry_sector(H, symmetry, index=0)` returns an
orthonormal basis W of the eigenspace of a Hermitian symmetry S (commuting
with H) that holds level `index` of H, and that level within W' H W;
`restrict_to_sector(A, W)` returns W' A W after checking that A leaves the
range of W invariant. With `symmetry` (or `basis` for a half-spread) the gap,
spread and link bounds are those of the sector, which an eigenvector does
not leave when S also commutes with the derivative; the default is the whole
space.
Open: `open_speed(Ghat_list, dt, norm=None, exact_hamiltonian=False,
amplification=1)` (D, times exp(2 Gamma) for signed rates), `evolve_density`, `trace_distance`,
`open_state_fidelity_margin(fidelity_fn, D, FT, omega)`.

### Comparison bounds: `kosut` (s) and `berberich` (s)

`kosut.uncertainty_rates(H_list, dH_list, dt, ..., centred=False,
gram_pieces=8, dual_grid=64, shift=None)` (`UncertaintyRates`: w_unc, w_avg, w_dev per
unit delta, with the w_dev error-control fields; `n_quad` is accepted and
ignored). `centred=True` applies the theorem to `Hhat^(k) - c_k I`
(`spectral_centre`, `centre_structures`; a scalar shift is a global phase),
so w_unc is the largest half-spread, and sets `w_avg_traj` to the smallest
of `w_avg_traj_tri` (triangle), `w_avg_traj_gram` (`trajectory_gram_bound`,
spectral norm through `sqrt((N-1)/N) ||.||_F` of the traceless part plus the
trace part, or `||.||_F`) and, for a qubit, `w_avg_traj_dual`
(`trajectory_dual_bound`: exact interval integrals on a cube-face grid,
certified by the convex-hull factor `1/cos(rho)`; `w_avg_traj_dual_lo` is the
grid maximum). `shift=d` subtracts `d I` (after centring) and enables the
same trajectory bounds; a constant shift leaves w_dev unchanged.
`kosut.shifted_rates(H_list, dH_list, dt, FT, nominal_error, absorption)`
returns `{'constant': rates, 'trajectory': rates}` at the scalar shift that
maximises each margin (`shift`, `shift_family` set), searched on the explicit
`ShiftModel` (`shift_model`, `choose_shift`, `maximise_scalar`,
`time_averaged_structure`) and never worse than `d = 0` or the centring.
`kosut.klr_radius_fn(build_H_list, dH_list, dt, FT)` gives the KLR radius
recomputed at each centre for `iterative_margin(safe_radius_at_fn=...)`.

The trajectory margin `margin(..., uncertainty="trajectory")` is a LOWER
end of M^K_tv: `w_avg_traj` and `w_dev_traj = w_unc + w_avg_traj` are upper
bounds on the measures of the box `|delta(t)| <= 1`.
`kosut.trajectory_margin_bracket(H_list, dH_list, dt, FT, nominal_error)`
(`trajectory_margin_brackets` for several nominal errors, sharing the shift
models) returns a `TrajectoryBracket`: `lo` (that lower end, as
`shifted_rates` gives it) and `hi`, an UPPER bound on the radius that
Theorem 1 certifies with the exact measures, for every constant shift of
both shift families (`hi_at_shift` at the lower end's shift alone). For a
sign pattern e(t) = +-1 and unit vectors w it bounds Omega_avg(e) =
||X_e||_2 >= |<w|X_e|w>| and, flipping e on a vanishing piece,
Omega_dev(e) >= |<w|A(t)|w> - d| + |<w|X_e|w>|; the quadratic forms are
exact on pieces (`TrajectoryPieces`, `trajectory_pieces`, the pieces per
interval from `trajectory_piece_count`). The sign pattern comes from a
deterministic alternating ascent (`trajectory_ascent`, `trajectory_starts`,
`trajectory_best`, `trajectory_refined`), the deviation vectors from the
largest `||s (A(t_j) - d) - X_e||` (`trajectory_dev_vectors`), and the
candidates (`sign_candidate`, `one_candidate`, `TrajectoryCandidate`) give
`TrajectoryUpperModel`, whose supremum over shifts `trajectory_sup` bounds
by cell bisection (`ShiftSupremum`; `trajectory_upper_model` builds one
family). `uncertainty_rates(..., traj_lower=True)` adds the lower bounds
`w_avg_traj_lo`, `w_dev_traj_lo` (and `traj_vector`, `traj_pieces`) at its
own shift, and `margin_upper(rates, FT, nominal_error)` is the upper end
there.
The default keeps the raw structure and the triangle bound,
as the QRM tables use it; `time_bandwidth`, `fidelity_bound`,
`fidelity_bound_at`, `effective_threshold(FT, nominal_error, absorption)`,
`threshold_time_bandwidth`, `margin(rates, FT, nominal_error=0,
absorption="angular", uncertainty="constant")` (M^K; `"trajectory"` gives
M^{K,tri}_tv; package-level alias `kosut_margin`). `absorption="additive"`
is kept for the QRM tables and is not a sufficient condition.
`berberich.margin(H_list, dH_list, dt, FT, nominal_error=0,
uncertainty="independent", rates=None, centred=False)` (`centred=True`: the
centred structures, w_k the half-spread; `rates` must match) (`BerberichMargin`: M^B_tv for
`"independent"`, M^B for `"systematic"`; `"systematic"` raises when the
Magnus condition fails). This is the interval-wise specialisation (each
commutator bounded by `2 ||G_j|| ||G_k||`, the averaged term by the triangle
inequality).

The full circuit bound, arXiv:2509.08481v2 Theorem 2.1, Eq. (11), with the
control intervals as gates: `F(Ubar, U) = |Tr(Ubar' U)/d|^2 >= 1 - X^2`,
`X = (1/2) sum_j ||sum_(k>j) [G_j, G_k]||_2 + ||sum_j G_j||_2`, with the
interaction generators `G_k = Vbar_k' (i log W_k) Vbar_k` of the interval
error unitaries `W_k = Ubar_k' U_k`. A scalar shift of each `G_k` is a
global phase, so the last term is taken at its optimum, the half-spread.
`berberich.interval_error_generators(H_list, dH_list, dt, x)` (principal
logarithm at a constant offset; returns the largest eigenphase too),
`circuit_terms(G_list)` (`(C, s)`), `circuit_angle(C, s, form)`,
`circuit_certifies(C, s, budget, form)`. Forms: `"trace"` is the theorem as
stated, `C + s <= sin(beta)`; `"spectral"` follows from its proof (the proof
bounds `||R - I||_2`, not `log R`: Bauer-Fike against `exp(-i sum_j G_j)`
puts the eigenphases of the interaction unitary in an arc of half-width
`s + 2 asin(C/2)`), `s + 2 asin(C/2) <= beta`, which bounds the worst case
over input states and, since `F >= F_wc`, the trace amplitude as well.
`beta = arccos F_T - arccos F_0` (angular absorption). Static class:
`circuit_static_margin(H_list, dH_list, dt, budget, form="trace", grid=128,
rel_tol=1e-12, max_steps=20000)` (`CircuitStaticMargin`: `m`, `m_plus`,
`m_minus`, `n_evals`, `max_phase`, `resolved`), the first crossing of the
exact bound on a relative grid on both rays, then bisected; floating point.
Trajectory class `|delta(t)| <= m`: `circuit_trajectory_coefficients(H_list,
dH_list, dt, q=8)` (`CircuitTrajectory`: per-interval half-spreads `w`,
`||[H, Hhat]||_2`, within-interval remainder coefficients `rho`, window
Gram bounds `a_suffix`; `terms(m)`, `certifies`, `margin(budget, form)`;
function forms `circuit_trajectory_terms`, `circuit_trajectory_margin`), a
relaxation that keeps the first-order term of each generator, bounds its
remainder by `kappa(phi) m^2 rho_k` and the suffix sums by window Gram
bounds; never weaker than the interval-wise form. The derivation is in the
`CircuitTrajectory` docstring. MATLAB/Octave peers in `+berberich` with the
same names.

### `synthesis`, `optimize`, `verify`, `plotting`

`synthesis.grape`, `grape_ensemble`, `grape_robust` (L-BFGS-B GRAPE with
seeded standard-normal initialisation; `GrapeResult`),
`fidelity_and_control_gradient`. `optimize.optimize_controller`,
`fidelity_and_gradient`, `pack_controls`, `unpack_controls` (QRM workflow;
the peer runs the same seeded L-BFGS-B). `verify.check_*` (numerical checks of each
certified inequality; `CheckReport` with probes, minimum slack, tolerance,
arg-min), `unitarity_defect`, `fidelity_cross_check`. `plotting`: the QRM
figures (`plot_margins_vs_index`, `plot_margins_vs_sensitivity`,
`plot_fidelity_error_sweeps`, `log10_axis`, `apply_plot_style`,
`save_fig`; needs `qrobustness[plot]`). `ylim` is optional. Omitted, the
historical limits stay when every positive point lies inside them, and
widen when a point falls outside.

## Accuracy classes

| quantity | class |
| :--- | :--- |
| propagators, fidelities, structure constants, Grams, gauges, r_0, r_FS, w_unc, w_avg | exact to roundoff (closed form) |
| zeta (`method="exact"`) | exact to roundoff (divided difference) |
| M | certified lower bound; without `margin_tol` its relative error is of order eta/\|zeta\| |
| [M, M_upper] | bracket refined to `margin_tol` when reason is `bracketed` |
| w_dev | sampled supremum with two certificates; residual error optimistic |
| diamond norms (`value_certified`) | verified upper bound of the represented superoperator |
| m_adv, adversarial minima | numerically validated witnesses of a heuristic search |

## Paper symbols and code names

| paper | code |
| :--- | :--- |
| F_T, F_T^pro | `FT`, `FT_pro` |
| C_{\hat H}, B_T, L = B_T C | `structure_constant`, inside `lipschitz_constant`, `lipschitz_constant` |
| C_j, L_j | `structure_constants` |
| C_joint, L_dir, P^(k) | `JointGauge.C`, `JointGauge.L_dir`, `interval_grams(make_traceless=True)` |
| C^stat_FS, Q^(k) | `AngularGauge.C`, `interval_grams(make_traceless=True, normalise=True)` |
| s_j, theta_0, r_0, r_FS | `FSMargin.speed`, `theta_0`, `r0`, `r_fs` |
| M, M_upper, M_const, m_adv | `MarginResult.M`, `M_upper`, CSV `M_const`, `TVBracket.m_adv` |
| eps, eta, eps_num | `margin_tol`, `eta`, `eval_tol` |
| C^op_j = L^op_j, D | `open_structure_constants`, `open_speed` |
| \|\|X\|\|_c, C^st, C_prep bound, gamma (gap) | `half_spread`, `state_speed`, `preparation_speed`, `nondegenerate_eigenvector` |
| a(d), b(d), A_tv, B_tv (sensitivity-aware bound) | `chord_ray_coefficients`, `ChordBox.A`, `ChordBox.B` |
| (1/2) int \|\|Y(t)\|\|_1 (input-specific gauge), Gamma, exp(2 Gamma) | `input_gauge`, `integrated_negativity`, `time_local_factor` |
| mu(L) (logarithmic norm), (1/2) int mu(L(t)) dt in place of Gamma | `amplification_rate`, `integrated_amplification` |
| preparation chain arcsin(min(1, \|\|(H' - mu I) phi\|\|/g)) | `eigen_link_angle`, `preparation_chain_angle` |
| w_unc, w_avg, w_dev, \bar w | `UncertaintyRates.w_unc`, `w_avg`, `w_dev`, `w_avg_traj` |
| M^K, M^{K,tri}_tv | `kosut.margin(uncertainty="constant")`, `uncertainty="trajectory"` |
| M^B, M^B_tv | `berberich.margin(uncertainty="systematic")`, `uncertainty="independent"` |
| full circuit bound (C, s), static and trajectory margins | `berberich.circuit_terms`, `circuit_static_margin`, `circuit_trajectory_coefficients` |

## MATLAB and Octave

The peer covers `core`, `multiparam`, `lengthspace`, `timevarying`,
`lindblad` (diamond norm solver-free under the plain name `diamond_norm`
and under `diamond_norm_free`; Python's SDP `diamond_norm` has no peer, so
`open_structure_constants` uses the solver-free bound), `states`,
`openstates`, `kosut`,
`berberich`, `paulisum`, `adversary`, `optimize`, `synthesis` (`+synthesis`),
`verify` (`+verify`, `check_report` for `CheckReport`), the random-start
adversarial search in `timevarying` (`adversarial_fidelity`,
`adversarial_upper_bound`, `tv_fidelity_and_gradient`,
`toggling_frame_integral`) and `plotting`. Two peers stand in for
libraries: `+nprandom` draws `numpy.random.default_rng(seed)`'s stream bit
for bit (`default_rng`, `random`, `uniform`, `standard_normal`, `integers`,
`choice`; the generator is a struct passed in and returned) and `lbfgsb`
follows SciPy's `minimize(method='L-BFGS-B')` iterates to rounding, so seeded
peers start from and reach the same points.
Peers use structs rather than `classdef`, so they run unchanged under
both engines. A Python object whose methods take a shift or a budget is a
struct with a handle where a method is needed (`kosut.gram_model` and
`dual_model` carry `value`, called as `model.value(d)`) or a function of
the struct (`berberich.circuit_trajectory_margin(tr, budget, form)` for
`CircuitTrajectory.margin`); other methods are functions named after the
struct (`safe_union_add`, `joint_gauge_contains`, `chord_box_radius`), and
the accessors of `kosut.ShiftModel` (`norms`, `w_unc`, `w_avg`,
`w_avg_traj`, `interval`) are evaluated where they are used. Every public function of
`python/src/qrobustness` has a peer of the same name (under that name the
SDP `diamond_norm` is the solver-free bound), except `amplification_rate` and
`integrated_amplification`, which need an SDP solver, and every experiment driver
`scripts/run_*.py` has a peer in `matlab/examples/`; the Arb enclosures
(`scripts/certify_*.py`, `xqrm_*`) remain Python only.

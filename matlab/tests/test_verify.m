% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_verify()
%TEST_VERIFY qrobustness.verify reproduces the Python reference checks.
%   Values from python/tests/test_verify_reference.py.
%   NumPy-stream probes (qrobustness.nprandom): counts, arg-min indices
%   and random trajectories agree exactly.
%   LAPACK slacks held to 1e-12; central-difference slope to 1e-9
%   (rounding over step 5e-6); adversarial minimum to 1e-10 (L-BFGS-B
%   stopping point).

    tol = 1e-12;
    r = qrobustness.verify.check_metric_triangle(2, 20, 3);
    check(r, 20, 12, 0.17471723656291194, tol);
    r = qrobustness.verify.check_metric_triangle(4, 10, 5);
    check(r, 10, 5, 1.0476278677160709, tol);
    r = qrobustness.verify.check_absorption(0.999, 2, 20, 2);
    check(r, 20, 11, 1.694168751489311e-4, tol);
    r = qrobustness.verify.check_absorption(0.99, 4, 10, 7);
    check(r, 10, 1, 0.005845884972911275, tol);
    assert(r.passed, 'absorption passes');

    g = qrobustness.nprandom.default_rng(11);
    got = cell(1, 6);
    for i = 1:6
        [got{i}, g] = qrobustness.verify.rand_traj(g, 8, 0.5);
    end
    assert(got{1}(2) == 0.10149835762335746, 'uniform trajectory');
    assert(got{2}(8) == 0.17036058410248378, 'uniform trajectory');
    assert(isequal(got{3}.', [0.5 * ones(1, 7), -0.5]), 'sign trajectory');
    assert(got{4}(3) == -0.1467251449395519, 'uniform trajectory');
    assert(isequal(got{5}.', [0, 0, 0, -0.5, 0, -0.5, 0, 0]), 'sparse trajectory');
    assert(isequal(got{6}.', [0, 0, -0.5, 0, 0, 0, -0.5, 0]), 'sparse trajectory');

    X = [0, 1; 1, 0];
    Z = diag([1, -1]);
    tau = 6;
    dt = 0.25;
    u = qrobustness.verify.np_linspace(-1, 1.3, tau);
    H = cell(1, tau);
    dH1 = cell(1, tau);
    dH2 = cell(1, tau);
    for k = 1:tau
        H{k} = pi / 2 * X + u(k) * Z;
        dH1{k} = Z;
        dH2{k} = u(k) * X;
    end
    Uf = qrobustness.propagator(H, dt);
    L = [0.3; 0.5];
    fn = @(mu) qrobustness.verify.trajectory_fidelity(H, {dH1, dH2}, ...
        {mu(1) * ones(1, tau), mu(2) * ones(1, tau)}, dt, Uf);
    r = qrobustness.verify.check_polytope(fn, L, 1.0, 0.99, 12, 4);
    check(r, 12, [], 0.009861752512923538, tol);
    r = qrobustness.verify.check_lipschitz_pairs(H, {dH1, dH2}, dt, Uf, L, 0.9, 0.05, 10, 6);
    check(r, 10, 1, 0.0337948617813818, tol);
    r = qrobustness.verify.check_tv_slope(H, {dH1, dH2}, dt, Uf, L, 0.9, 0.05, 5, 3, 8);
    check(r, 15, [2, 2], 0.6119918051602178, 1e-9);
    assert(abs(r.details.max_fraction_of_bound - 0.04396037416032339) <= 1e-9, 'slope fraction');
    r = qrobustness.verify.check_fs_angle(H, dH1, dt, 0.05, 0.7, 10, 3, 9);
    check(r, 10, 0, 0.007545480468928108, tol);
    r = qrobustness.verify.check_constant_margin(@(m) fn([m; 0]), 0.1, 0.99, 11);
    check(r, 11, 0.1, 0.008699654330346251, tol);
    r = qrobustness.verify.check_trajectory_certificate(H, dH1, dt, Uf, 0.99, 0.05, ...
        'refinements', [1, 2], 'n_starts', 3, 'maxiter', 50, 'n_random', 5, 'seed', 12);
    check(r, 12, 'adversary_x2', 0.008581136384649746, 1e-10);
    assert(r.tol > 0 && r.tol < 1e-12, 'trajectory tolerance is a rounding allowance');

    empty = qrobustness.verify.check_report('x', 0, Inf, 1e-12);
    assert(~empty.passed, 'a check without probes does not pass');
end

function check(r, n, argmin, slack, tol)
    assert(r.n_checks == n, '%s: %d probes, expected %d', r.name, r.n_checks, n);
    if ~isempty(argmin)
        assert(isequal(r.argmin, argmin), '%s: arg-min differs', r.name);
    end
    assert(abs(r.min_slack - slack) <= tol, '%s: slack %.17g, expected %.17g', ...
        r.name, r.min_slack, slack);
end

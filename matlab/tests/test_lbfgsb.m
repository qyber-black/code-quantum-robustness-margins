% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_lbfgsb()
%TEST_LBFGSB qrobustness.lbfgsb follows SciPy L-BFGS-B iterations.
%   Values from python/tests/test_lbfgsb_reference.py (SciPy Rosenbrock
%   from default_rng starts): same iteration and evaluation counts, minimum
%   to rounding. Also a bound-constrained adversarial search versus Python.

    % Unconstrained, start default_rng(1).uniform(-2, 2, 5).
    g = qrobustness.nprandom.default_rng(1);
    x0 = qrobustness.nprandom.uniform(g, -2, 2, 5);
    r = qrobustness.lbfgsb(@rosenbrock, x0, [], []);
    assert(r.nit == 45 && r.nfev == 55, 'free: nit %d nfev %d, SciPy 45 55', r.nit, r.nfev);
    assert(abs(r.fun - 8.294762725527192e-13) <= 1e-15, 'free: fun %.17g', r.fun);
    assert(max(abs(r.x(1:3) - [1.000000011832508; 1.0000000724007054; 1.000000096740835])) <= 1e-9, ...
        'free: minimiser');
    assert(r.success, 'free: not converged');

    % Mixed one-sided bounds, start default_rng(4).uniform(-2, 2, 7).
    g = qrobustness.nprandom.default_rng(4);
    x0 = qrobustness.nprandom.uniform(g, -2, 2, 7);
    lb = -Inf(7, 1);
    ub = Inf(7, 1);
    lb(2:2:end) = -1;
    ub(1:2:end) = 0.8;
    r = qrobustness.lbfgsb(@rosenbrock, x0, lb, ub);
    assert(r.nit == 26 && r.nfev == 33, 'mixed: nit %d nfev %d, SciPy 26 33', r.nit, r.nfev);
    assert(abs(r.fun - 3.0314997526883736) <= 1e-12, 'mixed: fun %.17g', r.fun);
    assert(max(abs(r.x(1:3) - [0.8; 0.6658654148117685; 0.46029010067705634])) <= 1e-9, ...
        'mixed: minimiser');

    % Iteration limit stops a run as SciPy maxiter does.
    r = qrobustness.lbfgsb(@rosenbrock, x0, lb, ub, 'maxiter', 3);
    assert(r.nit == 3 && ~r.success, 'maxiter');
end

function [f, g] = rosenbrock(x)
    f = sum(100 * (x(2:end) - x(1:end - 1).^2).^2 + (1 - x(1:end - 1)).^2);
    g = zeros(size(x));
    g(2:end - 1) = 200 * (x(2:end - 1) - x(1:end - 2).^2) ...
        - 400 * (x(3:end) - x(2:end - 1).^2) .* x(2:end - 1) - 2 * (1 - x(2:end - 1));
    g(1) = -400 * x(1) * (x(2) - x(1)^2) - 2 * (1 - x(1));
    g(end) = 200 * (x(end) - x(end - 1)^2);
end

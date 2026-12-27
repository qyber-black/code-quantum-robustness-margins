% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_synthesis()
%TEST_SYNTHESIS GRAPE synthesis and seeded sphere directions versus shared values.
%   Values from python/tests/test_synthesis_reference.py.
%   Seeded starts agree bit for bit. L-BFGS-B iterates to rounding:
%   controls 1e-8, iteration counts exact.

    Z = [1, 0; 0, -1];
    X = [0, 1; 1, 0];
    Y = [0, -1i; 1i, 0];
    H0 = 0.3 * Z;
    u = [0.4, -0.2, 0.7, 0.1; 0.3, 0.5, -0.6, 0.2];
    samples = [0, 0, 0; 0.05, 0.05, -0.05; -0.05, -0.05, 0.05];

    [F, g] = qrobustness.synthesis.fidelity_and_control_gradient(H0, {X, Y}, u, 0.25, X);
    assert(abs(F - 0.21620458045344124) <= 1e-14, 'fidelity at fixed controls');
    g_ref = [0.23608024754501034, 0.23642648719247877, 0.2380734424585531, 0.2362944092584069; ...
             -0.05953841137908757, -0.025157250862976446, 0.016967063879161443, 0.05837519434933963];
    assert(max(abs(g(:) - g_ref(:))) <= 1e-14, 'gradient at fixed controls');

    r = qrobustness.synthesis.grape(H0, {X, Y}, X, 1.0, 4, 3);
    u_ref = [0.8217014999133048, -4.168121317289125, -1.312527373986248, -1.6384612073002145; ...
             -0.4043512071046509, 0.7244769373412424, -0.5228607645690058, -0.17927956508880813];
    assert(r.n_iter == 9 && r.converged, 'grape: %d iterations', r.n_iter);
    assert(abs(r.error) <= 1e-14, 'grape: error %g', r.error);
    assert(max(abs(r.u(:) - u_ref(:))) <= 1e-8, 'grape: controls differ by %g', max(abs(r.u(:) - u_ref(:))));

    r = qrobustness.synthesis.grape_robust(H0, {X, Y}, X, 1.0, 4, 3, samples, 'maxiter', 8);
    u_ref = [0.8246111305136536, -4.165145747219372, -1.3096208535129186, -1.6352902800986537; ...
             -0.39973291337874617, 0.720557439929015, -0.516977797736754, -0.18174573122147827];
    assert(r.n_iter == 8, 'grape_robust: %d iterations', r.n_iter);
    assert(max(abs(r.u(:) - u_ref(:))) <= 1e-8, 'grape_robust: controls differ by %g', max(abs(r.u(:) - u_ref(:))));

    d = qrobustness.multiparam.sphere_directions(3, 4, 0);
    hex_ref = {'3fc82b28cc0614fb', 'bfc964daaff66e89', '3feec6c49f430aa8', ...
               '3fc481e5cf2be54f', 'bfea2e1cb6fe1672', '3fe1ac275dd8773b', ...
               '3fe7ba691f3ba2d2', '3fe13bc7291266f8', 'bfd99c67e97f87a5', ...
               'bfecb1c8f8c69ab1', 'bfdc443aceb6d104', '3f9dfcba59e4335a'};
    v = reshape(d.', 1, []);
    for i = 1:numel(hex_ref)
        assert(strcmp(lower(num2hex(v(i))), hex_ref{i}), 'sphere_directions entry %d', i);
    end
end

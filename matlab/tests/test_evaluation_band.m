% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_evaluation_band()
%TEST_EVALUATION_BAND Evaluation band, zero-gauge directions and per-direction
%   evaluation counts.
%   Peer of python/tests/test_evaluation_band.py.

    bias = 1e-4;
    biased = @(mu) 1 - abs(mu) + bias;
    for tol = {[], 1e-8}
        r = qrobustness.iterative_margin(biased, 1.0, 0.5, 'eval_tol', bias, 'margin_tol', tol{1});
        assert(r.M_plus <= 0.5 && r.M_minus <= 0.5, 'band keeps the prefix below the true crossing');
    end
    r = qrobustness.iterative_margin(biased, 1.0, 0.5);
    assert(r.M_plus > 0.5, 'without the band the biased evaluation overshoots');

    % F = F_T + eval_tol lies in the closed band: continuation does not certify it.
    FT = 0.5;
    tol = 0.1;
    fn = @(mu) 0.9 * (abs(mu) <= 1) + (FT + tol) * (abs(mu) > 1);
    r = qrobustness.iterative_margin(fn, 1.0, FT, 'eval_tol', tol, 'omega', [-5, 5]);
    assert(r.M_plus <= 1 && r.M_minus <= 1, 'continuation certified the band edge');
    assert(strcmp(r.status_plus, 'stalled'), 'continuation stops when no safe point lies beyond');

    % Dip of depth eps/4 below FT at a, read eps high: radii at F - eps
    % stop at the first crossing and do not jump the dip.
    a0 = 0.3;
    e = 1e-3;
    fhat = @(mu) min(1, FT - e / 4 + abs(mu - a0)) + e;
    for tol = {[], 1e-8}
        r = qrobustness.iterative_margin(fhat, 1.0, FT, 'eval_tol', e, 'margin_tol', tol{1});
        assert(r.M_plus <= (a0 - e / 4) * (1 + 1e-12), 'radius taken at the lower fidelity');
    end

    f = @(mu) cos(mu)^2;
    a = qrobustness.iterative_margin(f, 2.0, 0.9, 'margin_tol', 1e-8);
    b = qrobustness.iterative_margin(f, 2.0, 0.9, 'margin_tol', 1e-8, 'eval_tol', 0);
    assert(isequal([a.M_minus, a.M_plus, a.M_upper], [b.M_minus, b.M_plus, b.M_upper]), 'zero band unchanged');
    r = qrobustness.iterative_margin(f, 2.0, 0.9, 'margin_tol', 1e-8, 'return_diagnostics', true);
    assert(r.n_evals_minus > 0 && r.n_evals_plus > 0 && r.n_evals_minus + r.n_evals_plus + 1 == r.n_evals, 'per-ray counts');

    X = [0, 1; 1, 0];
    Z = diag([1, -1]);
    K = 4;
    dt = 0.25;
    H = repmat({pi / 2 * X}, 1, K);
    Uf = qrobustness.propagator(H, dt);
    fid = @(x) qrobustness.gate_fidelity(qrobustness.propagator(cellfun(@(h) h + (x(1) + x(2)) * Z, H, ...
                                                                        'UniformOutput', false), dt), Uf);
    d = [1; -1] / sqrt(2);
    ag = qrobustness.multiparam.angular_gauge({repmat({Z}, 1, K), repmat({Z}, 1, K)}, dt);
    assert(abs(qrobustness.lengthspace.path_gauge_C(ag, d)) < 1e-15);
    r = qrobustness.multiparam.directional_margin(fid, [1; 1], 0.99, d, 'angular_gauge', ag, 'omega', [-2, 3]);
    assert(strcmp(r.reason_plus, 'zero_gauge') && r.M_minus == 2 && r.M_plus == 3 && r.M == 2, ...
           'zero angular gauge certifies each ray to its own end of omega');

    for nominal = [0, 0.9, 0.95, Inf]
        rejected = false;
        try
            qrobustness.multiparam.directional_margin(@(~) nominal, 0, 0.9, 1, 'eval_tol', 0.05);
        catch exc
            rejected = strcmp(exc.identifier, 'qrobustness:margin:Threshold');
        end
        assert(rejected, 'Zero gauge accepted a nominal value without a strict safety guarantee.');
    end
    zero = qrobustness.multiparam.directional_margin(@(~) 1, 0, 0.9, 1, ...
                                                    'omega', [-2, 3], 'return_diagnostics', true);
    assert(zero.M_minus == 2 && zero.M_plus == 3 && zero.n_evals == 1);

end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function rep = check_metric_triangle(N, n_triples, seed)
%CHECK_METRIC_TRIANGLE Triangle inequality of the gate-fidelity angle on random unitary triples.
%   N         - dimension
%   n_triples - number of Haar-random triples (default 200)
%   seed      - seed of qrobustness.nprandom.default_rng (default 0)
%   rep       - check_report, tolerance 1e-7 (three separately computed
%               angles; arccos conditioning near 0)
%
%   Peer of python/src/qrobustness/verify.py:check_metric_triangle.

    if nargin < 2 || isempty(n_triples); n_triples = 200; end
    if nargin < 3 || isempty(seed); seed = 0; end
    g = qrobustness.nprandom.default_rng(seed);
    theta = @(U, V) acos(min(1, abs(trace(U' * V)) / N));
    worst = Inf;
    arg = [];
    for i = 0:(n_triples - 1)
        [U, g] = qrobustness.verify.unitary_group_rvs(g, N);
        [V, g] = qrobustness.verify.unitary_group_rvs(g, N);
        [W, g] = qrobustness.verify.unitary_group_rvs(g, N);
        slack = theta(U, V) + theta(V, W) - theta(U, W);
        if slack < worst
            worst = slack;
            arg = i;
        end
    end
    rep = qrobustness.verify.check_report('metric_triangle', n_triples, worst, 1e-7, arg);
end

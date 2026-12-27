% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function rep = check_polytope(fn, L, F0, FT, n, seed, tol)
%CHECK_POLYTOPE Safe polytope: F(mu) >= F_T on sum_j L_j |mu_j| <= F_0 - F_T.
%   fn   - handle mu -> F for a parameter vector mu (length p)
%   L    - Lipschitz constants L_j
%   F0   - nominal fidelity F_0
%   FT   - threshold F_T
%   n    - random points, alternately on the boundary and inside (default 200)
%   seed - seed of qrobustness.nprandom.default_rng (default 0)
%   tol  - allowance on the slack (default 1e-12)
%   rep  - qrobustness.verify.check_report; argmin is the point mu
%
%   Peer of python/src/qrobustness/verify.py:check_polytope.

    if nargin < 5 || isempty(n); n = 200; end
    if nargin < 6 || isempty(seed); seed = 0; end
    if nargin < 7 || isempty(tol); tol = 1e-12; end
    g = qrobustness.nprandom.default_rng(seed);
    L = L(:);
    surplus = F0 - FT;
    worst = Inf;
    arg = [];
    for i = 0:(n - 1)
        [d, g] = qrobustness.nprandom.standard_normal(g, numel(L));
        d = d(:);
        d = d / (abs(d).' * L);
        if mod(i, 2) == 0
            r = surplus * 1;
        else
            [u, g] = qrobustness.nprandom.random(g, 1);
            r = surplus * u;
        end
        mu = r * d;
        slack = fn(mu) - FT;
        if slack < worst
            worst = slack;
            arg = mu;
        end
    end
    rep = qrobustness.verify.check_report('polytope', n, worst, tol, arg);
end

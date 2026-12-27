% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function rep = check_tv_slope(H_list, Hhat_lists, dt, Uf, L, FT, m, n, n_homotopy, seed)
%CHECK_TV_SLOPE Slope form of the trajectory Lipschitz bound, by central differences.
%   |dF/ds| along delta = s d stays at most sum_j L_j ||d_j||_inf.
%   H_list     - cell array of tau nominal interval Hamiltonians
%   Hhat_lists - cell array of p structure lists (tau entries each)
%   dt         - interval length
%   Uf         - target gate
%   L          - trajectory Lipschitz constants L_j (p values)
%   FT         - threshold F_T; only probes in the safe set count
%   m          - sup-norm budget of the random trajectories
%   n          - random directions (default 120)
%   n_homotopy - probe points s per direction in (0, m] (default 3)
%   seed       - seed of qrobustness.nprandom.default_rng (default 0)
%   rep        - check_report, tolerance 1e-9. n_checks counts
%                direction-point probes. details.max_fraction_of_bound
%                is the largest realised slope over the bound (absent
%                when no probe counted)
%
%   Peer of python/src/qrobustness/verify.py:check_tv_slope.

    if nargin < 8 || isempty(n); n = 120; end
    if nargin < 9 || isempty(n_homotopy); n_homotopy = 3; end
    if nargin < 10 || isempty(seed); seed = 0; end
    g = qrobustness.nprandom.default_rng(seed);
    tau = numel(H_list);
    p = numel(Hhat_lists);
    % Small versus the budget, large versus fidelity evaluation noise.
    h = max(m * 1e-4, 1e-9);
    worst = Inf;
    max_frac = 0;
    arg = [];
    n_done = 0;
    for i = 0:(n - 1)
        d = cell(1, p);
        for j = 1:p
            [d{j}, g] = qrobustness.verify.rand_traj(g, tau, 1);
        end
        bound = 0;
        for j = 1:p
            bound = bound + L(j) * max(abs(d{j}));
        end
        if bound <= 0
            continue
        end
        for hp = 0:(n_homotopy - 1)
            s0 = m * (hp + 1) / n_homotopy;
            lo = cell(1, p);
            hi = cell(1, p);
            for j = 1:p
                lo{j} = (s0 - h) * d{j};
                hi{j} = (s0 + h) * d{j};
            end
            Flo = qrobustness.verify.trajectory_fidelity(H_list, Hhat_lists, lo, dt, Uf);
            Fhi = qrobustness.verify.trajectory_fidelity(H_list, Hhat_lists, hi, dt, Uf);
            if min(Flo, Fhi) <= FT
                continue
            end
            realised = abs(Fhi - Flo) / (2 * h);
            n_done = n_done + 1;
            max_frac = max(max_frac, realised / bound);
            slack = bound - realised;
            if slack < worst
                worst = slack;
                arg = [i, hp];
            end
        end
    end
    if n_done == 0
        rep = qrobustness.verify.check_report('tv_slope', 0, Inf, 1e-12);
        return
    end
    rep = qrobustness.verify.check_report('tv_slope', n_done, worst, 1e-9, arg, ...
        struct('max_fraction_of_bound', max_frac));
end

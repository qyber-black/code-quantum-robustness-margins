% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function rep = check_lipschitz_pairs(H_list, Hhat_lists, dt, Uf, L, FT, m, n, seed)
%CHECK_LIPSCHITZ_PAIRS Trajectory Lipschitz bound |F[a] - F[b]| <= sum_j L_j ||a_j - b_j||_inf.
%   H_list     - cell array of tau nominal interval Hamiltonians
%   Hhat_lists - cell array of p structure lists (tau entries each)
%   dt         - interval length
%   Uf         - target gate
%   L          - trajectory Lipschitz constants L_j (p values)
%   FT         - threshold F_T; only pairs in the safe set count
%   m          - sup-norm budget of the random trajectories
%   n          - random trajectory pairs (default 100)
%   seed       - seed of qrobustness.nprandom.default_rng (default 0)
%   rep        - qrobustness.verify.check_report, tolerance 1e-12
%
%   Peer of python/src/qrobustness/verify.py:check_lipschitz_pairs.

    if nargin < 8 || isempty(n); n = 100; end
    if nargin < 9 || isempty(seed); seed = 0; end
    tau = numel(H_list);
    p = numel(Hhat_lists);
    for j = 1:p
        if numel(Hhat_lists{j}) ~= tau
            error('qrobustness:verify:length', ...
                  'Hhat_lists{%d} has length %d, expected %d to match H_list', ...
                  j, numel(Hhat_lists{j}), tau);
        end
    end
    if numel(L) ~= p
        error('qrobustness:verify:length', ...
              'L has length %d, expected %d to match Hhat_lists', numel(L), p);
    end
    g = qrobustness.nprandom.default_rng(seed);
    worst = Inf;
    arg = [];
    n_done = 0;
    for i = 0:(n - 1)
        a = cell(1, p);
        b = cell(1, p);
        for j = 1:p
            [a{j}, g] = qrobustness.verify.rand_traj(g, tau, m);
        end
        for j = 1:p
            [b{j}, g] = qrobustness.verify.rand_traj(g, tau, m);
        end
        Fa = qrobustness.verify.trajectory_fidelity(H_list, Hhat_lists, a, dt, Uf);
        Fb = qrobustness.verify.trajectory_fidelity(H_list, Hhat_lists, b, dt, Uf);
        if min(Fa, Fb) <= FT
            continue
        end
        bound = 0;
        for j = 1:p
            bound = bound + L(j) * max(abs(a{j} - b{j}));
        end
        slack = bound - abs(Fa - Fb);
        n_done = n_done + 1;
        if slack < worst
            worst = slack;
            arg = i;
        end
    end
    rep = qrobustness.verify.check_report('lipschitz_pairs', n_done, worst, 1e-12, arg);
end

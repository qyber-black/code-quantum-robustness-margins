% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function rep = check_fs_angle(H_list, Hhat_list, dt, m, s, n, refine, seed)
%CHECK_FS_ANGLE Angle between nominal and perturbed propagators stays at most m s.
%   H_list    - cell array of tau nominal interval Hamiltonians
%   Hhat_list - cell array of tau structures
%   dt        - interval length
%   m         - sup-norm budget
%   s         - angular rate under test (e.g. the Choi speed s_j)
%   n         - random trajectories (default 100)
%   refine    - sub-intervals per control interval (default 8)
%   seed      - seed of qrobustness.nprandom.default_rng (default 0)
%   rep       - qrobustness.verify.check_report, tolerance 1e-9
%
%   Peer of python/src/qrobustness/verify.py:check_fs_angle.

    if nargin < 6 || isempty(n); n = 100; end
    if nargin < 7 || isempty(refine); refine = 8; end
    if nargin < 8 || isempty(seed); seed = 0; end
    g = qrobustness.nprandom.default_rng(seed);
    tau = numel(H_list);
    N = size(H_list{1}, 1);
    [Hr, dHr] = qrobustness.lengthspace.refine(H_list, Hhat_list, refine);
    dtr = dt / refine;
    US = qrobustness.propagator(Hr, dtr);
    worst = Inf;
    arg = [];
    for i = 0:(n - 1)
        [d, g] = qrobustness.verify.rand_traj(g, tau * refine, m);
        Hp = cell(1, numel(Hr));
        for k = 1:numel(Hr)
            Hp{k} = Hr{k} + d(k) * dHr{k};
        end
        U = qrobustness.propagator(Hp, dtr);
        ang = acos(min(1, abs(trace(US' * U)) / N));
        slack = m * s - ang;
        if slack < worst
            worst = slack;
            arg = i;
        end
    end
    rep = qrobustness.verify.check_report('fs_angle', n, worst, 1e-9, arg);
end

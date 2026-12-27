% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function rep = check_trajectory_certificate(H_list, Hhat_list, dt, Uf, FT, m, varargin)
%CHECK_TRAJECTORY_CERTIFICATE Trajectory certificate (r_0, r_FS, M^K_tv): F >= F_T at budget m.
%   H_list    - cell array of tau nominal interval Hamiltonians
%   Hhat_list - cell array of tau structures
%   dt        - interval length
%   Uf        - target gate
%   FT        - threshold F_T
%   m         - sup-norm budget (the certificate under test)
%
%   Name-value options:
%     'refinements' - sub-interval refinement factors (default [1, 4])
%     'n_starts'    - adversary starts (default 4)
%     'maxiter'     - adversary L-BFGS-B iterations per start (default 200)
%     'n_random'    - random trajectories per refinement (default 50)
%     'seed'        - seed of qrobustness.nprandom.default_rng (default 0)
%
%   rep - check_report. Tolerance is the larger fidelity_cross_check
%         allowance at the nominal and at the constant +m controller.
%         Absence of a violation is evidence only within this search:
%         gradient adversary (adversarial_fidelity, integers(2^31) per
%         refinement) and random trajectories on each refinement.
%
%   Peer of python/src/qrobustness/verify.py:check_trajectory_certificate.

    p = inputParser;
    addParameter(p, 'refinements', [1, 4]);
    addParameter(p, 'n_starts', 4);
    addParameter(p, 'maxiter', 200);
    addParameter(p, 'n_random', 50);
    addParameter(p, 'seed', 0);
    parse(p, varargin{:});
    opt = p.Results;

    g = qrobustness.nprandom.default_rng(opt.seed);
    worst = Inf;
    arg = '';
    n_total = 0;
    for q = opt.refinements
        [Hr, dHr] = qrobustness.lengthspace.refine(H_list, Hhat_list, q);
        dtr = dt / q;
        [s, g] = qrobustness.nprandom.integers(g, 0, 2^31);
        Fmin = qrobustness.timevarying.adversarial_fidelity(Hr, dHr, dtr, Uf, m, ...
            'n_starts', opt.n_starts, 'maxiter', opt.maxiter, 'seed', s);
        n_total = n_total + 1;
        if Fmin - FT < worst
            worst = Fmin - FT;
            arg = sprintf('adversary_x%d', q);
        end
        for i = 0:(opt.n_random - 1)
            [d, g] = qrobustness.verify.rand_traj(g, numel(Hr), m);
            Hp = cell(1, numel(Hr));
            for k = 1:numel(Hr)
                Hp{k} = Hr{k} + d(k) * dHr{k};
            end
            F = qrobustness.gate_fidelity(qrobustness.propagator(Hp, dtr), Uf);
            n_total = n_total + 1;
            if F - FT < worst
                worst = F - FT;
                arg = sprintf('random_x%d_%d', q, i);
            end
        end
    end
    [~, tol_nom] = qrobustness.verify.fidelity_cross_check(H_list, dt, Uf);
    perturbed = cell(1, numel(H_list));
    for k = 1:numel(H_list)
        perturbed{k} = H_list{k} + m * Hhat_list{k};
    end
    [~, tol_pert] = qrobustness.verify.fidelity_cross_check(perturbed, dt, Uf);
    rep = qrobustness.verify.check_report('trajectory_certificate', n_total, worst, ...
        max(tol_nom, tol_pert), arg);
end

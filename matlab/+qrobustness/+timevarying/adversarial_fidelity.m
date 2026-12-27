% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [F_min, delta, nfev] = adversarial_fidelity(H_list, Hhat_list, dt, Uf, m, varargin)
%ADVERSARIAL_FIDELITY Heuristic minimum of the fidelity over trajectories with |delta_k| <= m.
%   H_list, Hhat_list - cell arrays of tau interval Hamiltonians and structures
%   dt                - interval length
%   Uf                - target unitary
%   m                 - sup-norm budget
%
%   Name-value options:
%     'n_starts' - starts, including the constant trajectories +-m (default 4)
%     'seed'     - seed of the random starts (default 0; NumPy's default_rng
%                  stream, see qrobustness.nprandom)
%     'maxiter'  - L-BFGS-B iteration limit per start (default 200)
%     'starts'   - 'legacy': two constant trajectories plus uniform
%                  random interior points; 'mixed': half the random
%                  points replaced by random sign trajectories m (+-1,...,+-1)
%     'ftol', 'gtol' - L-BFGS-B stopping tolerances; [] keeps SciPy's
%                  defaults (2.2e-9, 1e-5), which can stop before the local
%                  minimum at a point rounding decides
%
%   F_min - smallest fidelity found; delta - the trajectory attaining it
%   (column); nfev - fidelity evaluations of the searches
%
%   Multi-start L-BFGS-B (qrobustness.lbfgsb), exact gradients, Python
%   seeded starts. Local search: F_min need not be the true minimum.
%   Python seed None draws fresh entropy; a peer needs a seed, hence 0.
%
%   Peer of python/src/qrobustness/timevarying.py:adversarial_fidelity.

    p = inputParser;
    addParameter(p, 'n_starts', 4);
    addParameter(p, 'seed', 0);
    addParameter(p, 'maxiter', 200);
    addParameter(p, 'starts', 'legacy');
    addParameter(p, 'ftol', []);
    addParameter(p, 'gtol', []);
    parse(p, varargin{:});
    opt = p.Results;

    tau = numel(H_list);
    g = qrobustness.nprandom.default_rng(opt.seed);
    starts = [m * ones(tau, 1), -m * ones(tau, 1)];
    n_rand = max(opt.n_starts - 2, 0);
    if strcmp(opt.starts, 'mixed')
        n_sign = floor(n_rand / 2);
        for i = 1:n_sign
            [s, g] = qrobustness.nprandom.choice(g, [-1, 1], tau);
            starts(:, end + 1) = m * s(:); %#ok<AGROW>
        end
        n_rand = n_rand - n_sign;
    elseif ~strcmp(opt.starts, 'legacy')
        error('qrobustness:timevarying:starts', 'unknown starts scheme: %s', opt.starts);
    end
    for i = 1:n_rand
        [s, g] = qrobustness.nprandom.uniform(g, -m, m, tau);
        starts(:, end + 1) = s(:); %#ok<AGROW>
    end

    stop = {'maxiter', opt.maxiter};
    if ~isempty(opt.ftol)
        stop = [stop, {'ftol', opt.ftol}];
    end
    if ~isempty(opt.gtol)
        stop = [stop, {'gtol', opt.gtol}];
    end
    objective = @(x) qrobustness.timevarying.tv_fidelity_and_gradient(H_list, Hhat_list, x, dt, Uf);
    F_min = Inf;
    delta = zeros(tau, 1);
    nfev = 0;
    for i = 1:size(starts, 2)
        res = qrobustness.lbfgsb(objective, starts(:, i), -m, m, stop{:});
        nfev = nfev + res.nfev;
        if res.fun < F_min
            F_min = res.fun;
            delta = res.x;
        end
    end
end

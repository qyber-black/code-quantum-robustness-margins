% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = grape(H0, H_ctrls, Uf, tf, tau, seed, varargin)
%GRAPE Synthesise one controller by L-BFGS-B from a seeded random start.
%   H0      - drift Hamiltonian
%   H_ctrls - cell array of control Hamiltonians
%   Uf      - target gate
%   tf      - gate time; the interval length is tf/tau
%   tau     - number of intervals
%   seed    - seed of the standard-normal initial controls (NumPy's
%             default_rng stream, qrobustness.nprandom)
%
%   Name-value options:
%     'maxiter'  - L-BFGS-B iteration limit (default 500)
%     'ftol'     - L-BFGS-B relative reduction tolerance (default 1e-12)
%     'u0_scale' - scale of the initial controls (default 1)
%
%   r - struct with fields u (n_ctrl-by-tau), fidelity, error (1 - F_0),
%       n_iter, seed, converged
%
%   Start, objective 1 - F and its gradient (C-order ravel), and
%   optimiser (qrobustness.lbfgsb, gtol 1e-12) match Python, so a seed
%   gives the same controller in either engine, to rounding.
%
%   Peer of python/src/qrobustness/synthesis.py:grape.

    p = inputParser;
    addParameter(p, 'maxiter', 500);
    addParameter(p, 'ftol', 1e-12);
    addParameter(p, 'u0_scale', 1);
    parse(p, varargin{:});
    opt = p.Results;

    dt = tf / tau;
    n_ctrl = numel(H_ctrls);
    x0 = qrobustness.synthesis.initial_controls(seed, n_ctrl, tau, opt.u0_scale);
    objective = @(x) grape_objective(x, H0, H_ctrls, n_ctrl, tau, dt, Uf);
    res = qrobustness.lbfgsb(objective, x0, [], [], 'maxiter', opt.maxiter, ...
                             'ftol', opt.ftol, 'gtol', qrobustness.synthesis.gtol());
    u = reshape(res.x, tau, n_ctrl).';
    F = 1 - res.fun;
    r = struct('u', u, 'fidelity', F, 'error', 1 - F, 'n_iter', res.nit, ...
               'seed', seed, 'converged', res.success);
end

function [f, g] = grape_objective(x, H0, H_ctrls, n_ctrl, tau, dt, Uf)
    [F, G] = qrobustness.synthesis.fidelity_and_control_gradient( ...
        H0, H_ctrls, reshape(x, tau, n_ctrl).', dt, Uf);
    f = 1 - F;
    g = -reshape(G.', [], 1);
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = grape_robust(H0, H_ctrls, Uf, tf, tau, seed, sample_deltas, varargin)
%GRAPE_ROBUST Synthesise one controller maximising the mean fidelity over perturbation samples.
%   H0, H_ctrls, Uf, tf, tau, seed - as qrobustness.synthesis.grape
%   sample_deltas - one sample per row, (d_0, d_1, ..., d_nc), applied as
%                   H0 (1 + d_0) and H_ctrls{j} (1 + d_j)
%
%   Name-value options: 'maxiter', 'ftol', 'u0_scale' as grape.
%
%   r - as grape; fidelity and error are those of the nominal system
%
%   Peer of python/src/qrobustness/synthesis.py:grape_robust.

    p = inputParser;
    addParameter(p, 'maxiter', 500);
    addParameter(p, 'ftol', 1e-12);
    addParameter(p, 'u0_scale', 1);
    parse(p, varargin{:});
    opt = p.Results;

    dt = tf / tau;
    n_ctrl = numel(H_ctrls);
    x0 = qrobustness.synthesis.initial_controls(seed, n_ctrl, tau, opt.u0_scale);
    objective = @(x) robust_objective(x, H0, H_ctrls, n_ctrl, tau, dt, Uf, sample_deltas);
    res = qrobustness.lbfgsb(objective, x0, [], [], 'maxiter', opt.maxiter, ...
                             'ftol', opt.ftol, 'gtol', qrobustness.synthesis.gtol());
    u = reshape(res.x, tau, n_ctrl).';
    F_nom = qrobustness.synthesis.fidelity_and_control_gradient(H0, H_ctrls, u, dt, Uf);
    r = struct('u', u, 'fidelity', F_nom, 'error', 1 - F_nom, 'n_iter', res.nit, ...
               'seed', seed, 'converged', res.success);
end

function [f, g] = robust_objective(x, H0, H_ctrls, n_ctrl, tau, dt, Uf, samples)
    u = reshape(x, tau, n_ctrl).';
    tot = 0;
    G = zeros(n_ctrl, tau);
    for s = 1:size(samples, 1)
        d = samples(s, :);
        Hs = cell(1, n_ctrl);
        for j = 1:n_ctrl
            Hs{j} = (1 + d(1 + j)) * H_ctrls{j};
        end
        [F, gs] = qrobustness.synthesis.fidelity_and_control_gradient( ...
            H0 * (1 + d(1)), Hs, u, dt, Uf);
        tot = tot + F;
        G = G + gs;
    end
    n = size(samples, 1);
    f = 1 - tot / n;
    g = -reshape((G / n).', [], 1);
end

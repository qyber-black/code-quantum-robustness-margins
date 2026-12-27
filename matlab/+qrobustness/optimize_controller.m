function res = optimize_controller(H0, H1, H2, Uf, tf, tau, varargin)
%OPTIMIZE_CONTROLLER Maximise gate fidelity by L-BFGS-B with GRAPE gradients.
%   H0, H1, H2 - drift and control Hamiltonians
%   Uf         - target gate
%   tf, tau    - gate time and number of intervals
%   res        - struct with fields u1, u2, fid, error, fid_init, n_iter,
%                success, message
%
%   Name-value options:
%     'u1_init', 'u2_init' - initial controls (default sigma times standard
%                            normals, u1 drawn before u2)
%     'sigma'              - initial standard deviation (default 1)
%     'seed'               - seed of the start (default []: MATLAB's global
%                            randn stream, like Python's unseeded start)
%     'method'             - 'exact' (default) or 'quadrature'
%     'n_quad'             - Gauss-Legendre nodes for 'quadrature' (default 32)
%     'maxiter'            - maximum iterations (default 500)
%     'ftol'               - L-BFGS-B relative reduction tolerance (default 1e-12)
%
%   Seeded start: NumPy default_rng(seed) (qrobustness.nprandom). Search:
%   qrobustness.lbfgsb with SciPy defaults otherwise, so a seed matches
%   the Python controller to rounding.
%
%   Peer of python/src/qrobustness/optimize.py:optimize_controller.

    p = inputParser;
    addParameter(p, 'u1_init', []);
    addParameter(p, 'u2_init', []);
    addParameter(p, 'sigma', 1.0);
    addParameter(p, 'seed', []);
    addParameter(p, 'method', 'exact');
    addParameter(p, 'n_quad', 32);
    addParameter(p, 'maxiter', 500);
    addParameter(p, 'ftol', 1e-12);
    parse(p, varargin{:});
    opt = p.Results;

    dt = tf / tau;
    if ~isempty(opt.seed)
        g = qrobustness.nprandom.default_rng(opt.seed);
    end
    if isempty(opt.u1_init)
        if isempty(opt.seed)
            u1_init = opt.sigma * randn(1, tau);
        else
            [z, g] = qrobustness.nprandom.standard_normal(g, tau);
            u1_init = 0 + opt.sigma * z;
        end
    else
        u1_init = opt.u1_init(:).';
    end
    if isempty(opt.u2_init)
        if isempty(opt.seed)
            u2_init = opt.sigma * randn(1, tau);
        else
            z = qrobustness.nprandom.standard_normal(g, tau);
            u2_init = 0 + opt.sigma * z;
        end
    else
        u2_init = opt.u2_init(:).';
    end
    if numel(u1_init) ~= tau || numel(u2_init) ~= tau
        error('qrobustness:optimise:Size', 'u1_init/u2_init length must equal tau');
    end

    H_list0 = qrobustness.perturbed_hamiltonians(H0, H1, H2, u1_init, u2_init, 'H0', 0);
    fid_init = qrobustness.gate_fidelity(qrobustness.propagator(H_list0, dt), Uf);

    x0 = qrobustness.pack_controls(u1_init, u2_init);
    dU_opts = qrobustness.parse_dU_options('method', opt.method, 'n_quad', opt.n_quad);

    obj = @(x) error_and_grad(x, H0, H1, H2, Uf, dt, tau, dU_opts);

    out = qrobustness.lbfgsb(obj, x0, [], [], 'maxiter', opt.maxiter, 'ftol', opt.ftol);
    [u1, u2] = qrobustness.unpack_controls(out.x, tau);
    % Clamp: roundoff can drive F slightly above 1.
    fid = min(1, max(0, 1 - out.fun));

    res = struct();
    res.u1 = u1;
    res.u2 = u2;
    res.fid = fid;
    res.error = max(0, 1 - fid);
    res.fid_init = fid_init;
    res.n_iter = out.nit;
    res.success = out.success;
    res.message = out.message;
end

function [f, g] = error_and_grad(x, H0, H1, H2, Uf, dt, tau, dU_opts)
% Objective and gradient for L-BFGS-B: gate error and its derivative
%   with respect to the packed control vector.
    [u1, u2] = qrobustness.unpack_controls(x, tau);
    [F, g1, g2] = qrobustness.fidelity_and_gradient(H0, H1, H2, u1, u2, Uf, dt, ...
        'method', dU_opts.method, 'n_quad', dU_opts.n_quad);
    f = 1 - F;
    g = -qrobustness.pack_controls(g1, g2);
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_mixed_example(varargin)
%RUN_MIXED_EXAMPLE Mixed coherent-dissipative certified region in (mu_1, gamma_z).
%
%   One main-ensemble controller; multiplicative H1 error mu_1 and common
%   local dephasing gamma_z >= 0. F^pro on a grid (resolved contour
%   F^pro = FT^2); diamond-norm constants L_mu^op and L_gamma of the free
%   mixed simplex L_mu^op |mu_1| + L_gamma gamma_z <= F^pro_0 - FT^2;
%   iterated margin along five mixed rays.
%
%   Diamond norms: closed forms (2n for dephasing sum, lambda_max -
%   lambda_min for -i[H1, .]). Python defaults to the verified SDP and
%   computes these with --dnorm closed.
%
%   Writes mixed_ctrl<i>.mat (MATLAB v7, scipy.io.loadmat), peer of
%   mixed_ctrl<i>.npz, same variables:
%     mu, gamma, F          - grid axes and F^pro, F(i, j) at (mu(i), gamma(j))
%     F0, FT, L_mu, L_gamma, surplus - nominal F^pro, threshold, constants
%                             and F^pro_0 - FT^2
%     ray_angle, ray_dmu, ray_dgamma - ray angle (degrees) and unit direction
%     ray_free, ray_M       - one-step (free simplex) radius and iterated margin
%
%   Name-value options:
%     'root'       - repository root (default: detected)
%     'out'        - output directory (default results/lindblad-margin-matlab)
%     'FT'         - threshold F_T (default 0.999)
%     'max_error'  - nominal error filter (default 1e-4)
%     'controller' - 1-based controller (default 1)
%     'n'          - grid points per axis (default 41)
%     'dnorm'      - 'closed' (only choice: no SDP solver here)
%
%   Peer of scripts/run_mixed_example.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'max_error', 1e-4);
    addParameter(p, 'controller', 1);
    addParameter(p, 'n', 41);
    addParameter(p, 'dnorm', 'closed');
    parse(p, varargin{:});
    opt = p.Results;
    if ~strcmp(opt.dnorm, 'closed')
        error('qrobustness:examples:NoSolver', ...
              'dnorm=%s needs an SDP solver; only ''closed'' is available here', opt.dnorm);
    end

    % MARGIN_TOL, MU_SPAN_*, GAMMA_SPAN_FACTOR and RAY_ANGLES_DEG of the Python driver.
    margin_tol = 1e-6;
    mu_span_factor = 3.0;
    mu_span_overshoot = 50;
    gamma_span_factor = 2.5;
    ray_angles_deg = [0.0, 22.5, 45.0, 67.5, 90.0];
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', 'lindblad-margin-matlab');
    end
    ft_pro = opt.FT^2;

    ctrl_dir = fullfile(opt.root, 'data', 'controllers', ...
        'problem9_tf15_K32_quasi-newton');
    problem = qrobustness.load_problem(fullfile(ctrl_dir, 'problem9.mat'));
    controllers = qrobustness.load_controllers( ...
        fullfile(ctrl_dir, 'controllers.csv'), opt.max_error);
    c = controllers{opt.controller};
    dt = c.tf / c.tau;
    tau = c.tau;
    nq = problem.n_qubits;

    ops = qrobustness.lindblad.local_dephasing_ops(nq);
    G_z = qrobustness.lindblad.dissipator(ops{1});
    for q = 2:numel(ops)
        G_z = G_z + qrobustness.lindblad.dissipator(ops{q});
    end
    dn_gamma = qrobustness.lindblad.common_rate_local_dnorm(nq);
    L_gamma = qrobustness.lindblad.rate_lipschitz(dn_gamma.value_certified, c.tf);

    GH = cell(1, tau);
    G_mu = cell(1, tau);
    for k = 1:tau
        GH{k} = qrobustness.lindblad.hamiltonian_superop( ...
            problem.H0 + c.u1(k) * problem.H1 + c.u2(k) * problem.H2);
        % Coherent structure through the open functional: multiplicative H1.
        G_mu{k} = qrobustness.lindblad.hamiltonian_superop(c.u1(k) * problem.H1);
    end
    % One verified bound suffices: dnorm scales with |u_1k|.
    dn_H1 = qrobustness.lindblad.hamiltonian_dnorm( ...
        qrobustness.lindblad.hamiltonian_superop(problem.H1));
    L_mu = 0.5 * dt * sum(abs(c.u1)) * dn_H1.value_certified;
    fprintf('L_gamma = %.4f  L_mu^op = %.4f\n', L_gamma, L_mu);

    Fpro = @(m, g) mixed_fidelity(GH, G_mu, G_z, m, g, dt, problem.Uf);
    F0 = Fpro(0, 0);
    surplus = F0 - ft_pro;
    fprintf('F_pro(0) = %.8f  surplus = %.2e\n', F0, surplus);

    % Contour grid, resolved numerically.
    mu_max = mu_span_factor * surplus / L_mu * mu_span_overshoot;
    g_max = gamma_span_factor * surplus / L_gamma;
    mu = linspace(-mu_max, mu_max, opt.n);
    gamma = linspace(0, g_max, opt.n);
    F = zeros(opt.n, opt.n);
    for i = 1:opt.n
        for j = 1:opt.n
            F(i, j) = Fpro(mu(i), gamma(j));
        end
        fprintf('row %d/%d\n', i, opt.n);
    end

    % Iterated margins along mixed rays (mu, gamma), gamma >= 0.
    angles = ray_angles_deg * pi / 180;
    nray = numel(angles);
    ray_angle = zeros(1, nray);
    ray_dmu = zeros(1, nray);
    ray_dgamma = zeros(1, nray);
    ray_free = zeros(1, nray);
    ray_M = zeros(1, nray);
    for r = 1:nray
        d = [cos(angles(r)), sin(angles(r))];
        L_d = L_mu * abs(d(1)) + L_gamma * d(2);
        F_ray = @(s) Fpro(s * d(1), s * d(2));
        om = qrobustness.lindblad.open_margin(F_ray, L_d, ft_pro, 'margin_tol', margin_tol);
        ray_angle(r) = angles(r) * (180 / pi);
        ray_dmu(r) = d(1);
        ray_dgamma(r) = d(2);
        ray_free(r) = surplus / L_d;
        ray_M(r) = om.M_plus;
        fprintf('ray %5.1f deg: free=%.3e iterated=%.3e\n', ray_angle(r), ...
            ray_free(r), ray_M(r));
    end

    if ~exist(opt.out, 'dir'); mkdir(opt.out); end
    path = fullfile(opt.out, sprintf('mixed_ctrl%d.mat', opt.controller));
    FT = opt.FT; %#ok<NASGU>
    save(path, 'mu', 'gamma', 'F', 'F0', 'FT', 'L_mu', 'L_gamma', 'surplus', ...
        'ray_angle', 'ray_free', 'ray_M', 'ray_dmu', 'ray_dgamma', '-v7');
    fprintf('Wrote %s\n', path);
end

function F = mixed_fidelity(GH, G_mu, G_z, m, g, dt, Uf)
    % Process fidelity at the coherent error m and the dephasing rate g.
    G = cell(size(GH));
    for k = 1:numel(GH)
        G{k} = GH{k} + m * G_mu{k} + g * G_z;
    end
    F = qrobustness.lindblad.process_fidelity( ...
        qrobustness.lindblad.channel(G, dt), Uf);
end

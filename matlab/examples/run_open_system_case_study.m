% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_open_system_case_study(varargin)
%RUN_OPEN_SYSTEM_CASE_STUDY Open-system margins for common-rate dephasing and
%   the coherent comparison.
%
%   Each main-ensemble controller, local dephasing at common rate gamma:
%   certified margin on gamma from closed-form diamond norm 2n, one-step
%   radius and bisected true crossing, on F^pro with threshold FT^2.
%   Skip controllers with F^pro_0 <= FT^2.
%   First few controllers: H1 control error through the open-system
%   functional, dnorm(-i[H1, .]) in closed form.
%
%   Writes, columns as Python:
%     open_margins_<FT>.csv  - controller, fid, err, F_pro_0, L_gamma,
%                              M_gamma, M_gamma_upper, r0_gamma, gamma_star,
%                              conservatism_M, conservatism_r0, n_evals
%     open_coherent_<FT>.csv - controller, dnorm_unit, L_op, L_closed,
%                              ratio_L, F_pro_0, r0, M, mu_star, ratio_r0,
%                              ratio_M, n_evals
%
%   Name-value options:
%     'root'                 - repository root (default: detected)
%     'out'                  - output directory (default results/lindblad-margin-matlab)
%     'FT'                   - threshold F_T (default 0.999)
%     'max_error'            - nominal error filter (default 1e-4)
%     'controllers'          - first n controllers (default 0 = all)
%     'coherent_controllers' - coherent-comparison controllers (default 3;
%                              0 skips it)
%
%   Peer of scripts/run_open_system_case_study.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'max_error', 1e-4);
    addParameter(p, 'controllers', 0);
    addParameter(p, 'coherent_controllers', 3);
    parse(p, varargin{:});
    opt = p.Results;

    % Same value as MARGIN_TOL in the Python driver.
    margin_tol = 1e-6;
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
    if opt.controllers > 0
        controllers = controllers(1:min(opt.controllers, numel(controllers)));
    end
    Ggamma = dissipator_sum(qrobustness.lindblad.local_dephasing_ops(problem.n_qubits));
    % Closed-form diamond norm 2n; no SDP (run_dnorm_certificates checks it).
    dn = qrobustness.lindblad.common_rate_local_dnorm(problem.n_qubits);
    fprintf('dnorm(sum_q D[sz_q]) = %.6f  (status %s)\n', dn.value, dn.status);

    headers = {'controller', 'fid', 'err', 'F_pro_0', 'L_gamma', ...
        'M_gamma', 'M_gamma_upper', 'r0_gamma', 'gamma_star', ...
        'conservatism_M', 'conservatism_r0', 'n_evals'};
    rows = cell(0, numel(headers));
    for ci = 1:numel(controllers)
        c = controllers{ci};
        dt = c.tf / c.tau;
        Lgamma = qrobustness.lindblad.rate_lipschitz(dn.value, c.tf);
        GH = hamiltonian_superops(problem, c);
        Fpro = @(gamma) fidelity_at(GH, Ggamma, gamma, dt, problem.Uf);
        F0 = Fpro(0);
        if F0 <= ft_pro
            fprintf('controller %d: nominal below threshold, skipped\n', ci);
            continue
        end
        result = qrobustness.lindblad.open_margin(Fpro, Lgamma, ft_pro, ...
            'margin_tol', margin_tol, 'return_diagnostics', true);
        M = result.M_plus;
        r0 = (F0 - ft_pro) / Lgamma;
        % GAMMA_STAR_STEPS and GAMMA_STAR_RTOL of the Python driver.
        gamma_star = true_crossing(Fpro, ft_pro, M, 'steps', 60, 'rel_tol', 1e-10);
        rows(end + 1, :) = {ci, c.fid, c.error, F0, Lgamma, M, ...
            result.M_upper_plus, r0, gamma_star, ratio_or_inf(gamma_star, M), ...
            gamma_star / r0, result.n_evals}; %#ok<AGROW>
        fprintf('controller %d/%d  M_gamma=%.3e  gamma*=%.3e  r0=%.3e  evals=%d\n', ...
            ci, numel(controllers), M, gamma_star, r0, result.n_evals);
    end
    if isempty(rows)
        error('qrobustness:examples:NoRows', 'refusing to write open_margins with no rows');
    end
    path = fullfile(opt.out, sprintf('open_margins_%g.csv', opt.FT));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);

    if opt.coherent_controllers > 0
        write_coherent(opt, problem, controllers, ft_pro, margin_tol);
    end
end

function write_coherent(opt, problem, controllers, ft_pro, margin_tol)
    % The H1 control error through the open-system functional; open_coherent_<FT>.csv.
    N = size(problem.H0, 1);
    B_T = sqrt((1 - opt.FT^2) / N);
    % dnorm(-i[H1, .]) = lambda_max - lambda_min, verified.
    % Computed once for the unit structure.
    dn = qrobustness.lindblad.hamiltonian_dnorm( ...
        qrobustness.lindblad.hamiltonian_superop(problem.H1));
    dn_unit = dn.value_certified;
    headers = {'controller', 'dnorm_unit', 'L_op', 'L_closed', 'ratio_L', ...
        'F_pro_0', 'r0', 'M', 'mu_star', 'ratio_r0', 'ratio_M', 'n_evals'};
    count = min(opt.coherent_controllers, numel(controllers));
    rows = cell(count, numel(headers));
    for ci = 1:count
        c = controllers{ci};
        dt = c.tf / c.tau;
        dH = qrobustness.dH_structure(problem.H0, problem.H1, problem.H2, ...
            c.u1, c.u2, 'H1');
        GH = hamiltonian_superops(problem, c);
        Gd = cellfun(@qrobustness.lindblad.hamiltonian_superop, dH, ...
            'UniformOutput', false);
        % The diamond norm is absolutely homogeneous, so the sum over the
        % intervals is dnorm(-i[H1, .]) sum_k |u1(k)|.
        L_op = 0.5 * dt * dn_unit * sum(abs(c.u1));
        L_closed = B_T * qrobustness.structure_constant('control', problem.H1, ...
            dt, c.tau, c.u1);
        Fpro = @(mu) coherent_fidelity(GH, Gd, mu, dt, problem.Uf);
        F0 = Fpro(0);
        r0 = (F0 - ft_pro) / L_op;
        result = qrobustness.lindblad.open_margin(Fpro, L_op, ft_pro, ...
            'margin_tol', margin_tol, 'return_diagnostics', true);
        M = result.M_plus;
        % MU_STAR_STEPS and MU_STAR_RTOL of the Python driver.
        mu_star = true_crossing(Fpro, ft_pro, r0, 'lo', 0, 'steps', 80, ...
            'rel_tol', 1e-12);
        rows(ci, :) = {ci, dn_unit, L_op, L_closed, L_op / L_closed, F0, r0, ...
            M, mu_star, mu_star / r0, ratio_or_inf(mu_star, M), result.n_evals};
        fprintf('coherent %d: L_op/L_closed=%.2fx  mu*/r0=%.1fx  mu*/M=%.3f\n', ...
            ci, L_op / L_closed, mu_star / r0, ratio_or_inf(mu_star, M));
    end
    path = fullfile(opt.out, sprintf('open_coherent_%g.csv', opt.FT));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
end

function GH = hamiltonian_superops(problem, c)
    % Superoperators of the nominal interval Hamiltonians.
    GH = cell(1, c.tau);
    for k = 1:c.tau
        GH{k} = qrobustness.lindblad.hamiltonian_superop( ...
            problem.H0 + c.u1(k) * problem.H1 + c.u2(k) * problem.H2);
    end
end

function G = dissipator_sum(ops)
    % Sum of the unit-rate dissipators of the jump operators in ops.
    G = qrobustness.lindblad.dissipator(ops{1});
    for q = 2:numel(ops)
        G = G + qrobustness.lindblad.dissipator(ops{q});
    end
end

function F = fidelity_at(GH, Ggamma, gamma, dt, Uf)
    % Process fidelity at one dissipation rate.
    G = cellfun(@(base) base + gamma * Ggamma, GH, 'UniformOutput', false);
    F = qrobustness.lindblad.process_fidelity( ...
        qrobustness.lindblad.channel(G, dt), Uf);
end

function F = coherent_fidelity(GH, Gd, mu, dt, Uf)
    % Process fidelity at one coherent error mu.
    G = cellfun(@(g, d) g + mu * d, GH, Gd, 'UniformOutput', false);
    F = qrobustness.lindblad.process_fidelity( ...
        qrobustness.lindblad.channel(G, dt), Uf);
end

function r = ratio_or_inf(a, b)
    % a / b for b > 0, Inf otherwise, as Python.
    if b > 0; r = a / b; else; r = Inf; end
end

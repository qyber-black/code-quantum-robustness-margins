% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_multiparameter_case_study(varargin)
%RUN_MULTIPARAMETER_CASE_STUDY Joint static and time-varying margins over H0, H1, H2.
%   Writes multiparam_<FT>.csv (Lipschitz step) or
%   multiparam_<FT>_angular.csv (angular step, one-step radii rang_<d>).
%   'adversary' N > 0 writes tv_bracket_<FT>.csv for the first N
%   controllers: r_FS <= M_tv <= m_adv for H1, constant-class bracket and
%   constancy-gap endpoints. Columns, rows and order as Python.
%
%   Name-value options:
%     'root'        - repository root (default: detected)
%     'out'         - output directory (default results/multiparameter-margin-<engine>)
%     'FT'          - threshold F_T (default 0.999)
%     'max_error'   - nominal error filter (default 1e-4)
%     'controllers' - first N controllers (default 0 = all)
%     'adversary'   - time-varying bracket for first N controllers (default 0)
%     'step'        - 'lipschitz' (default) or 'angular'
%   Numeric options may be text ('5'), as the Makefile passes them.
%
%   Adversary: qrobustness.timevarying.adversarial_upper_bound, L-BFGS-B
%   from NumPy seeded starts, as Python. m_adv agrees to optimiser rounding,
%   not by construction.
%
%   Peer of scripts/run_multiparameter_case_study.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'max_error', 1e-4);
    addParameter(p, 'controllers', 0);
    addParameter(p, 'adversary', 0);
    addParameter(p, 'step', 'lipschitz');
    parse(p, varargin{:});
    opt = p.Results;
    for name = {'FT', 'max_error', 'controllers', 'adversary'}
        if ischar(opt.(name{1})); opt.(name{1}) = str2double(opt.(name{1})); end
    end
    if ~any(strcmp(opt.step, {'lipschitz', 'angular'}))
        error('qrobustness:examples:step', 'step must be lipschitz or angular');
    end
    angular_step = strcmp(opt.step, 'angular');
    ft = opt.FT;

    % Bracket refinement; MARGIN_TOL of the Python driver.
    margin_tol = 1e-8;

    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        engine = 'matlab';
        if qrobustness.compat.is_octave(); engine = 'octave'; end
        opt.out = fullfile(opt.root, 'results', ['multiparameter-margin-' engine]);
    end

    ctrl = fullfile(opt.root, 'data', 'controllers', 'problem9_tf15_K32_quasi-newton');
    problem = qrobustness.load_problem(fullfile(ctrl, 'problem9.mat'));
    controllers = qrobustness.load_controllers(fullfile(ctrl, 'controllers.csv'), opt.max_error);
    if opt.controllers > 0
        controllers = controllers(1:min(opt.controllers, numel(controllers)));
    end

    directions = [qrobustness.multiparam.axis_directions(3); ...
                  qrobustness.multiparam.diagonal_directions(3)];
    names = {'+e0', '+e1', '+e2', '-e0', '-e1', '-e2'};
    for i = 7:size(directions, 1)
        signs = 'm' + ('p' - 'm') * (directions(i, :) > 0);
        names{end + 1} = ['diag', char(signs)]; %#ok<AGROW>
    end
    headers = {'controller', 'fid', 'err', 'L_H0', 'L_H1', 'L_H2', ...
        'poly_r_H0', 'poly_r_H1', 'poly_r_H2', 'inradius_linf', ...
        'inradius_l2', 'r0_joint', 'r0_H0', 'r0_H1', 'r0_H2'};
    for j = 1:numel(names)
        headers = [headers, {['M_' names{j}], ['Mupper_' names{j}], ['nev_' names{j}]}]; %#ok<AGROW>
        if angular_step
            headers{end + 1} = ['rang_' names{j}]; %#ok<AGROW>
        end
    end
    tv_headers = {'controller', 'structure', 'FT', 'r0', 'r_fs', 'M_const', ...
        'M_const_upper', 'm_adv', 'F_at_adv', 'adv_violated', 'gap_lower', ...
        'gap_upper', 'n_adversary_evals'};
    rows = cell(numel(controllers), numel(headers));
    tv_rows = cell(0, numel(tv_headers));

    for ci = 1:numel(controllers)
        c = controllers{ci};
        tau = c.tau;
        dt = c.tf / tau;
        specs = {{'drift', problem.H0}, {'control', problem.H1, c.u1}, ...
                 {'control', problem.H2, c.u2}};
        [~, L] = qrobustness.multiparam.structure_constants(specs, dt, tau, ft, problem.dim);
        L = L(:);
        fn = @(mu) multiparam_fidelity(problem, c, dt, mu);
        F0 = fn(zeros(3, 1));
        poly = qrobustness.multiparam.safe_polytope(zeros(3, 1), L, F0, ft);
        row = {ci, c.fid, c.error, L(1), L(2), L(3), poly.axis_radii(1), ...
            poly.axis_radii(2), poly.axis_radii(3), poly.inradius_linf, ...
            poly.inradius_l2, qrobustness.timevarying.uniform_margin(L, F0, ft), ...
            qrobustness.timevarying.uniform_margin(L(1), F0, ft), ...
            qrobustness.timevarying.uniform_margin(L(2), F0, ft), ...
            qrobustness.timevarying.uniform_margin(L(3), F0, ft)};
        dHs = {repmat({problem.H0}, 1, tau), ...
            arrayfun(@(u) u * problem.H1, c.u1(:).', 'UniformOutput', false), ...
            arrayfun(@(u) u * problem.H2, c.u2(:).', 'UniformOutput', false)};
        G = qrobustness.multiparam.joint_gauge(dHs, dt);
        kwargs = {};
        if angular_step
            AG = qrobustness.multiparam.angular_gauge(dHs, dt);
            kwargs = {'angular_gauge', AG};
        end
        M_worst = Inf;
        for di = 1:size(directions, 1)
            d = directions(di, :).';
            res = qrobustness.multiparam.directional_margin(fn, L, ft, d, ...
                'margin_tol', margin_tol, 'return_diagnostics', true, ...
                'L_dir', qrobustness.multiparam.joint_gauge_L_dir(G, d, ft, problem.dim), ...
                kwargs{:});
            row = [row, {res.M, res.M_upper, res.n_evals}]; %#ok<AGROW>
            M_worst = min(M_worst, res.M);
            if angular_step
                row{end + 1} = qrobustness.lengthspace.margin_from( ...
                    acos(ft) - acos(min(F0, 1)), qrobustness.lengthspace.path_gauge_C(AG, d)); %#ok<AGROW>
            end
        end
        rows(ci, :) = row;
        fprintf('controller %d/%d  inradius_l2=%.3e  M_worst=%.3e\n', ci, ...
            numel(controllers), poly.inradius_l2, M_worst);

        if ci <= opt.adversary
            tv_rows(end + 1, :) = tv_bracket(problem, c, dt, L, ft, margin_tol, ci); %#ok<AGROW>
        end
    end

    suffix = '';
    if angular_step; suffix = '_angular'; end
    path = fullfile(opt.out, sprintf('multiparam_%g%s.csv', ft, suffix));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
    if ~isempty(tv_rows)
        path = fullfile(opt.out, sprintf('tv_bracket_%g.csv', ft));
        qrobustness.compat.write_table_csv(path, tv_headers, tv_rows);
        fprintf('Wrote %s\n', path);
    end
end

function row = tv_bracket(problem, c, dt, L, ft, margin_tol, ci)
    % r_FS <= M_tv <= m_adv for H1, the constant-class bracket [M, M_upper]
    % and the constancy-gap endpoints, as the Python driver.
    tau = c.tau;
    H_list = cell(1, tau);
    for k = 1:tau
        H_list{k} = problem.H0 + c.u1(k) * problem.H1 + c.u2(k) * problem.H2;
    end
    Hhat = qrobustness.dH_structure(problem.H0, problem.H1, problem.H2, c.u1, c.u2, 'H1');
    scalar_fn = qrobustness.make_fidelity_fn(problem.H0, problem.H1, problem.H2, ...
        c.u1, c.u2, problem.Uf, dt, 'H1');
    F0 = scalar_fn(0);
    r0 = qrobustness.timevarying.uniform_margin(L(2), F0, ft);
    res = qrobustness.iterative_margin(scalar_fn, L(2), ft, 'margin_tol', margin_tol);
    M = res.M;
    M_upper = res.M_upper;
    fsm = qrobustness.timevarying.fs_margin(Hhat, dt, F0, ft, r0);
    br = qrobustness.timevarying.adversarial_upper_bound(H_list, Hhat, dt, problem.Uf, ...
        ft, r0, 2 * M, 'rel_tol', 2e-2, 'seed', 1000 + ci - 1, 'n_starts', 4, ...
        'starts', 'legacy', 'maxiter', 200);
    violated = ~isempty(br.delta_adv);
    gap_lo = '';
    if violated
        gap_lo = max(0, M - br.m_adv);
    end
    gap_hi = '';
    if isfinite(M_upper)
        gap_hi = M_upper - fsm.r_fs;
    end
    if ~isempty(gap_lo) && ~isempty(gap_hi) && gap_lo > gap_hi
        error('qrobustness:examples:gap', ['controller %d structure H1 at FT=%g gives ' ...
            'gap_lower=%.6e > gap_upper=%.6e: inconsistent records'], ci, ft, gap_lo, gap_hi);
    end
    row = {ci, 'H1', ft, br.r0, fsm.r_fs, M, M_upper, br.m_adv, br.F_at_adv, ...
        double(violated), gap_lo, gap_hi, br.n_evals};
    fprintf('  tv bracket H1: r_FS=%.3e <= M_tv <= %.3e  (M_const in [%.3e, %.3e])\n', ...
        fsm.r_fs, br.m_adv, M, M_upper);
end

function F = multiparam_fidelity(problem, c, dt, mu)
    % Fidelity under a joint multiplicative perturbation mu of H0, H1, H2,
    % summed in the order of multiparam.make_multiparam_fidelity_fn.
    H = cell(1, c.tau);
    for k = 1:c.tau
        H{k} = problem.H0 * (1 + mu(1)) + c.u1(k) * problem.H1 * (1 + mu(2)) ...
            + c.u2(k) * problem.H2 * (1 + mu(3));
    end
    F = qrobustness.gate_fidelity(qrobustness.propagator(H, dt), problem.Uf);
end

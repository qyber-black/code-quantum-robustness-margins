% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function varargout = run_theorem_verification(varargin)
%RUN_THEOREM_VERIFICATION Numerical verification of the certificates on an ensemble.
%   Writes verification_<FT>.csv.
%
%   qrobustness.verify checks: metric triangle and absorption lemma for
%   N = 2, 4, 8; per controller the joint safe polytope, trajectory
%   Lipschitz pairs and time-varying slope bound; per structure H0, H1, H2
%   the constant margin M on a dense grid, the FS angle bound, and the
%   uniform trajectory certificate at budget max(r_0, r_FS) (gradient
%   adversary and random trajectories, control grid and x4).
%   Skip controllers with nominal fidelity at or below FT.
%   Probes use Python seeds (qrobustness.nprandom), so the same probes run.
%
%   Name-value options (Python flags, '-' read as '_'):
%     'root'           - repository root (default: detected)
%     'FT'             - threshold F_T (default 0.999)
%     'controller_dir' - ensemble directory with problem9.mat and
%                        controllers.csv (default the shipped ensemble)
%     'max_error'      - nominal error filter (default 1e-4)
%     'out'            - output directory (default
%                        results/verification-<engine>, matlab or octave)
%     'first'          - first N controllers (default [] = all)
%     'grid_n'         - constant-margin grid points (default 101)
%     'n_starts'       - adversary starts (default 4)
%     'maxiter'        - adversary iterations per start (default 200)
%     'slope_homotopy' - probe points per slope direction (default 8)
%     'slope_span'     - slope probe span over the one-step radius (default 20)
%     'slope_n'        - random slope directions (default 24)
%
%   Writes <out>/verification_<FT>.csv, one row per check instance:
%   scope, check, n, min_slack, tol, passed, max_fraction_of_bound (slope
%   check only, blank otherwise). Returns a struct array if requested.
%   Raises if any check failed; Python exits with status 1.
%
%   Peer of scripts/run_theorem_verification.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'controller_dir', '');
    addParameter(p, 'max_error', 1e-4);
    addParameter(p, 'out', '');
    addParameter(p, 'first', []);
    addParameter(p, 'grid_n', 101);
    addParameter(p, 'n_starts', 4);
    addParameter(p, 'maxiter', 200);
    addParameter(p, 'slope_homotopy', 8);
    addParameter(p, 'slope_span', 20.0);
    addParameter(p, 'slope_n', 24);
    parse(p, varargin{:});
    opt = p.Results;
    ft = opt.FT;
    % Relative bracket tolerance and continuation hand-over surplus, as
    % Python (MARGIN_TOL, ETA).
    margin_tol = 1e-8;
    eta = 1e-6;

    if isempty(opt.root)
        here = fileparts(mfilename('fullpath'));
        opt.root = fileparts(fileparts(here));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.controller_dir)
        opt.controller_dir = fullfile(opt.root, 'data', 'controllers', ...
            'problem9_tf15_K32_quasi-newton');
    end
    if isempty(opt.out)
        engine = 'matlab';
        if qrobustness.compat.is_octave(); engine = 'octave'; end
        opt.out = fullfile(opt.root, 'results', ['verification-' engine]);
    end

    problem = qrobustness.load_problem(fullfile(opt.controller_dir, 'problem9.mat'));
    controllers = qrobustness.load_controllers( ...
        fullfile(opt.controller_dir, 'controllers.csv'), opt.max_error);
    if ~isempty(opt.first) && opt.first > 0
        controllers = controllers(1:min(opt.first, numel(controllers)));
    end
    % Every certificate assumes nominal fidelity above FT.
    % Other controllers are out of scope, not violations.
    n_loaded = numel(controllers);
    controllers = controllers(cellfun(@(c) c.fid > ft, controllers));
    if numel(controllers) < n_loaded
        fprintf(['skipping %d/%d controllers with nominal fidelity at or below ' ...
                 'FT=%g: no certificate applies\n'], n_loaded - numel(controllers), n_loaded, ft);
    end
    if isempty(controllers)
        error('qrobustness:verify:empty', ['no controller in %s has error <= %g and ' ...
              'nominal fidelity above FT=%g; the run would verify nothing and pass.'], ...
              opt.controller_dir, opt.max_error, ft);
    end

    reports = struct('scope', {}, 'check', {}, 'n', {}, 'min_slack', {}, 'tol', {}, ...
                     'passed', {}, 'max_fraction_of_bound', {});
    for N = [2, 4, 8]
        reports = record(reports, sprintf('N=%d', N), ...
            qrobustness.verify.check_metric_triangle(N, 500, N));
        reports = record(reports, sprintf('N=%d', N), ...
            qrobustness.verify.check_absorption(ft, N, 500, N));
    end

    tags = {'H0', 'H1', 'H2'};
    for ci = 0:(numel(controllers) - 1)
        c = controllers{ci + 1};
        tau = c.tau;
        dt = c.tf / tau;
        H_list = cell(1, tau);
        dHs = {repmat({problem.H0}, 1, tau), cell(1, tau), cell(1, tau)};
        for k = 1:tau
            H_list{k} = problem.H0 + c.u1(k) * problem.H1 + c.u2(k) * problem.H2;
            dHs{2}{k} = c.u1(k) * problem.H1;
            dHs{3}{k} = c.u2(k) * problem.H2;
        end
        specs = {{'drift', problem.H0}, {'control', problem.H1, c.u1}, ...
                 {'control', problem.H2, c.u2}};
        [~, L] = qrobustness.multiparam.structure_constants(specs, dt, tau, ft, problem.dim);
        L = L(:);
        F0 = c.fid;
        scope0 = sprintf('ctrl%d', ci + 1);
        Lsum = sum_seq(L);

        joint_fn = @(mu) qrobustness.verify.trajectory_fidelity(H_list, dHs, ...
            {mu(1) * ones(1, tau), mu(2) * ones(1, tau), mu(3) * ones(1, tau)}, dt, problem.Uf);
        reports = record(reports, scope0, ...
            qrobustness.verify.check_polytope(joint_fn, L, F0, ft, 60, ci));
        m_safe = 0.5 * ((F0 - ft) / Lsum);
        reports = record(reports, scope0, qrobustness.verify.check_lipschitz_pairs( ...
            H_list, dHs, dt, problem.Uf, L, ft, m_safe, 30, ci));
        % Probe span well past the one-step radius; the check drops probes
        % below FT.
        r_one = opt.slope_span * ((F0 - ft) / Lsum);
        reports = record(reports, scope0, qrobustness.verify.check_tv_slope( ...
            H_list, dHs, dt, problem.Uf, L, ft, r_one, opt.slope_n, opt.slope_homotopy, ci));

        for j = 1:3
            dH = dHs{j};
            scope = sprintf('ctrl%d:%s', ci + 1, tags{j});
            fid_fn = @(mu) qrobustness.gate_fidelity(qrobustness.propagator( ...
                cellfun(@(H, D) H + mu * D, H_list, dH, 'UniformOutput', false), dt), problem.Uf);
            res = qrobustness.iterative_margin(fid_fn, L(j), ft, 'mu0', 0, 'eta', eta, ...
                'margin_tol', margin_tol);
            reports = record(reports, scope, qrobustness.verify.check_constant_margin( ...
                fid_fn, res.M, ft, opt.grid_n, 2e-6));
            r0 = qrobustness.timevarying.uniform_margin(L(j), F0, ft);
            fs = qrobustness.timevarying.fs_margin(dH, dt, F0, ft, r0);
            reports = record(reports, scope, qrobustness.verify.check_fs_angle( ...
                H_list, dH, dt, fs.r_fs, fs.speed, 25, 4, ci));
            reports = record(reports, scope, qrobustness.verify.check_trajectory_certificate( ...
                H_list, dH, dt, problem.Uf, ft, fs.r, 'refinements', [1, 4], ...
                'n_starts', opt.n_starts, 'maxiter', opt.maxiter, 'n_random', 30, ...
                'seed', 1000 * ci + (j - 1)));
        end
        fprintf('ctrl %d/%d done (%d checks, %d violations)\n', ci + 1, ...
            numel(controllers), numel(reports), sum(~[reports.passed]));
    end

    headers = {'scope', 'check', 'n', 'min_slack', 'tol', 'passed', 'max_fraction_of_bound'};
    rows = cell(numel(reports), numel(headers));
    for i = 1:numel(reports)
        r = reports(i);
        rows(i, :) = {r.scope, r.check, r.n, r.min_slack, r.tol, double(r.passed), ...
                      r.max_fraction_of_bound};
    end
    path = fullfile(opt.out, sprintf('verification_%g.csv', ft));
    qrobustness.compat.write_table_csv(path, headers, rows);
    n_bad = sum(~[reports.passed]);
    fprintf('\n%d checks (%d probes), %d violations. Wrote %s\n', numel(reports), ...
        sum([reports.n]), n_bad, path);
    if nargout > 0
        varargout{1} = reports;
    end
    if n_bad > 0
        error('qrobustness:verify:violation', '%d of %d checks failed; see %s', ...
              n_bad, numel(reports), path);
    end
end

function reports = record(reports, scope, rep)
    % Append one report; max_fraction_of_bound blank unless the check set it.
    frac = '';
    if isfield(rep.details, 'max_fraction_of_bound')
        frac = rep.details.max_fraction_of_bound;
    end
    reports(end + 1) = struct('scope', scope, 'check', rep.name, 'n', rep.n_checks, ...
        'min_slack', rep.min_slack, 'tol', rep.tol, 'passed', rep.passed, ...
        'max_fraction_of_bound', frac);
    if ~rep.passed
        fprintf('VIOLATION %s %s: slack=%.3e tol=%.1e\n', scope, rep.name, ...
            rep.min_slack, rep.tol);
    end
end

function s = sum_seq(v)
    % Left-to-right sum, as numpy sum of a short vector.
    s = 0;
    for i = 1:numel(v)
        s = s + v(i);
    end
end

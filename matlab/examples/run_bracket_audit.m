% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_bracket_audit(varargin)
%RUN_BRACKET_AUDIT Accuracy, status and cost of the directional margin brackets.
%   Writes brackets_<FT>.csv: per main-ensemble controller, directional
%   margin M and witness M_upper on the six coordinate and eight diagonal
%   rays, relative bracket 1e-8 (angular step), evaluation bands 0 and
%   1e-10; on coordinate rays also the scalar Lipschitz-step continuation
%   with L_j ('precursor'). timing_<FT>.csv: wall-clock cost on the first
%   five controllers. environment.json: machine and engine of the timing
%   run. Columns, rows and order as Python. t_* and environment.json
%   describe this engine on this machine; not comparable with Python.
%
%   Name-value options:
%     'root'       - repository root (default: detected)
%     'out'        - output directory (default results/bracket-audit-<engine>)
%     'FT'         - threshold F_T (default 0.999)
%     'first'      - first N controllers (default 0 = all)
%     'part'       - [k n]: brackets of controllers k, k + n, ... only (no
%                    timing); default [] = all
%     'merge_from' - part directories: merge brackets in controller order
%                    into 'out', then time
%   Python --jobs splits the audit; here the Makefile runs Octave in parts
%   and merges them (merge_part_tables). Timing always runs serially after
%   the audit, as in Python.
%
%   Peer of scripts/run_bracket_audit.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'first', 0);
    addParameter(p, 'part', []);
    addParameter(p, 'merge_from', {});
    parse(p, varargin{:});
    opt = p.Results;
    for name = {'FT', 'first'}
        if ischar(opt.(name{1})); opt.(name{1}) = str2double(opt.(name{1})); end
    end
    ft = opt.FT;
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    engine = 'matlab';
    if qrobustness.compat.is_octave(); engine = 'octave'; end
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', ['bracket-audit-' engine]);
    end
    ctrl = fullfile(opt.root, 'data', 'controllers', 'problem9_tf15_K32_quasi-newton');
    problem = qrobustness.load_problem(fullfile(ctrl, 'problem9.mat'));
    controllers = qrobustness.load_controllers(fullfile(ctrl, 'controllers.csv'), 1e-4);
    if opt.first > 0
        controllers = controllers(1:min(opt.first, numel(controllers)));
    end

    if ischar(opt.part); opt.part = str2num(opt.part); end %#ok<ST2NM>
    name = sprintf('brackets_%g.csv', ft);
    if ~isempty(opt.merge_from)
        merge_part_tables(fullfile(opt.out, name), ...
            cellfun(@(d) fullfile(d, name), opt.merge_from, 'UniformOutput', false));
    else
        headers = {'controller', 'direction', 'rule', 'band', 'M', 'M_upper', 'rel_width', ...
            'reason', 'n_unresolved', 'n_evals'};
        rows = cell(0, numel(headers));
        todo = 1:numel(controllers);
        if ~isempty(opt.part)
            todo = todo(opt.part(1):opt.part(2):end);
        end
        for idx = todo
            rows = [rows; audit_controller(idx, problem, controllers{idx}, ft)]; %#ok<AGROW>
            fprintf('controller %d/%d\n', idx, numel(controllers));
        end
        qrobustness.compat.write_table_csv(fullfile(opt.out, name), headers, rows);
        if ~isempty(opt.part)
            return
        end
    end
    t_headers = {'controller', 'repeats', 'n_evals_dir', 't_preproc_med', 't_preproc_iqr', ...
        't_eval_med', 't_eval_iqr', 't_dir_med', 't_dir_iqr'};
    qrobustness.compat.write_table_csv(fullfile(opt.out, sprintf('timing_%g.csv', ft)), ...
        t_headers, timing(problem, controllers, ft));
    write_environment(fullfile(opt.out, 'environment.json'), engine);
    fprintf('Wrote %s\n', opt.out);
end

function s = setup(problem, c, ft)
    % Constants, Grams, gauges and the fidelity of one controller.
    tau = c.tau;
    s.dt = c.tf / tau;
    s.Hs = cell(1, tau);
    s.struct = {repmat({problem.H0}, 1, tau), cell(1, tau), cell(1, tau)};
    for k = 1:tau
        s.Hs{k} = problem.H0 + c.u1(k) * problem.H1 + c.u2(k) * problem.H2;
        s.struct{2}{k} = c.u1(k) * problem.H1;
        s.struct{3}{k} = c.u2(k) * problem.H2;
    end
    specs = {{'drift', problem.H0}, {'control', problem.H1, c.u1}, ...
             {'control', problem.H2, c.u2}};
    [~, L] = qrobustness.multiparam.structure_constants(specs, s.dt, tau, ft, problem.dim);
    s.L = L(:);
    s.G = qrobustness.multiparam.joint_gauge(s.struct, s.dt);
    s.A = qrobustness.multiparam.angular_gauge(s.struct, s.dt);
    s.fid = @(x) joint_fidelity(s, x, problem.Uf);
end

function F = joint_fidelity(s, x, Uf)
    Hp = cell(1, numel(s.Hs));
    for k = 1:numel(s.Hs)
        Hp{k} = s.Hs{k} + x(1) * s.struct{1}{k} + x(2) * s.struct{2}{k} + x(3) * s.struct{3}{k};
    end
    F = qrobustness.gate_fidelity(qrobustness.propagator(Hp, s.dt), Uf);
end

function [names, dirs] = directions()
    names = {};
    dirs = {};
    E = eye(3);
    for j = 1:3
        names(end + 1:end + 2) = {sprintf('+e%d', j - 1), sprintf('-e%d', j - 1)};
        dirs(end + 1:end + 2) = {E(:, j), -E(:, j)};
    end
    D = qrobustness.multiparam.diagonal_directions(3);
    for i = 1:size(D, 1)
        names{end + 1} = ['diag', char('m' + ('p' - 'm') * (D(i, :) > 0))]; %#ok<AGROW>
        dirs{end + 1} = D(i, :).'; %#ok<AGROW>
    end
end

function rows = audit_controller(idx, problem, c, ft)
    s = setup(problem, c, ft);
    bands = [0, 1e-10];
    [names, dirs] = directions();
    rows = cell(0, 10);
    for i = 1:numel(names)
        name = names{i};
        d = dirs{i};
        rules = {'angular'};
        if any(name(end) == '012') && name(end - 1) == 'e'
            rules{end + 1} = 'precursor'; %#ok<AGROW>
        end
        for r = 1:numel(rules)
            for band = bands
                if strcmp(rules{r}, 'angular')
                    res = qrobustness.multiparam.directional_margin(s.fid, s.L, ft, d, ...
                        'L_dir', qrobustness.multiparam.joint_gauge_L_dir(s.G, d, ft, problem.dim), ...
                        'angular_gauge', s.A, 'eta', 1e-6, 'margin_tol', 1e-8, ...
                        'eval_tol', band, 'return_diagnostics', true);
                else
                    axis = str2double(name(end)) + 1;
                    e = zeros(3, 1);
                    e(axis) = 1 - 2 * (name(1) == '-');
                    res = qrobustness.iterative_margin(@(t) s.fid(t * e), s.L(axis), ft, ...
                        'eta', 1e-6, 'margin_tol', 1e-8, 'eval_tol', band, ...
                        'return_diagnostics', true);
                end
                width = Inf;
                if isfinite(res.M_upper_plus) && res.M_plus > 0
                    width = (res.M_upper_plus - res.M_plus) / res.M_plus;
                end
                rows(end + 1, :) = {idx, name, rules{r}, band, res.M_plus, ...
                    res.M_upper_plus, width, res.reason_plus, res.n_unresolved, ...
                    res.n_evals_plus}; %#ok<AGROW>
            end
        end
    end
end

function rows = timing(problem, controllers, ft)
    % Median and IQR (NumPy's linear percentiles) of the preprocessing, one
    % evaluation and one angular diagonal run, as the Python driver times them.
    timing_controllers = 5;
    repeats = 7;
    eval_repeats = 50;
    preproc_repeats = 10;
    D = qrobustness.multiparam.diagonal_directions(3);
    d = D(1, :).';
    rows = cell(0, 9);
    for idx = 1:min(timing_controllers, numel(controllers))
        c = controllers{idx};
        t_pre = timed(@() preprocess(problem, c, ft, preproc_repeats), repeats) / preproc_repeats;
        s = setup(problem, c, ft);
        x = [1e-3; -1e-3; 1e-3];
        t_eval = timed(@() evaluate(s.fid, x, eval_repeats), repeats) / eval_repeats;
        run = @() qrobustness.multiparam.directional_margin(s.fid, s.L, ft, d, ...
            'L_dir', qrobustness.multiparam.joint_gauge_L_dir(s.G, d, ft, problem.dim), ...
            'angular_gauge', s.A, 'eta', 1e-6, 'margin_tol', 1e-8, 'return_diagnostics', true);
        t_dir = timed(run, repeats);
        res = run();
        rows(end + 1, :) = {idx, repeats, res.n_evals, median(t_pre), iqr_np(t_pre), ...
            median(t_eval), iqr_np(t_eval), median(t_dir), iqr_np(t_dir)}; %#ok<AGROW>
    end
end

function preprocess(problem, c, ft, n)
    for i = 1:n
        setup(problem, c, ft);
    end
end

function evaluate(fid, x, n)
    for i = 1:n
        fid(x);
    end
end

function t = timed(fn, repeats)
    % Wall-clock times of repeats calls after three untimed warm-up calls.
    for i = 1:3
        fn();
    end
    t = zeros(1, repeats);
    for i = 1:repeats
        t0 = tic;
        fn();
        t(i) = toc(t0);
    end
end

function v = iqr_np(x)
    v = percentile_np(x, 75) - percentile_np(x, 25);
end

function v = percentile_np(x, q)
    % numpy.percentile with its default linear interpolation.
    x = sort(x(:));
    pos = q / 100 * (numel(x) - 1);
    lo = floor(pos);
    v = x(lo + 1) + (pos - lo) * (x(min(lo + 2, numel(x))) - x(lo + 1));
end

function write_environment(path, engine)
    % The machine and engine of the timing run (not comparable across engines).
    cpu = 'unknown';
    if exist('/proc/cpuinfo', 'file')
        text = fileread('/proc/cpuinfo');
        tok = regexp(text, 'model name\s*:\s*([^\n]*)', 'tokens', 'once');
        if ~isempty(tok); cpu = strtrim(tok{1}); end
    end
    [~, uname] = system('uname -srm');
    vars = {'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'};
    threads = cell(1, numel(vars));
    for i = 1:numel(vars)
        v = getenv(vars{i});
        if isempty(v); v = 'unset'; end
        threads{i} = sprintf('  "%s": "%s"', vars{i}, v);
    end
    fid = fopen(path, 'w');
    closer = onCleanup(@() fclose(fid));
    fprintf(fid, ['{\n "cpu": "%s",\n "logical_cpus": %d,\n "platform": "%s",\n', ...
        ' "engine": "%s",\n "engine_version": "%s",\n "threads": {\n%s\n },\n', ...
        ' "timing": "serial, one process, after the audit"\n}\n'], ...
        strrep(cpu, '"', ''''), nproc_count(), strtrim(uname), engine, version(), ...
        strjoin(threads, sprintf(',\n')));
end

function n = nproc_count()
    [status, out] = system('nproc');
    n = NaN;
    if status == 0; n = str2double(strtrim(out)); end
end

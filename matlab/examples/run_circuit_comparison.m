function run_circuit_comparison(varargin)
%RUN_CIRCUIT_COMPARISON Berberich et al. circuit bound against the paper radii.
%
%   Every controller and structure of three ensembles:
%   threeq: main three-qubit ensemble, H0, H1, H2;
%   cnot: 50 CNOT controllers, H0, X1, X2;
%   scaling4q: 10 four-qubit chain controllers, H0, X1..X4.
%   Evaluates arXiv:2509.08481v2, Theorem 2.1, Eq. (11), control intervals
%   as gates (qrobustness.berberich: interval_error_generators,
%   circuit_terms, circuit_static_margin, circuit_trajectory_coefficients).
%   'trace' is the theorem as stated; 'spectral' is the eigenphase arc of
%   the proof and bounds the worst case over input states.
%   Average budget beta = arccos F_T - arccos F_0; worst-case from F_0,wc.
%   Paper one-step radii on the same structure: r_FS, chord and
%   trajectory-box radii, and worst-case versions; q = 8.
%
%   Writes circuit_<ensemble>_<FT>.csv, columns and order as Python.
%   Floating point throughout; scripts/certify_circuit_bound.py encloses Python values.
%
%   Name-value options:
%     'root'        - repository root (default: detected)
%     'out'         - output directory (default results/circuit-bound-<engine>)
%     'FT'          - threshold F_T (default 0.999)
%     'ensembles'   - cell or space-separated 'threeq', 'cnot', 'scaling4q'
%                     (default all three)
%     'controllers' - first n controllers of each ensemble (default 0 = all)
%     'part'        - [k n]: controllers k, k + n, k + 2n, ... (default [] =
%                     all), for a run split into n processes
%     'merge_from'  - part output directories: merge tables in controller
%                     order into 'out' and compute nothing
%   Python --jobs has no peer; 'part' and 'merge_from' split a run.
%   Each row depends only on its controller and structure.
%
%   Peer of scripts/run_circuit_comparison.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'ensembles', {'threeq', 'cnot', 'scaling4q'});
    addParameter(p, 'controllers', 0);
    addParameter(p, 'part', []);
    addParameter(p, 'merge_from', {});
    parse(p, varargin{:});
    opt = p.Results;
    for f = {'FT', 'controllers', 'part'}
        if ischar(opt.(f{1}))
            opt.(f{1}) = str2num(opt.(f{1})); %#ok<ST2NM>
        end
    end
    if ischar(opt.ensembles)
        opt.ensembles = strsplit(strtrim(opt.ensembles));
    end
    known = {'threeq', 'cnot', 'scaling4q'};
    for e = 1:numel(opt.ensembles)
        if ~any(strcmp(opt.ensembles{e}, known))
            error('run_circuit_comparison:Ensemble', 'unknown ensemble %s', opt.ensembles{e});
        end
    end
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', ['circuit-bound-' engine_name()]);
    end
    ft = opt.FT;
    headers = {'controller', 'structure', 'F0', 'F0_wc', 'budget', 'budget_wc', ...
        'MB_static', 'MB_static_plus', 'MB_static_minus', ...
        'MB_static_pf', 'MB_static_pf_plus', 'MB_static_pf_minus', ...
        'MB_static_wc', 'MB_static_wc_plus', 'MB_static_wc_minus', ...
        'MB_static_n', 'MB_static_phase', 'MB_tv', 'MB_tv_pf', 'MB_tv_wc', ...
        'tv_agram', 'tv_atri', 'MB_ind_old', 'MB_sys_old', 'rfs', 'r_chord', ...
        'box_chord', 'rfs_wc', 'r_chord_wc', 'box_chord_wc'};

    for e = 1:numel(opt.ensembles)
        ens = opt.ensembles{e};
        name = sprintf('circuit_%s_%g.csv', ens, ft);
        if ~isempty(opt.merge_from)
            merge_part_tables(fullfile(opt.out, name), ...
                cellfun(@(d) fullfile(d, name), opt.merge_from, 'UniformOutput', false));
            fprintf('Wrote %s\n', fullfile(opt.out, name));
            continue
        end
        [dt, target, models] = ensemble(opt.root, ens);
        n = numel(models);
        if opt.controllers > 0
            n = min(n, opt.controllers);
        end
        idx = 1:n;
        if ~isempty(opt.part)
            idx = opt.part(1):opt.part(2):n;
        end
        rows = cell(0, numel(headers));
        for ci = idx
            mdl = models{ci};
            for s = 1:numel(mdl.tags)
                row = [{ci, mdl.tags{s}}, structure_row(mdl.H, mdl.dH{s}, dt, target, ft)];
                rows(end + 1, :) = row; %#ok<AGROW>
            end
            fprintf('%s controller %d/%d done\n', ens, ci, n);
        end
        path = fullfile(opt.out, name);
        qrobustness.compat.write_table_csv(path, headers, rows);
        fprintf('Wrote %s\n', path);
    end
end

function [dt, target, models] = ensemble(root, name)
%ENSEMBLE Interval length, target, and per controller H, tags and dH, as
%   the Python ensemble().
    data = fullfile(root, 'data', 'controllers');
    switch name
        case 'threeq'
            ctrl = fullfile(data, 'problem9_tf15_K32_quasi-newton');
            problem = qrobustness.load_problem(fullfile(ctrl, 'problem9.mat'));
            controllers = qrobustness.load_controllers(fullfile(ctrl, 'controllers.csv'), 1e-4);
            models = cell(1, numel(controllers));
            for i = 1:numel(controllers)
                c = controllers{i};
                tau = c.tau;
                dt = c.tf / tau;
                H = cell(1, tau);
                d1 = cell(1, tau);
                d2 = cell(1, tau);
                for k = 1:tau
                    H{k} = problem.H0 + c.u1(k) * problem.H1 + c.u2(k) * problem.H2;
                    d1{k} = c.u1(k) * problem.H1;
                    d2{k} = c.u2(k) * problem.H2;
                end
                models{i} = struct('H', {H}, 'tags', {{'H0', 'H1', 'H2'}}, ...
                    'dH', {{repmat({problem.H0}, 1, tau), d1, d2}});
            end
            target = problem.Uf;
        case 'cnot'
            [H0, X1, X2, target] = cnot_model();
            tau = 20;
            dt = 4 / tau;
            u = read_controls(fullfile(data, 'cnot_tf4_K20_lbfgs', 'controllers.csv'), 2, tau);
            models = cell(1, numel(u));
            for i = 1:numel(u)
                H = cell(1, tau);
                d1 = cell(1, tau);
                d2 = cell(1, tau);
                for k = 1:tau
                    H{k} = H0 + u{i}(1, k) * X1 + u{i}(2, k) * X2;
                    d1{k} = u{i}(1, k) * X1;
                    d2{k} = u{i}(2, k) * X2;
                end
                models{i} = struct('H', {H}, 'tags', {{'H0', 'X1', 'X2'}}, ...
                    'dH', {{repmat({H0}, 1, tau), d1, d2}});
            end
        otherwise % scaling4q
            ctrl = fullfile(data, 'chain4q_tf24_K96_lbfgs');
            prob = qrobustness.compat.read_npz(fullfile(ctrl, 'problem.npz'));
            tau = double(prob.tau);
            dt = double(prob.tf) / tau;
            xs = {prob.X1, prob.X2, prob.X3, prob.X4};
            target = prob.Uf;
            u = read_controls(fullfile(ctrl, 'controllers.csv'), 4, tau);
            models = cell(1, numel(u));
            for i = 1:numel(u)
                H = cell(1, tau);
                dH = cell(1, 5);
                dH{1} = repmat({prob.H0}, 1, tau);
                for j = 1:4
                    dH{j + 1} = cell(1, tau);
                end
                for k = 1:tau
                    % H0 + sum_j u_j X_j, summed as Python.
                    drive = u{i}(1, k) * xs{1};
                    dH{2}{k} = drive;
                    for j = 2:4
                        dH{j + 1}{k} = u{i}(j, k) * xs{j};
                        drive = drive + dH{j + 1}{k};
                    end
                    H{k} = prob.H0 + drive;
                end
                models{i} = struct('H', {H}, 'tags', {{'H0', 'X1', 'X2', 'X3', 'X4'}}, ...
                    'dH', {dH});
            end
    end
end

function u = read_controls(path, n_controls, tau)
%READ_CONTROLS Control arrays (n_controls x tau) of every row of a controllers.csv.
    [hdr, data] = read_header_csv(path);
    u = cell(1, size(data, 1));
    for i = 1:size(data, 1)
        u{i} = zeros(n_controls, tau);
        for j = 1:n_controls
            c0 = find(strcmp(hdr, sprintf('u%d_0', j)));
            u{i}(j, :) = data(i, c0:c0 + tau - 1);
        end
    end
end

function row = structure_row(H, dH, dt, target, ft)
%STRUCTURE_ROW Every column of one controller and structure except the first two.
    q = 8;
    U0 = qrobustness.propagator(H, dt);
    F0 = qrobustness.gate_fidelity(U0, target);
    F0wc = qrobustness.worstcase.worst_case_amplitude(U0, target);
    beta = acos(ft) - acos(min(1, F0));
    beta_wc = acos(ft) - acos(min(1, F0wc));
    row = {F0, F0wc, beta, beta_wc};
    n = 0;
    phase = 0;
    forms = {'trace', 'spectral', 'spectral'};
    budgets = [beta, beta, beta_wc];
    for j = 1:3
        r = qrobustness.berberich.circuit_static_margin(H, dH, dt, budgets(j), forms{j});
        if ~r.resolved
            error('run_circuit_comparison:Unresolved', ...
                'the static search did not resolve a crossing');
        end
        row = [row, {r.m, r.m_plus, r.m_minus}]; %#ok<AGROW>
        n = n + r.n_evals;
        phase = max(phase, r.max_phase);
    end
    tv = qrobustness.berberich.circuit_trajectory_coefficients(H, dH, dt, q);
    row = [row, {n, phase, ...
        qrobustness.berberich.circuit_trajectory_margin(tv, beta, 'trace'), ...
        qrobustness.berberich.circuit_trajectory_margin(tv, beta, 'spectral'), ...
        qrobustness.berberich.circuit_trajectory_margin(tv, beta_wc, 'spectral'), ...
        tv.a_gram, tv.a_tri}];
    % Rounding can put a fidelity one unit above 1 here; best_shift_margin
    % and the fs margins reject that. Python passes F0 as computed (at most
    % 1 there on these ensembles).
    Fc = min(F0, 1);
    Fcwc = min(F0wc, 1);
    err = 1 - Fc;
    mb_ind = qrobustness.berberich.best_shift_margin(H, dH, dt, ft, err, 'independent');
    mb_sys = qrobustness.berberich.best_shift_margin(H, dH, dt, ft, err, 'systematic');
    fs = qrobustness.timevarying.fs_margin(dH, dt, Fc, ft);
    chord = qrobustness.lengthspace.chord_coefficients_radius( ...
        qrobustness.lengthspace.chord_ray_coefficients(H, {dH}, dt, 1, q), beta);
    box = qrobustness.timevarying.chord_box_radius( ...
        qrobustness.timevarying.chord_box(H, {dH}, dt, 1, 'q', q), beta);
    fs_wc = qrobustness.worstcase.worst_case_fs_margin(dH, dt, Fcwc, ft);
    chord_wc = qrobustness.lengthspace.chord_coefficients_radius( ...
        qrobustness.worstcase.worst_case_ray_coefficients(H, {dH}, dt, 1, q), beta_wc);
    box_wc = qrobustness.worstcase.worst_case_box_radius( ...
        qrobustness.worstcase.worst_case_box(H, {dH}, dt, 1, q), beta_wc);
    row = [row, {mb_ind.m, mb_sys.m, fs.r_fs, chord, box, fs_wc.r, chord_wc, box_wc}];
end

function name = engine_name()
%ENGINE_NAME 'octave' under Octave, 'matlab' under MATLAB.
    if qrobustness.compat.is_octave()
        name = 'octave';
    else
        name = 'matlab';
    end
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later

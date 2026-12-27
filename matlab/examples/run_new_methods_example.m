% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_new_methods_example(varargin)
%RUN_NEW_METHODS_EXAMPLE Sensitivity-aware, worst-case and input-specific
%   certificates on the CNOT ensemble.
%   Writes new_methods_<FT>.csv: each committed CNOT controller
%   (data/controllers/cnot_tf4_K20_lbfgs) and structure H0, X1, X2;
%   average- and worst-case one-step path-length and sensitivity-aware
%   radii; trajectory-box radii; continued static margins with those radii
%   and evaluation counts.
%   Writes input_gauge_<FT>.csv: input-specific gauge of a unit common
%   dephasing-rate offset against its diamond gauge, first controllers at
%   nominal rates 0, 0.01, 0.05 and 0.1.
%   Columns, rows, order and number format ('%.12e') as Python.
%
%   Name-value options:
%     'root'              - repository root (default: detected)
%     'out'               - output directory (default results/new-methods-<engine>)
%     'FT'                - threshold F_T (default 0.999)
%     'controllers'       - first N controllers (default 0 = all)
%     'input_controllers' - input-gauge table controllers (default 10)
%     'input_pieces'      - quadrature pieces per interval there (default 64)
%
%   Peer of scripts/run_new_methods_example.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'controllers', 0);
    addParameter(p, 'input_controllers', 10);
    addParameter(p, 'input_pieces', 64);
    parse(p, varargin{:});
    opt = p.Results;
    for name = {'FT', 'controllers', 'input_controllers', 'input_pieces'}
        if ischar(opt.(name{1})); opt.(name{1}) = str2double(opt.(name{1})); end
    end
    ft = opt.FT;
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    addpath(fullfile(opt.root, 'matlab', 'examples'));
    if isempty(opt.out)
        engine = 'matlab';
        if qrobustness.compat.is_octave(); engine = 'octave'; end
        opt.out = fullfile(opt.root, 'results', ['new-methods-' engine]);
    end
    m = model();
    us = read_controllers(fullfile(opt.root, 'data', 'controllers', 'cnot_tf4_K20_lbfgs', ...
        'controllers.csv'), m.tau);
    if opt.controllers > 0
        us = us(1:min(opt.controllers, numel(us)));
    end

    headers = {'controller', 'structure', 'F0', 'F0_wc', 'r_path', 'r_chord', 'r_path_wc', ...
        'r_chord_wc', 'box_path', 'box_chord', 'box_chord_wc', 'M_path', 'n_path', ...
        'M_chord', 'n_chord', 'M_wc', 'n_wc'};
    rows = cell(0, numel(headers));
    tags = {'H0', 'X1', 'X2'};
    for ci = 1:numel(us)
        u = us{ci};
        H_list = cell(1, m.tau);
        dHs = {cell(1, m.tau), cell(1, m.tau), cell(1, m.tau)};
        for k = 1:m.tau
            H_list{k} = m.H0 + u(1, k) * m.X1 + u(2, k) * m.X2;
            dHs{1}{k} = m.H0;
            dHs{2}{k} = u(1, k) * m.X1;
            dHs{3}{k} = u(2, k) * m.X2;
        end
        for j = 1:3
            rows(end + 1, :) = [{ci, tags{j}}, structure_row(m, H_list, dHs{j}, ft)]; %#ok<AGROW>
        end
        fprintf('controller %d/%d\n', ci, numel(us));
    end
    write_rows(fullfile(opt.out, sprintf('new_methods_%g.csv', ft)), headers, rows, [1, 13, 15, 17]);
    write_rows(fullfile(opt.out, sprintf('input_gauge_%g.csv', ft)), ...
        {'controller', 'nominal_rate', 'input_gauge', 'quadrature_part', 'diamond_gauge', 'ratio'}, ...
        input_rows(m, us, [0.0, 0.01, 0.05, 0.1], opt.input_controllers, opt.input_pieces), 1);
end

function m = model()
    [m.H0, m.X1, m.X2, m.CNOT] = cnot_model();
    m.tf = 4.0;
    m.tau = 20;
    m.dt = m.tf / m.tau;
    m.q = 8;
end

function us = read_controllers(path, tau)
    [~, cols] = qrobustness.compat.read_table_csv(path);
    n = numel(cols('u1_0'));
    us = cell(1, n);
    for i = 1:n
        u = zeros(2, tau);
        for k = 1:tau
            c1 = cols(sprintf('u1_%d', k - 1));
            c2 = cols(sprintf('u2_%d', k - 1));
            u(:, k) = [c1(i); c2(i)];
        end
        us{i} = u;
    end
end

function row = structure_row(m, H_list, dH, ft)
    dt = m.dt;
    q = m.q;
    build = @(mu) shifted(H_list, dH, mu(1));
    fid = @(s) qrobustness.gate_fidelity(qrobustness.propagator(build(s), dt), m.CNOT);
    fid_wc = @(s) qrobustness.worstcase.worst_case_amplitude( ...
        qrobustness.propagator(build(s), dt), m.CNOT);
    F0 = fid(0);
    F0wc = fid_wc(0);
    budget = qrobustness.lengthspace.angle_budget(F0, ft);
    budget_wc = qrobustness.lengthspace.angle_budget(F0wc, ft);
    fs = qrobustness.timevarying.fs_margin(dH, dt, F0, ft);
    chord = qrobustness.lengthspace.chord_coefficients_radius( ...
        qrobustness.lengthspace.chord_ray_coefficients(H_list, {dH}, dt, 1, q), budget);
    wfs = qrobustness.worstcase.worst_case_fs_margin(dH, dt, F0wc, ft);
    chord_wc = qrobustness.lengthspace.chord_coefficients_radius( ...
        qrobustness.worstcase.worst_case_ray_coefficients(H_list, {dH}, dt, 1, q), budget_wc);
    box = qrobustness.timevarying.chord_box_radius( ...
        qrobustness.timevarying.chord_box(H_list, {dH}, dt, 1, 'q', q), budget);
    box_wc = qrobustness.worstcase.worst_case_box_radius( ...
        qrobustness.worstcase.worst_case_box(H_list, {dH}, dt, 1, q), budget_wc);
    angular = qrobustness.multiparam.chord_radius_fn(build, {dH}, dt, 0, 1, ft, q);
    path_radius = @(F, s) path_step(F, ft, fs.speed);
    [M_path, n_path] = continued(fid, path_radius, ft);
    [M_chord, n_chord] = continued(fid, angular, ft);
    radius_wc = qrobustness.worstcase.worst_case_radius_fn(build, {dH}, dt, 0, 1, ft, q);
    [M_wc, n_wc] = continued(fid_wc, radius_wc, ft);
    row = {F0, F0wc, fs.r_fs, chord, wfs.r, chord_wc, fs.r_fs, box, box_wc, ...
        M_path, n_path, M_chord, n_chord, M_wc, n_wc};
end

function H = shifted(H_list, dH, mu)
    H = cell(1, numel(H_list));
    for k = 1:numel(H_list)
        H{k} = H_list{k} + mu * dH{k};
    end
end

function r = path_step(F, ft, speed)
    b = qrobustness.lengthspace.angle_budget(F, ft);
    r = 0;
    if b > 0 && speed > 0
        r = b / speed;
    end
end

function [M, n] = continued(fid, radius, ft)
    % Positive-ray continued margin and its evaluation count.
    res = qrobustness.iterative_margin(fid, 1.0, ft, 'omega', [0, Inf], ...
        'safe_radius_at_fn', radius, 'return_diagnostics', true, 'margin_tol', 1e-8);
    M = res.M_plus;
    n = res.n_evals;
end

function rows = input_rows(m, us, rates, n, q)
    % Input-specific versus diamond gauge of a common dephasing-rate offset.
    % The quadrature remainder uses ||-i[H, .]||_dia = spread(H) and
    % ||D[Z_1] + D[Z_2]||_dia = 4.
    Z = [1, 0; 0, -1];
    I2 = eye(2);
    deph = qrobustness.lindblad.dissipator(kron(Z, I2)) + qrobustness.lindblad.dissipator(kron(I2, Z));
    rows = cell(0, 6);
    for ci = 1:min(n, numel(us))
        u = us{ci};
        for g = rates
            G0 = cell(1, m.tau);
            spreads = zeros(1, m.tau);
            for k = 1:m.tau
                H = m.H0 + u(1, k) * m.X1 + u(2, k) * m.X2;
                G0{k} = qrobustness.lindblad.hamiltonian_superop(H) + g * deph;
                w = eig((H + H') / 2);
                spreads(k) = max(w) - min(w) + 4.0 * g;
            end
            dnorm = @(S) known_dnorm(S, G0, spreads, deph);
            gauge = qrobustness.lindblad.input_gauge(G0, {repmat({deph}, 1, m.tau)}, m.dt, ...
                'x', 1.0, 'q', q, 'dnorm', dnorm);
            diamond = 0.5 * m.tf * 4.0;
            rows(end + 1, :) = {ci, g, gauge.value, gauge.correction, diamond, ...
                gauge.value / diamond}; %#ok<AGROW>
        end
    end
end

function v = known_dnorm(S, G0, spreads, deph)
    % The closed-form bound of a generator the gauge was given (the Python
    % driver looks it up by object identity).
    if isequal(S, deph)
        v = 4.0;
        return
    end
    for k = 1:numel(G0)
        if isequal(S, G0{k})
            v = spreads(k);
            return
        end
    end
    error('qrobustness:examples:dnorm', 'no closed-form bound for this generator');
end

function write_rows(path, headers, rows, int_cols)
    % Python's write(): floats as '%.12e', integers as they are.
    out = cell(size(rows));
    for i = 1:size(rows, 1)
        for j = 1:size(rows, 2)
            v = rows{i, j};
            if ischar(v)
                out{i, j} = v;
            elseif any(j == int_cols)
                out{i, j} = sprintf('%d', v);
            elseif isinf(v)
                out{i, j} = strrep(sprintf('%g', v), 'Inf', 'inf');
            elseif isnan(v)
                out{i, j} = 'nan';
            else
                out{i, j} = sprintf('%.12e', v);
            end
        end
    end
    qrobustness.compat.write_table_csv(path, headers, out);
    fprintf('Wrote %s\n', path);
end

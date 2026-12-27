function run_klr_continuation(varargin)
%RUN_KLR_CONTINUATION Static continuation with the Kosut-Lidar-Rabitz radius
%   on the CNOT ensemble.
%
%   Every frozen CNOT controller (data/controllers/cnot_tf4_K20_lbfgs) and
%   multiplicative structure H0, X1, X2: qrobustness.iterative_margin on
%   both signs (safe_radius_at_fn, margin_tol 1e-8, default band and
%   evaluation limit). Radius recomputed at each centre on trace amplitude
%   F: path-length (path); sensitivity-aware ray (chord,
%   qrobustness.multiparam.chord_radius_fn); KLR constant-class margin
%   relative to the achieved gate at the margin-maximising shift (klr,
%   qrobustness.kosut.klr_radius_fn). Same three on worst-case amplitude
%   F_wc (path_wc, chord_wc with
%   qrobustness.worstcase.worst_case_radius_fn, klr_wc).
%
%   Writes klr_continuation_<FT>.csv, columns and order as Python.
%   t_* wall times in seconds are not compared.
%
%   Name-value options:
%     'root'        - repository root (default: detected)
%     'out'         - output directory (default results/new-methods-<engine>)
%     'FT'          - threshold F_T (default 0.999)
%     'controllers' - first n controllers (default 0 = all; Python
%                     --controllers)
%     'part'        - [k n]: controllers k, k + n, k + 2n, ... (default [] =
%                     all), for a run split into n processes
%     'merge_from'  - part directories: merge tables in controller order
%                     into 'out' and compute nothing
%
%   Peer of scripts/run_klr_continuation.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'controllers', 0);
    addParameter(p, 'part', []);
    addParameter(p, 'merge_from', {});
    parse(p, varargin{:});
    opt = p.Results;
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', ['new-methods-' engine_name()]);
    end
    ft = opt.FT;
    name = sprintf('klr_continuation_%g.csv', ft);
    if ~isempty(opt.merge_from)
        merge_part_tables(fullfile(opt.out, name), ...
            cellfun(@(d) fullfile(d, name), opt.merge_from, 'UniformOutput', false));
        fprintf('Wrote %s\n', fullfile(opt.out, name));
        return
    end
    tau = 20;
    dt = 4 / tau;
    [H0, X1, X2, CNOT] = cnot_model();
    rules = {'path', 'chord', 'klr', 'path_wc', 'chord_wc', 'klr_wc'};
    tags = {'H0', 'X1', 'X2'};

    [hdr, data] = read_header_csv(fullfile(opt.root, 'data', 'controllers', ...
        'cnot_tf4_K20_lbfgs', 'controllers.csv'));
    n = size(data, 1);
    if opt.controllers > 0
        n = min(n, opt.controllers);
    end
    u1c = find(strcmp(hdr, 'u1_0'));
    u2c = find(strcmp(hdr, 'u2_0'));

    headers = {'controller', 'structure', 'F0', 'F0_wc', 'r_path', 'r_chord', ...
        'r_klr', 'r_path_wc', 'r_chord_wc', 'r_klr_wc'};
    for r = 1:numel(rules)
        headers = [headers, strcat({'M_', 'Mup_', 'n_', 'c_', 'status_', 't_'}, ...
            rules{r})]; %#ok<AGROW>
    end
    rows = cell(0, numel(headers));
    idx = 1:n;
    if ~isempty(opt.part)
        idx = opt.part(1):opt.part(2):n;
    end
    for ci = idx
        u = [data(ci, u1c:u1c + tau - 1); data(ci, u2c:u2c + tau - 1)];
        H_list = cell(1, tau);
        for k = 1:tau
            H_list{k} = H0 + u(1, k) * X1 + u(2, k) * X2;
        end
        dHs = {repmat({H0}, 1, tau), ...
            arrayfun(@(a) a * X1, u(1, :), 'UniformOutput', false), ...
            arrayfun(@(a) a * X2, u(2, :), 'UniformOutput', false)};
        for j = 1:numel(tags)
            row = [{ci, tags{j}}, structure_row(H_list, dHs{j}, dt, CNOT, ft, rules)];
            rows(end + 1, :) = row; %#ok<AGROW>
        end
        fprintf('controller %d done\n', ci);
    end
    path = fullfile(opt.out, name);
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
end

function row = structure_row(H_list, dH, dt, Uf, ft, rules)
%STRUCTURE_ROW One-step radii and the six continuations for one structure.
    q = 8;
    build_s = @(s) add_lists(H_list, dH, s);
    build = @(mu) build_s(mu(1));
    fid = @(s) qrobustness.gate_fidelity(qrobustness.propagator(build_s(s), dt), Uf);
    fid_wc = @(s) qrobustness.worstcase.worst_case_amplitude( ...
        qrobustness.propagator(build_s(s), dt), Uf);
    % Rounding can put a fidelity one unit above 1 here; fs_margin rejects
    % that. NumPy gave at most 1 on these controllers.
    F0 = min(fid(0), 1);
    F0wc = min(fid_wc(0), 1);
    fs = qrobustness.timevarying.fs_margin(dH, dt, F0, ft);
    fs_wc = qrobustness.worstcase.worst_case_fs_margin(dH, dt, F0wc, ft);
    klr = qrobustness.kosut.klr_radius_fn(build_s, dH, dt, ft);
    radius = { ...
        @(F, s) path_radius(F, ft, fs.speed), ...
        qrobustness.multiparam.chord_radius_fn(build, {dH}, dt, 0, 1, ft, q), ...
        klr, ...
        @(F, s) path_radius(F, ft, fs_wc.speed), ...
        qrobustness.worstcase.worst_case_radius_fn(build, {dH}, dt, 0, 1, ft, q), ...
        klr};
    fids = {fid, fid, fid, fid_wc, fid_wc, fid_wc};
    c = qrobustness.lengthspace.chord_ray_coefficients(H_list, {dH}, dt, 1, q);
    cwc = qrobustness.worstcase.worst_case_ray_coefficients(H_list, {dH}, dt, 1, q);
    row = {F0, F0wc, fs.r_fs, ...
        qrobustness.lengthspace.chord_coefficients_radius(c, ...
            qrobustness.lengthspace.angle_budget(F0, ft)), ...
        klr(F0, 0), fs_wc.r, ...
        qrobustness.lengthspace.chord_coefficients_radius(cwc, ...
            qrobustness.lengthspace.angle_budget(F0wc, ft)), ...
        klr(F0wc, 0)};
    for r = 1:numel(rules)
        row = [row, continued(fids{r}, radius{r}, ft)]; %#ok<AGROW>
    end
end

function r = path_radius(F, ft, speed)
%PATH_RADIUS The path-length radius budget / speed (0 without a budget).
    b = qrobustness.lengthspace.angle_budget(F, ft);
    if b > 0 && speed > 0
        r = b / speed;
    else
        r = 0;
    end
end

function out = continued(fid, radius, ft)
%CONTINUED Both-sign continued margin with evaluation, centre and time counts.
    count_centres('reset');
    counted = @(F, s) count_centres(radius, F, s);
    t = tic;
    res = qrobustness.iterative_margin(fid, 1.0, ft, 'safe_radius_at_fn', counted, ...
        'return_diagnostics', true, 'margin_tol', 1e-8);
    out = {res.M, res.M_upper, res.n_evals, count_centres('get'), ...
        [res.status_minus '/' res.status_plus], toc(t)};
end

function r = count_centres(radius, F, s)
%COUNT_CENTRES radius(F, s), counting the calls; 'reset' and 'get' manage the count.
    persistent calls
    if isempty(calls)
        calls = 0;
    end
    if ischar(radius)
        if strcmp(radius, 'reset')
            calls = 0;
        end
        r = calls;
        return
    end
    calls = calls + 1;
    r = radius(F, s);
end

function out = add_lists(A, B, mu)
%ADD_LISTS A{k} + mu B{k}, interval by interval.
    out = cell(size(A));
    for k = 1:numel(A)
        out{k} = A{k} + mu * B{k};
    end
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

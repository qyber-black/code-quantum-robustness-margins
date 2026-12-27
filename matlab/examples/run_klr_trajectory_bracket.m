function run_klr_trajectory_bracket(varargin)
%RUN_KLR_TRAJECTORY_BRACKET Both ends of Kosut-Lidar-Rabitz trajectory radius M^K_tv.
%
%   Every controller and structure of the KLR ensembles: single-qubit pi
%   pulse, CNOT ensemble, CNOT duration sweep, three-qubit ensemble,
%   four-qubit chain. Bracket of
%   qrobustness.kosut.trajectory_margin_brackets for trace amplitude F_0
%   and worst-case amplitude F_wc. Single-qubit pulse uses F_0 = 1, as its
%   driver. Lower end: trajectory margin of the other drivers. Upper end:
%   bounds the radius Theorem 1 certifies with the exact trajectory
%   measures, for every constant shift of both families.
%
%   Writes klr_tv_bracket_<ens>_<FT>.csv, <ens> in single_qubit, cnot,
%   duration, threeq, scaling4q; columns and order as Python.
%
%   Name-value options:
%     'root', 'out' - repository root, output directory (default
%                     results/time-bandwidth-bound-<engine>)
%     'FT'          - threshold (default 0.999)
%     'ensembles'   - cell of ensemble names (default all)
%     'limit'       - first N controllers of each ensemble (default 0, all)
%
%   Peer of scripts/run_klr_trajectory_bracket.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'ensembles', {'single_qubit', 'cnot', 'duration', 'threeq', 'scaling4q'});
    addParameter(p, 'limit', 0);
    parse(p, varargin{:});
    opt = p.Results;
    for f = {'FT', 'limit'}
        if ischar(opt.(f{1}))
            opt.(f{1}) = str2double(opt.(f{1}));
        end
    end
    if ischar(opt.ensembles)
        opt.ensembles = {opt.ensembles};
    end
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', ['time-bandwidth-bound-' engine_name()]);
    end
    for i = 1:numel(opt.ensembles)
        ens = opt.ensembles{i};
        switch ens
            case 'single_qubit'
                [headers, rows] = single_qubit(opt);
            case 'cnot'
                [headers, rows] = cnot(opt);
            case 'duration'
                [headers, rows] = duration(opt);
            case 'threeq'
                [headers, rows] = threeq(opt);
            case 'scaling4q'
                [headers, rows] = scaling4q(opt);
            otherwise
                error('run_klr_trajectory_bracket:Ensemble', 'unknown ensemble %s', ens);
        end
        path = fullfile(opt.out, sprintf('klr_tv_bracket_%s_%g.csv', ens, opt.FT));
        qrobustness.compat.write_table_csv(path, headers, rows);
        fprintf('Wrote %s\n', path);
    end
end

function names = bracket_headers()
%BRACKET_HEADERS The bracket columns, in the order of the Python driver.
    names = {};
    for t = {'', 'wc'}
        tag = t{1};
        sfx = '';
        if ~isempty(tag)
            sfx = '_wc';
        end
        names = [names, {['KMtv' tag '_lo'], ['KMtv' tag '_hi'], ['KMtv' tag '_hi_shift'], ...
            ['klr_shift' sfx], ['klr_family' sfx], ['klr_shift_hi' sfx], ...
            ['klr_family_hi' sfx], ['klr_gap' sfx]}]; %#ok<AGROW>
    end
    names = [names, {'wavgtraj', 'wavgtraj_lo', 'wdevtraj', 'wdevtraj_lo', 'pieces'}];
end

function vals = bracket_values(H_list, dH, dt, ft, F0, Fwc, nominal)
%BRACKET_VALUES The bracket columns for one structure (average and worst case).
    eps0 = [max(0, 1 - F0), max(0, 1 - Fwc)];
    if ~nominal
        eps0 = [0, 0];
    end
    pair = qrobustness.kosut.trajectory_margin_brackets(H_list, dH, dt, ft, eps0);
    vals = {};
    for i = 1:2
        b = pair{i};
        vals = [vals, {b.lo, b.hi, b.hi_at_shift, b.shift, b.family, b.d_hi, ...
            b.family_hi, b.gap}]; %#ok<AGROW>
    end
    a = pair{1};
    vals = [vals, {a.rates.w_avg_traj, a.w_avg_traj_lo, a.rates.w_dev_traj, ...
        a.w_dev_traj_lo, a.pieces}];
end

function [F0, Fwc] = fidelities(H_list, dt, target)
%FIDELITIES Trace and worst-case amplitudes of the nominal gate.
    U = qrobustness.propagator(H_list, dt);
    F0 = qrobustness.gate_fidelity(U, target);
    Fwc = qrobustness.worstcase.worst_case_amplitude(U, target);
end

function n = limited(n, opt)
%LIMITED The first opt.limit of n controllers (all when 0).
    if opt.limit > 0
        n = min(n, opt.limit);
    end
end

function [headers, rows] = single_qubit(opt)
%SINGLE_QUBIT The pi pulse with amplitude and detuning structures.
    X = [0, 1; 1, 0];
    Z = [1, 0; 0, -1];
    H = repmat({0.5 * pi * X}, 1, 8);
    [F0, Fwc] = fidelities(H, 1 / 8, [0, -1i; -1i, 0]);
    names = {'amplitude', 'detuning'};
    structs = {0.5 * pi * X, 0.5 * Z};
    headers = [{'structure', 'fid', 'fidwc'}, bracket_headers()];
    rows = cell(0, numel(headers));
    for i = 1:limited(2, opt)
        rows(end + 1, :) = [{names{i}, F0, Fwc}, ...
            bracket_values(H, repmat(structs(i), 1, 8), 1 / 8, opt.FT, F0, Fwc, false)]; %#ok<AGROW>
        fprintf('  single_qubit: %d rows\n', size(rows, 1));
    end
end

function [headers, rows] = cnot(opt)
%CNOT The CNOT ensemble, structures H0, X1, X2.
    [H0, X1, X2, CNOT] = cnot_model();
    [hdr, data] = read_header_csv(fullfile(opt.root, 'data', 'controllers', ...
        'cnot_tf4_K20_lbfgs', 'controllers.csv'));
    headers = [{'controller', 'seed', 'structure', 'fid', 'fidwc'}, bracket_headers()];
    rows = cell(0, numel(headers));
    for ci = 1:limited(size(data, 1), opt)
        u = zeros(2, 20);
        for j = 1:2
            c0 = find(strcmp(hdr, sprintf('u%d_0', j)));
            u(j, :) = data(ci, c0:c0 + 19);
        end
        seed = data(ci, strcmp(hdr, 'seed'));
        H = cell(1, 20);
        D = {repmat({H0}, 1, 20), cell(1, 20), cell(1, 20)};
        for k = 1:20
            H{k} = H0 + u(1, k) * X1 + u(2, k) * X2;
            D{2}{k} = u(1, k) * X1;
            D{3}{k} = u(2, k) * X2;
        end
        [F0, Fwc] = fidelities(H, 0.2, CNOT);
        tags = {'H0', 'X1', 'X2'};
        for t = 1:3
            rows(end + 1, :) = [{ci, seed, tags{t}, F0, Fwc}, ...
                bracket_values(H, D{t}, 0.2, opt.FT, F0, Fwc, true)]; %#ok<AGROW>
        end
        fprintf('  cnot: %d rows\n', size(rows, 1));
    end
end

function [headers, rows] = duration(opt)
%DURATION The CNOT duration sweep, structure X1.
    [H0, X1, X2, CNOT] = cnot_model();
    ctrls = jsondecode(fileread(fullfile(opt.root, 'results', 'cnot-enclosed', ...
        'duration_sweep_controllers.json')));
    if ~iscell(ctrls)
        ctrls = num2cell(ctrls);
    end
    headers = [{'tf', 'tau', 'seed', 'structure', 'fid', 'fidwc'}, bracket_headers()];
    rows = cell(0, numel(headers));
    for i = 1:limited(numel(ctrls), opt)
        c = ctrls{i};
        tau = c.tau;
        dt = c.tf / tau;
        u = hex_matrix(c.u);
        H = cell(1, tau);
        dH = cell(1, tau);
        for k = 1:tau
            H{k} = H0 + u(1, k) * X1 + u(2, k) * X2;
            dH{k} = u(1, k) * X1;
        end
        [F0, Fwc] = fidelities(H, dt, CNOT);
        rows(end + 1, :) = [{sprintf('%g', c.tf), tau, c.seed, 'X1', F0, Fwc}, ...
            bracket_values(H, dH, dt, opt.FT, F0, Fwc, true)]; %#ok<AGROW>
        fprintf('  duration: %d rows\n', size(rows, 1));
    end
end

function [headers, rows] = threeq(opt)
%THREEQ The three-qubit ensemble, structures H0, H1, H2.
    ctrl_dir = fullfile(opt.root, 'data', 'controllers', 'problem9_tf15_K32_quasi-newton');
    problem = qrobustness.load_problem(fullfile(ctrl_dir, 'problem9.mat'));
    controllers = qrobustness.load_controllers(fullfile(ctrl_dir, 'controllers.csv'), 1e-4);
    headers = [{'controller', 'structure', 'fid', 'fidwc'}, bracket_headers()];
    rows = cell(0, numel(headers));
    tags = {'H0', 'H1', 'H2'};
    for i = 1:limited(numel(controllers), opt)
        c = controllers{i};
        dt = c.tf / c.tau;
        for t = 1:3
            H = qrobustness.perturbed_hamiltonians(problem.H0, problem.H1, problem.H2, ...
                c.u1, c.u2, tags{t}, 0);
            dH = qrobustness.dH_structure(problem.H0, problem.H1, problem.H2, ...
                c.u1, c.u2, tags{t});
            [F0, Fwc] = fidelities(H, dt, problem.Uf);
            rows(end + 1, :) = [{i, tags{t}, F0, Fwc}, ...
                bracket_values(H, dH, dt, opt.FT, F0, Fwc, true)]; %#ok<AGROW>
        end
        fprintf('  threeq: %d rows\n', size(rows, 1));
    end
end

function [headers, rows] = scaling4q(opt)
%SCALING4Q The four-qubit chain, structures H0, X1..X4.
    data_dir = fullfile(opt.root, 'data', 'controllers', 'chain4q_tf24_K96_lbfgs');
    prob = qrobustness.compat.read_npz(fullfile(data_dir, 'problem.npz'));
    tau = double(prob.tau);
    dt = double(prob.tf) / tau;
    XS = {prob.X1, prob.X2, prob.X3, prob.X4};
    [hdr, data] = read_header_csv(fullfile(data_dir, 'controllers.csv'));
    headers = [{'controller', 'seed', 'structure', 'fid', 'fidwc'}, bracket_headers()];
    rows = cell(0, numel(headers));
    tags = {'H0', 'X1', 'X2', 'X3', 'X4'};
    for ci = 1:limited(size(data, 1), opt)
        u = zeros(4, tau);
        for j = 1:4
            c0 = find(strcmp(hdr, sprintf('u%d_0', j)));
            u(j, :) = data(ci, c0:c0 + tau - 1);
        end
        seed = data(ci, strcmp(hdr, 'seed'));
        H = cell(1, tau);
        D = cell(1, 5);
        D{1} = repmat({prob.H0}, 1, tau);
        for k = 1:tau
            Hk = prob.H0;
            for j = 1:4
                Hk = Hk + u(j, k) * XS{j};
            end
            H{k} = Hk;
        end
        for j = 1:4
            D{j + 1} = cell(1, tau);
            for k = 1:tau
                D{j + 1}{k} = u(j, k) * XS{j};
            end
        end
        [F0, Fwc] = fidelities(H, dt, prob.Uf);
        for t = 1:5
            rows(end + 1, :) = [{ci, seed, tags{t}, F0, Fwc}, ...
                bracket_values(H, D{t}, dt, opt.FT, F0, Fwc, true)]; %#ok<AGROW>
        end
        fprintf('  scaling4q: %d rows\n', size(rows, 1));
    end
end

function u = hex_matrix(cells)
%HEX_MATRIX The control matrix from the nested lists of hexadecimal floats.
    if ischar(cells)
        cells = {cells};
    end
    if iscell(cells) && ~isempty(cells) && iscell(cells{1})
        u = zeros(numel(cells), numel(cells{1}));
        for j = 1:numel(cells)
            for k = 1:numel(cells{j})
                u(j, k) = hex_float(cells{j}{k});
            end
        end
    else
        cells = cellstr(cells);
        u = reshape(cellfun(@hex_float, cells), size(cells));
    end
end

function x = hex_float(s)
%HEX_FLOAT Exact value of a C99 hexadecimal float such as '-0x1.8p+3'.
    s = strtrim(s);
    negative = s(1) == '-';
    if negative
        s = s(2:end);
    end
    tok = regexp(s, '^0x([0-9a-fA-F])\.([0-9a-fA-F]+)p([+-]?\d+)$', 'tokens', 'once');
    if isempty(tok)
        error('run_klr_trajectory_bracket:Hex', 'not a hexadecimal float: %s', s);
    end
    frac = hex2dec(tok{2}) * 2^(-4 * numel(tok{2}));
    x = (hex2dec(tok{1}) + frac) * 2^str2double(tok{3});
    if negative
        x = -x;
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

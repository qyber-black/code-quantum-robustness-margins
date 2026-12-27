function run_duration_sweep(varargin)
%RUN_DURATION_SWEEP CNOT-model certificates against gate duration.
%
%   Controllers from scripts/run_duration_sweep.py: five per t_f in
%   {2, 4, 8, 16, 32}, tau = max(10, 5 t_f). Synthesis is Python only.
%   Stored bit for bit in hexadecimal by scripts/certify_surveys.py
%   dump-duration (results/cnot-enclosed/duration_sweep_controllers.json).
%   For X1: M, r_0, r_FS, M^K and M^K_tv (margin-maximising scalar shift,
%   smallest trajectory bound) and the two shifts.
%
%   Writes duration_sweep_<FT>.csv, columns and order as Python:
%   tf, tau, seed, fid, M, r0, rfs, KM, KMtv, KMshift, KMtvshift.
%
%   Name-value options:
%     'root'        - repository root (default: detected)
%     'out'         - output directory (default results/cnot-<engine>)
%     'FT'          - threshold F_T (default 0.999)
%     'controllers' - JSON file of controllers (default
%                     results/cnot-enclosed/duration_sweep_controllers.json)
%
%   Peer of scripts/run_duration_sweep.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'controllers', '');
    parse(p, varargin{:});
    opt = p.Results;
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', ['cnot-' engine_name()]);
    end
    if isempty(opt.controllers)
        opt.controllers = fullfile(opt.root, 'results', 'cnot-enclosed', ...
            'duration_sweep_controllers.json');
    end
    ft = opt.FT;
    eta = 1e-6;
    margin_tol = 1e-8;
    dim = 4;
    [H0, X1, X2, CNOT] = cnot_model();

    text = fileread(opt.controllers);
    ctrls = jsondecode(text);
    if ~iscell(ctrls)
        ctrls = num2cell(ctrls);
    end
    headers = {'tf', 'tau', 'seed', 'fid', 'M', 'r0', 'rfs', 'KM', 'KMtv', ...
        'KMshift', 'KMtvshift'};
    rows = cell(0, numel(headers));
    for i = 1:numel(ctrls)
        c = ctrls{i};
        tf = c.tf;
        tau = c.tau;
        dt = tf / tau;
        u = hex_matrix(c.u);
        H_list = cell(1, tau);
        dH = cell(1, tau);
        for k = 1:tau
            H_list{k} = H0 + u(1, k) * X1 + u(2, k) * X2;
            dH{k} = u(1, k) * X1;
        end
        F0 = qrobustness.gate_fidelity(qrobustness.propagator(H_list, dt), CNOT);
        % Rounding can put a fidelity one unit above 1 here; fs_margin
        % rejects that. NumPy gave at most 1 on these controllers.
        F0 = min(F0, 1);
        if F0 <= ft
            continue
        end
        C = qrobustness.structure_constant('control', X1, dt, tau, u(1, :));
        L = qrobustness.lipschitz_constant(ft, dim, C);
        fid_fn = @(mu) qrobustness.gate_fidelity( ...
            qrobustness.propagator(add_lists(H_list, dH, mu), dt), CNOT);
        res = qrobustness.iterative_margin(fid_fn, L, ft, 'mu0', 0, ...
            'eta', eta, 'margin_tol', margin_tol);
        fs = qrobustness.timevarying.fs_margin(dH, dt, F0, ft);
        klr = qrobustness.kosut.shifted_rates(H_list, dH, dt, ft, 1 - F0);
        KM = qrobustness.kosut.margin(klr.constant, ft, 1 - F0);
        KMtv = qrobustness.kosut.margin(klr.trajectory, ft, 1 - F0, ...
            'angular', 'trajectory');
        rows(end + 1, :) = {tf, tau, c.seed, F0, res.M, ...
            qrobustness.timevarying.uniform_margin(L, F0, ft), fs.r_fs, KM, ...
            KMtv, klr.constant.shift, klr.trajectory.shift}; %#ok<AGROW>
        fprintf('tf=%5.1f seed %d: M=%.3e rfs=%.3e KMtv=%.3e\n', tf, c.seed, ...
            res.M, fs.r_fs, KMtv);
    end
    path = fullfile(opt.out, sprintf('duration_sweep_%g.csv', ft));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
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
        % jsondecode returns an equal-length list of lists of strings as a
        % char matrix or a cell matrix, depending on the engine.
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
    % Every group matches at least one character: Octave drops empty tokens.
    tok = regexp(s, '^0x([0-9a-fA-F])\.([0-9a-fA-F]+)p([+-]?\d+)$', 'tokens', 'once');
    if isempty(tok)
        error('run_duration_sweep:Hex', 'not a hexadecimal float: %s', s);
    end
    % At most 13 digits (52 bits): the integer is exact in a double.
    frac = hex2dec(tok{2}) * 2^(-4 * numel(tok{2}));
    x = (hex2dec(tok{1}) + frac) * 2^str2double(tok{3});
    if negative
        x = -x;
    end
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

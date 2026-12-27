function run_scaling_example(varargin)
%RUN_SCALING_EXAMPLE Closed-system certificates on the frozen four-qubit chain.
%
%   Ensemble and model from scripts/run_scaling_example.py:
%   data/controllers/chain4q_tf24_K96_lbfgs/, controllers.csv and
%   problem.npz with H0, X1..X4, Haar-random target Uf, tf = 24, tau = 96.
%   Synthesis is Python only.
%   Per controller, p = 5 multiplicative structures H0, X1..X4: M, r_0,
%   r_FS, M^K and M^K_tv (margin-maximising scalar shift, smallest
%   trajectory bound, with the shifts), joint polytope l2 inradius, and
%   fidelity evaluations and steps of M.
%
%   Writes scaling4q_margins_<FT>.csv, columns and order as Python.
%
%   Name-value options:
%     'root'        - repository root (default: detected)
%     'out'         - output directory (default results/scaling-<engine>)
%     'FT'          - threshold F_T (default 0.999)
%     'controllers' - first n controllers (default 0 = all)
%
%   Peer of scripts/run_scaling_example.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'controllers', 0);
    parse(p, varargin{:});
    opt = p.Results;
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', ['scaling-' engine_name()]);
    end
    ft = opt.FT;
    eta = 1e-6;
    margin_tol = 1e-8;
    nq = 4;
    dim = 2^nq;
    data_dir = fullfile(opt.root, 'data', 'controllers', 'chain4q_tf24_K96_lbfgs');
    prob = qrobustness.compat.read_npz(fullfile(data_dir, 'problem.npz'));
    tf = prob.tf;
    tau = prob.tau;
    dt = tf / tau;
    XS = {prob.X1, prob.X2, prob.X3, prob.X4};
    tags = {'H0', 'X1', 'X2', 'X3', 'X4'};

    [hdr, data] = read_header_csv(fullfile(data_dir, 'controllers.csv'));
    n = size(data, 1);
    if opt.controllers > 0
        n = min(n, opt.controllers);
    end
    headers = {'controller', 'seed', 'fid', 'err'};
    for t = 1:numel(tags)
        headers = [headers, strcat({'M_', 'r0_', 'rfs_', 'KM_', 'KMtv_', ...
            'KMshift_', 'KMtvshift_'}, tags{t})]; %#ok<AGROW>
    end
    headers = [headers, {'inradius_l2', 'n_evals_iter', 'n_steps_iter', ...
        'n_evals_fs', 'n_evals_kosut'}];
    rows = cell(n, numel(headers));
    for ci = 1:n
        u = zeros(nq, tau);
        for j = 1:nq
            c0 = find(strcmp(hdr, sprintf('u%d_0', j)));
            u(j, :) = data(ci, c0:c0 + tau - 1);
        end
        H_list = cell(1, tau);
        for k = 1:tau
            H = prob.H0;
            for j = 1:nq
                H = H + u(j, k) * XS{j};
            end
            H_list{k} = H;
        end
        F0 = qrobustness.gate_fidelity(qrobustness.propagator(H_list, dt), prob.Uf);
        % Rounding can put a fidelity one unit above 1 here; fs_margin
        % rejects that. NumPy gave at most 1 on these controllers.
        F0 = min(F0, 1);
        dHs = cell(1, 1 + nq);
        dHs{1} = repmat({prob.H0}, 1, tau);
        L = zeros(1, 1 + nq);
        L(1) = qrobustness.lipschitz_constant(ft, dim, ...
            qrobustness.structure_constant('drift', prob.H0, dt, tau));
        for j = 1:nq
            dHs{j + 1} = arrayfun(@(a) a * XS{j}, u(j, :), 'UniformOutput', false);
            L(j + 1) = qrobustness.lipschitz_constant(ft, dim, ...
                qrobustness.structure_constant('control', XS{j}, dt, tau, u(j, :)));
        end
        row = {ci, data(ci, strcmp(hdr, 'seed')), F0, 1 - F0};
        n_evals = 0;
        n_steps = 0;
        for j = 1:numel(tags)
            dH = dHs{j};
            fid_fn = @(mu) qrobustness.gate_fidelity( ...
                qrobustness.propagator(add_lists(H_list, dH, mu), dt), prob.Uf);
            res = qrobustness.iterative_margin(fid_fn, L(j), ft, 'mu0', 0, ...
                'eta', eta, 'margin_tol', margin_tol, 'return_diagnostics', true);
            n_evals = n_evals + res.n_evals;
            n_steps = n_steps + res.n_steps;
            fs = qrobustness.timevarying.fs_margin(dH, dt, F0, ft);
            klr = qrobustness.kosut.shifted_rates(H_list, dH, dt, ft, 1 - F0);
            KM = qrobustness.kosut.margin(klr.constant, ft, 1 - F0);
            KMtv = qrobustness.kosut.margin(klr.trajectory, ft, 1 - F0, ...
                'angular', 'trajectory');
            row = [row, {res.M, qrobustness.timevarying.uniform_margin(L(j), F0, ft), ...
                fs.r_fs, KM, KMtv, klr.constant.shift, klr.trajectory.shift}]; %#ok<AGROW>
        end
        P = qrobustness.multiparam.safe_polytope(zeros(1, numel(L)), L, F0, ft);
        % r_FS and M^K are closed-form and cost no fidelity evaluation.
        row = [row, {P.inradius_l2, n_evals, n_steps, 0, 0}]; %#ok<AGROW>
        rows(ci, :) = row;
        fprintf('ctrl %d/%d: fid=%.8f M_X1=%.3e [%d evals]\n', ci, n, F0, ...
            row{strcmp(headers, 'M_X1')}, n_evals);
    end
    path = fullfile(opt.out, sprintf('scaling4q_margins_%g.csv', ft));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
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

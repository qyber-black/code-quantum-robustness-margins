function run_cnot_case_study(varargin)
%RUN_CNOT_CASE_STUDY Margin suite on the frozen two-qubit CNOT ensemble.
%
%   Ensemble from scripts/run_cnot_case_study.py
%   (data/controllers/cnot_tf4_K20_lbfgs/controllers.csv; synthesis is
%   Python only) on the always-on Ising cnot_model, X1, X2, t_f = 4, tau = 20.
%   Per controller, multiplicative H0, X1, X2: iterated margin M, uniform
%   time-varying radii r_0 and r_FS, Kosut M^K and M^K_tv at the
%   margin-maximising scalar shift (qrobustness.kosut.shifted_rates),
%   joint polytope inradii, and common-rate local-dephasing margin with
%   its true crossing.
%
%   Writes cnot_margins_<FT>.csv, columns and order as Python.
%   Difference: dephasing uses closed-form diamond norm 2n = 4
%   (qrobustness.lindblad.common_rate_local_dnorm); Python uses the
%   verified SDP value (4.0000000728). r0_gamma differs by that factor;
%   M_gamma by at most its bracket.
%
%   Name-value options:
%     'root'        - repository root (default: detected)
%     'out'         - output directory (default results/cnot-<engine>)
%     'FT'          - threshold F_T (default 0.999)
%     'controllers' - first n controllers (default 0 = all)
%
%   Peer of scripts/run_cnot_case_study.py.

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
        opt.out = fullfile(opt.root, 'results', ['cnot-' engine_name()]);
    end

    [H0, X1, X2, CNOT] = cnot_model();
    tf = 4;
    tau = 20;
    dt = tf / tau;
    dim = 4;
    eta = 1e-6;
    margin_tol = 1e-8;
    margin_tol_open = 1e-6;
    ft = opt.FT;
    ft_pro = ft^2;
    tags = {'H0', 'X1', 'X2'};

    [hdr, data] = read_header_csv(fullfile(opt.root, 'data', 'controllers', ...
        'cnot_tf4_K20_lbfgs', 'controllers.csv'));
    n = size(data, 1);
    if opt.controllers > 0
        n = min(n, opt.controllers);
    end
    seeds = data(:, strcmp(hdr, 'seed'));
    u1c = find(strcmp(hdr, 'u1_0'));
    u2c = find(strcmp(hdr, 'u2_0'));

    Z = [1, 0; 0, -1];
    G_gamma = qrobustness.lindblad.dissipator(kron(Z, eye(2))) ...
        + qrobustness.lindblad.dissipator(kron(eye(2), Z));
    dn = qrobustness.lindblad.common_rate_local_dnorm(2);
    fprintf('dnorm(dephasing) = %.6f (%s)\n', dn.value, dn.status);
    L_gamma = qrobustness.lindblad.rate_lipschitz(dn.value, tf);

    headers = {'controller', 'seed', 'fid', 'err'};
    for t = 1:3
        headers = [headers, strcat({'M_', 'r0_', 'rfs_', 'KM_', 'KMtv_', ...
            'KMshift_', 'KMtvshift_'}, tags{t})]; %#ok<AGROW>
    end
    headers = [headers, {'inradius_l2', 'inradius_linf', 'M_gamma', ...
        'r0_gamma', 'gamma_star'}];
    rows = cell(n, numel(headers));
    for ci = 1:n
        u = [data(ci, u1c:u1c + tau - 1); data(ci, u2c:u2c + tau - 1)];
        H_list = cell(1, tau);
        for k = 1:tau
            H_list{k} = H0 + u(1, k) * X1 + u(2, k) * X2;
        end
        F0 = qrobustness.gate_fidelity(qrobustness.propagator(H_list, dt), CNOT);
        % Rounding can put a fidelity one unit above 1 here; fs_margin
        % rejects that. NumPy gave at most 1 on these controllers.
        F0 = min(F0, 1);
        dHs = {repmat({H0}, 1, tau), scaled(X1, u(1, :)), scaled(X2, u(2, :))};
        C = [qrobustness.structure_constant('drift', H0, dt, tau), ...
             qrobustness.structure_constant('control', X1, dt, tau, u(1, :)), ...
             qrobustness.structure_constant('control', X2, dt, tau, u(2, :))];
        L = zeros(1, 3);
        for j = 1:3
            L(j) = qrobustness.lipschitz_constant(ft, dim, C(j));
        end
        row = {ci, seeds(ci), F0, 1 - F0};
        for j = 1:3
            dH = dHs{j};
            fid_fn = @(mu) qrobustness.gate_fidelity( ...
                qrobustness.propagator(add_lists(H_list, dH, mu), dt), CNOT);
            res = qrobustness.iterative_margin(fid_fn, L(j), ft, 'mu0', 0, ...
                'eta', eta, 'margin_tol', margin_tol);
            r0 = qrobustness.timevarying.uniform_margin(L(j), F0, ft);
            fs = qrobustness.timevarying.fs_margin(dH, dt, F0, ft, r0);
            klr = qrobustness.kosut.shifted_rates(H_list, dH, dt, ft, 1 - F0);
            KM = qrobustness.kosut.margin(klr.constant, ft, 1 - F0);
            KMtv = qrobustness.kosut.margin(klr.trajectory, ft, 1 - F0, ...
                'angular', 'trajectory');
            row = [row, {res.M, r0, fs.r_fs, KM, KMtv, klr.constant.shift, ...
                klr.trajectory.shift}]; %#ok<AGROW>
        end
        P = qrobustness.multiparam.safe_polytope(zeros(1, 3), L, F0, ft);
        row = [row, {P.inradius_l2, P.inradius_linf}]; %#ok<AGROW>

        GH = cell(1, tau);
        for k = 1:tau
            GH{k} = qrobustness.lindblad.hamiltonian_superop(H_list{k});
        end
        F_pro = @(gamma) qrobustness.lindblad.process_fidelity( ...
            qrobustness.lindblad.channel(add_lists(GH, ...
            repmat({G_gamma}, 1, tau), gamma), dt), CNOT);
        F0p = F_pro(0);
        if F0p > ft_pro
            om = qrobustness.lindblad.open_margin(F_pro, L_gamma, ft_pro, ...
                'margin_tol', margin_tol_open);
            row = [row, {om.M_plus, (F0p - ft_pro) / L_gamma, ...
                true_crossing(F_pro, ft_pro, om.M_plus)}]; %#ok<AGROW>
        else
            row = [row, {NaN, NaN, NaN}]; %#ok<AGROW>
        end
        rows(ci, :) = row;
        fprintf('ctrl %2d/%d: fid=%.8f M_X1=%.3e KMtv_X1=%.3e M_gamma=%.3e\n', ...
            ci, n, F0, row{strcmp(headers, 'M_X1')}, ...
            row{strcmp(headers, 'KMtv_X1')}, row{strcmp(headers, 'M_gamma')});
    end
    path = fullfile(opt.out, sprintf('cnot_margins_%g.csv', ft));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
end

function out = scaled(X, f)
%SCALED The multiplicative control structure f_k X, one per interval.
    out = cell(1, numel(f));
    for k = 1:numel(f)
        out{k} = f(k) * X;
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

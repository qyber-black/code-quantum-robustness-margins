% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_open_threshold_sweep(varargin)
%RUN_OPEN_THRESHOLD_SWEEP Sweep dissipative certificates over the fidelity threshold.
%
%   First n main-ensemble controllers, both common-rate local channels
%   (dephasing, amplitude damping), FT in {0.99, 0.999, 0.9999}: one-step
%   rate radius r_0, bisected true crossing gamma* on F^pro with threshold
%   FT^2, and their ratio. A controller enters a threshold cohort only if
%   F^pro_0 - FT^2 > 1e-12.
%
%   Writes, columns as Python:
%     open_threshold_sweep.csv  - controller, channel, FT, F0_pro, r0,
%                                 gamma_star, ratio
%     open_threshold_cohort.csv - channel, FT, n_eligible, n_controllers
%
%   Name-value options (no 'FT': the sweep covers the thresholds):
%     'root'        - repository root (default: detected)
%     'out'         - output directory (default results/lindblad-margin-matlab)
%     'max_error'   - nominal error filter (default 1e-4)
%     'controllers' - first n controllers (default 10)
%
%   Peer of scripts/run_open_threshold_sweep.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'max_error', 1e-4);
    addParameter(p, 'controllers', 10);
    parse(p, varargin{:});
    opt = p.Results;

    % THRESHOLDS, CROSSING_SWEEP_STEPS and ELIGIBILITY_TOL of the Python driver.
    thresholds = [0.99, 0.999, 0.9999];
    crossing_steps = 50;
    eligibility_tol = 1e-12;
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', 'lindblad-margin-matlab');
    end

    ctrl_dir = fullfile(opt.root, 'data', 'controllers', ...
        'problem9_tf15_K32_quasi-newton');
    problem = qrobustness.load_problem(fullfile(ctrl_dir, 'problem9.mat'));
    controllers = qrobustness.load_controllers( ...
        fullfile(ctrl_dir, 'controllers.csv'), opt.max_error);
    controllers = controllers(1:min(opt.controllers, numel(controllers)));
    nq = problem.n_qubits;

    channels = {'dephasing', 'amp_damping'};
    G_chan = {dissipator_sum(qrobustness.lindblad.local_ops([1, 0; 0, -1], nq)), ...
              dissipator_sum(qrobustness.lindblad.local_ops([0, 0; 1, 0], nq))};
    % Closed-form diamond norm 2n for both families; no SDP.
    dn = qrobustness.lindblad.common_rate_local_dnorm(nq);
    for j = 1:numel(channels)
        fprintf('dnorm(%s) = %.6f\n', channels{j}, dn.value_certified);
    end

    headers = {'controller', 'channel', 'FT', 'F0_pro', 'r0', 'gamma_star', 'ratio'};
    rows = cell(0, numel(headers));
    for ci = 1:numel(controllers)
        c = controllers{ci};
        dt = c.tf / c.tau;
        GH = cell(1, c.tau);
        for k = 1:c.tau
            GH{k} = qrobustness.lindblad.hamiltonian_superop( ...
                problem.H0 + c.u1(k) * problem.H1 + c.u2(k) * problem.H2);
        end
        for j = 1:numel(channels)
            L = qrobustness.lindblad.rate_lipschitz(dn.value_certified, c.tf);
            Fpro = @(g) rate_fidelity(GH, G_chan{j}, g, dt, problem.Uf);
            F0 = Fpro(0);
            for ft = thresholds
                ft_pro = ft^2;
                if F0 - ft_pro <= eligibility_tol
                    % Not nominally safe at this threshold: not in the cohort.
                    continue
                end
                r0 = (F0 - ft_pro) / L;
                gs = true_crossing(Fpro, ft_pro, r0, 'steps', crossing_steps);
                rows(end + 1, :) = {ci, channels{j}, ft, F0, r0, gs, gs / r0}; %#ok<AGROW>
            end
        end
        fprintf('ctrl %d/%d done\n', ci, numel(controllers));
    end
    if isempty(rows)
        error('qrobustness:examples:NoRows', 'refusing to write open_threshold_sweep with no rows');
    end
    path = fullfile(opt.out, 'open_threshold_sweep.csv');
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);

    % Cohort size per channel and threshold.
    cohort = cell(numel(channels) * numel(thresholds), 4);
    row = 0;
    for j = 1:numel(channels)
        for ft = thresholds
            row = row + 1;
            n_eligible = sum(strcmp(rows(:, 2), channels{j}) & [rows{:, 3}]' == ft);
            cohort(row, :) = {channels{j}, ft, n_eligible, numel(controllers)};
            fprintf('cohort %s FT=%g: %d/%d eligible\n', channels{j}, ft, ...
                n_eligible, numel(controllers));
        end
    end
    path = fullfile(opt.out, 'open_threshold_cohort.csv');
    qrobustness.compat.write_table_csv(path, ...
        {'channel', 'FT', 'n_eligible', 'n_controllers'}, cohort);
    fprintf('Wrote %s\n', path);
end

function G = dissipator_sum(ops)
    % Sum of the unit-rate dissipators of the jump operators in ops.
    G = qrobustness.lindblad.dissipator(ops{1});
    for q = 2:numel(ops)
        G = G + qrobustness.lindblad.dissipator(ops{q});
    end
end

function F = rate_fidelity(GH, G_chan, g, dt, Uf)
    % Process fidelity at one rate of the channel family.
    G = cellfun(@(base) base + g * G_chan, GH, 'UniformOutput', false);
    F = qrobustness.lindblad.process_fidelity( ...
        qrobustness.lindblad.channel(G, dt), Uf);
end

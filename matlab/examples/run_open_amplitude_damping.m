% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_open_amplitude_damping(varargin)
%RUN_OPEN_AMPLITUDE_DAMPING Amplitude-damping and joint two-rate margins on the
%   main ensemble.
%
%   Each controller, common-rate local amplitude damping
%   V_q = sigma_-^(q) (rate gamma_-) and local dephasing (rate gamma_z):
%   certified margin on gamma_- and bisected true crossing. Equal-rate
%   diagonal: free certified radius of L_z gamma_z + L_- gamma_- <=
%   F^pro_0 - FT^2, iterated margin and true crossing. Both diamond norms
%   are closed form 2n. Skip controllers with F^pro_0 <= FT^2.
%
%   Writes open_amp_<FT>.csv, columns as Python: controller, fid, err,
%   F_pro_0, L_z, L_amp, M_amp, r0_amp, amp_star, conservatism_amp,
%   g_cert_diag, M_diag, g_star_diag, conservatism_diag,
%   conservatism_diag_iter.
%
%   Name-value options:
%     'root'        - repository root (default: detected)
%     'out'         - output directory (default results/lindblad-margin-matlab)
%     'FT'          - threshold F_T (default 0.999)
%     'max_error'   - nominal error filter (default 1e-4)
%     'controllers' - first n controllers (default 0 = all)
%
%   Peer of scripts/run_open_amplitude_damping.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'max_error', 1e-4);
    addParameter(p, 'controllers', 0);
    parse(p, varargin{:});
    opt = p.Results;

    % Same value as MARGIN_TOL in the Python driver.
    margin_tol = 1e-6;
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', 'lindblad-margin-matlab');
    end
    ft_pro = opt.FT^2;

    ctrl_dir = fullfile(opt.root, 'data', 'controllers', ...
        'problem9_tf15_K32_quasi-newton');
    problem = qrobustness.load_problem(fullfile(ctrl_dir, 'problem9.mat'));
    controllers = qrobustness.load_controllers( ...
        fullfile(ctrl_dir, 'controllers.csv'), opt.max_error);
    if opt.controllers > 0
        controllers = controllers(1:min(opt.controllers, numel(controllers)));
    end
    nq = problem.n_qubits;
    sm = [0, 0; 1, 0];
    G_z = dissipator_sum(qrobustness.lindblad.local_ops([1, 0; 0, -1], nq));
    G_amp = dissipator_sum(qrobustness.lindblad.local_ops(sm, nq));
    % Closed-form diamond norm 2n for both families
    % (run_dnorm_certificates checks it).
    dn_z = qrobustness.lindblad.common_rate_local_dnorm(nq);
    dn_amp = qrobustness.lindblad.common_rate_local_dnorm(nq);
    fprintf('dnorm(dephasing) = %.6f (%s); dnorm(amp damping) = %.6f (%s)\n', ...
        dn_z.value, dn_z.status, dn_amp.value, dn_amp.status);

    headers = {'controller', 'fid', 'err', 'F_pro_0', 'L_z', 'L_amp', 'M_amp', ...
        'r0_amp', 'amp_star', 'conservatism_amp', 'g_cert_diag', 'M_diag', ...
        'g_star_diag', 'conservatism_diag', 'conservatism_diag_iter'};
    rows = cell(0, numel(headers));
    for ci = 1:numel(controllers)
        c = controllers{ci};
        dt = c.tf / c.tau;
        L_z = qrobustness.lindblad.rate_lipschitz(dn_z.value, c.tf);
        L_amp = qrobustness.lindblad.rate_lipschitz(dn_amp.value, c.tf);
        GH = cell(1, c.tau);
        for k = 1:c.tau
            GH{k} = qrobustness.lindblad.hamiltonian_superop( ...
                problem.H0 + c.u1(k) * problem.H1 + c.u2(k) * problem.H2);
        end
        Fpro = @(gz, ga) two_rate_fidelity(GH, G_z, G_amp, gz, ga, dt, problem.Uf);
        F0 = Fpro(0, 0);
        if F0 <= ft_pro
            continue
        end
        surplus = F0 - ft_pro;

        % Amplitude-damping margin and true crossing.
        F_amp = @(g) Fpro(0, g);
        om = qrobustness.lindblad.open_margin(F_amp, L_amp, ft_pro, ...
            'margin_tol', margin_tol);
        M_amp = om.M_plus;
        amp_star = true_crossing(F_amp, ft_pro, M_amp);

        % Equal-rate diagonal: free radius, iterated margin, true crossing.
        g_cert = surplus / (L_z + L_amp);
        F_diag = @(g) Fpro(g, g);
        om_d = qrobustness.lindblad.open_margin(F_diag, L_z + L_amp, ft_pro, ...
            'margin_tol', margin_tol);
        M_diag = om_d.M_plus;
        g_star = true_crossing(F_diag, ft_pro, M_diag);

        rows(end + 1, :) = {ci, c.fid, c.error, F0, L_z, L_amp, M_amp, ...
            surplus / L_amp, amp_star, amp_star / M_amp, g_cert, M_diag, g_star, ...
            g_star / g_cert, g_star / M_diag}; %#ok<AGROW>
        fprintf('ctrl %2d/%d: M_amp=%.3e amp*=%.3e (%.3fx)  diag free=%.3e iter=%.3e true=%.3e (%.3fx)\n', ...
            ci, numel(controllers), M_amp, amp_star, amp_star / M_amp, g_cert, ...
            M_diag, g_star, g_star / M_diag);
    end
    if isempty(rows)
        error('qrobustness:examples:NoRows', 'refusing to write open_amp with no rows');
    end
    path = fullfile(opt.out, sprintf('open_amp_%g.csv', opt.FT));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
end

function G = dissipator_sum(ops)
    % Sum of the unit-rate dissipators of the jump operators in ops.
    G = qrobustness.lindblad.dissipator(ops{1});
    for q = 2:numel(ops)
        G = G + qrobustness.lindblad.dissipator(ops{q});
    end
end

function F = two_rate_fidelity(GH, G_z, G_amp, gz, ga, dt, Uf)
    % Process fidelity at the dephasing rate gz and the damping rate ga.
    G = cellfun(@(base) base + gz * G_z + ga * G_amp, GH, 'UniformOutput', false);
    F = qrobustness.lindblad.process_fidelity( ...
        qrobustness.lindblad.channel(G, dt), Uf);
end

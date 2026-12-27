function run_single_qubit_example(varargin)
%RUN_SINGLE_QUBIT_EXAMPLE Single-qubit pi-pulse: certified margins versus analytic result.
%
%   Resonant pi-pulse (X gate), T = 1, Omega = pi, tau = 8.
%   Amplitude error Omega sigma_x / 2 (F = cos(delta pi / 2)); detuning
%   sigma_z / 2 (generalised Rabi formula).
%   Per structure: M with M_upper, analytic crossing delta*, r_0, r_FS;
%   adversarial upper witness m_adv on the time-varying margin
%   (qrobustness.timevarying.adversarial_upper_bound, seed 1, four legacy
%   starts, L-BFGS-B peer); M^K, M^K_tv, M^{K,tri}_tv at the
%   margin-maximising scalar shift with the qubit dual-grid bracket.
%   Error if numerical fidelity differs from analytic by 1e-12 or more.
%
%   Writes single_qubit_<FT>.csv, columns and order as Python.
%
%   Name-value options:
%     'root' - repository root (default: detected)
%     'out'  - output directory (default results/single-qubit-<engine>)
%     'FT'   - threshold F_T (default 0.999)
%
%   Peer of scripts/run_single_qubit_example.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    parse(p, varargin{:});
    opt = p.Results;
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', ['single-qubit-' engine_name()]);
    end
    ft = opt.FT;
    T = 1;
    tau = 8;
    omega = pi;
    dt = T / tau;
    dim = 2;
    eta = 1e-6;
    margin_tol = 1e-8;
    exact_tol = 1e-12;
    check_fractions = [0.25, 0.5, 1.0];
    adversary_span = 1.05;
    adversary_seed = 1;
    X = [0, 1; 1, 0];
    Z = [1, 0; 0, -1];

    H = 0.5 * omega * X;
    H_list = repmat({H}, 1, tau);
    Uf = expm(-1i * T * H);
    F0 = qrobustness.gate_fidelity(qrobustness.propagator(H_list, dt), Uf);
    if abs(F0 - 1) >= exact_tol
        error('run_single_qubit_example:Nominal', ...
            'nominal fidelity %.17g is not 1 to %g', F0, exact_tol);
    end
    % Exact pi pulse has F0 = 1. This propagator can round it one unit
    % above 1, which fs_margin rejects. NumPy gives exactly 1.
    F0 = min(F0, 1);

    names = {'amplitude', 'detuning'};
    structures = {repmat({0.5 * omega * X}, 1, tau), repmat({0.5 * Z}, 1, tau)};
    headers = {'structure', 'M', 'M_upper', 'delta_star', 'r0', 'r_fs', 'm_adv', ...
        'adv_violated', 'KM', 'KM_tv', 'KM_tv_tri', 'wavgtraj_dual_lo', ...
        'wavgtraj_dual', 'klr_shift', 'klr_shift_tv'};
    rows = cell(numel(names), numel(headers));
    for s = 1:numel(names)
        tag = names{s};
        dH = structures{s};
        C = qrobustness.structure_constant('control', dH{1}, dt, tau, ones(1, tau));
        L = qrobustness.lipschitz_constant(ft, dim, C);
        fid_fn = @(mu) qrobustness.gate_fidelity( ...
            qrobustness.propagator(add_lists(H_list, dH, mu), dt), Uf);
        res = qrobustness.iterative_margin(fid_fn, L, ft, 'mu0', 0, 'eta', eta, ...
            'margin_tol', margin_tol);
        d_star = fzero(@(d) analytic_fidelity(tag, d, omega, T) - ft, [0, 1], ...
            optimset('TolX', 2e-12));

        r0 = qrobustness.timevarying.uniform_margin(L, F0, ft);
        fs = qrobustness.timevarying.fs_margin(dH, dt, F0, ft, r0);
        % Above the constant crossing a constant perturbation violates, so
        % the search has a witness.
        br = qrobustness.timevarying.adversarial_upper_bound(H_list, dH, dt, Uf, ...
            ft, fs.r, adversary_span * max(res.M_upper, fs.r), ...
            'seed', adversary_seed, 'n_starts', 4, 'starts', 'legacy', ...
            'maxiter', 200);

        klr = qrobustness.kosut.shifted_rates(H_list, dH, dt, ft);
        rates = klr.trajectory;
        KM = qrobustness.kosut.margin(klr.constant, ft);
        KMtv = qrobustness.kosut.margin(rates, ft, 0, 'angular', 'trajectory');
        tri = rates;
        tri.w_avg_traj = rates.w_avg_traj_tri;
        tri.w_dev_traj = rates.w_unc + rates.w_avg_traj_tri;
        KMtv_tri = qrobustness.kosut.margin(tri, ft, 0, 'angular', 'trajectory');

        for d = check_fractions * d_star
            gap = abs(fid_fn(d) - analytic_fidelity(tag, d, omega, T));
            if gap >= exact_tol
                error('run_single_qubit_example:Analytic', ...
                    '%s numerics disagree with the analytic fidelity at %.17g by %.3e', ...
                    tag, d, gap);
            end
        end
        rows(s, :) = {tag, res.M, res.M_upper, d_star, r0, fs.r_fs, br.m_adv, ...
            double(~isempty(br.delta_adv)), KM, KMtv, KMtv_tri, ...
            rates.w_avg_traj_dual_lo, rates.w_avg_traj_dual, ...
            klr.constant.shift, rates.shift};
        fprintf('%10s: M=%.6f (<= delta*=%.6f) r0=%.6f r_fs=%.6f m_adv=%.6f KM=%.6f KM_tv=%.6f\n', ...
            tag, res.M, d_star, r0, fs.r_fs, br.m_adv, KM, KMtv);
    end
    path = fullfile(opt.out, sprintf('single_qubit_%g.csv', ft));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
end

function F = analytic_fidelity(tag, delta, omega, T)
%ANALYTIC_FIDELITY Closed-form fidelity of either structure at the offset delta.
    if strcmp(tag, 'amplitude')
        F = abs(cos(0.5 * pi * delta));
    else
        og = sqrt(omega^2 + delta^2);
        F = abs(sin(0.5 * og * T)) * omega / og;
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

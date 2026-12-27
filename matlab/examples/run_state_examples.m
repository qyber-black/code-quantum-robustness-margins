% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_state_examples(varargin)
%RUN_STATE_EXAMPLES State-target examples of the xQRM paper.
%
%   Writes, columns and order as Python:
%     ghz_detuning_<FT>.csv     - GHZ preparation and hold, n = 1..6,
%                                 collective detuning
%     tfim_preparation_<FT>.csv - open TFIM ground state, L = 2..4,
%                                 h0 in {1, 0.5, 0.25}, parity sector
%     ghz_dephasing_<FT>.csv    - GHZ hold under common-rate local dephasing
%     closed_limit.csv          - H0, H1, H2 as Hamiltonian superoperators:
%                                 spread, verified closed form, solver-free
%                                 bound. sdp_raw and sdp_certified empty;
%                                 sdp_solver 'none' (no SDP solver here)
%     state_variance_<FT>.csv   - per controller, structure and initial state
%                                 (|100>, |+>): C_state, C_choi, int sigma_t dt
%
%   Name-value options:
%     'root'      - repository root (default: detected)
%     'out'       - output directory (default results/state-examples-matlab)
%     'FT'        - threshold F_T (default 0.999)
%     'max_error' - nominal error filter (default 1e-4)
%
%   Peer of scripts/run_state_examples.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'max_error', 1e-4);
    parse(p, varargin{:});
    opt = p.Results;
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', 'state-examples-matlab');
    end
    ctrl_dir = fullfile(opt.root, 'data', 'controllers', ...
        'problem9_tf15_K32_quasi-newton');
    problem = qrobustness.load_problem(fullfile(ctrl_dir, 'problem9.mat'));
    controllers = qrobustness.load_controllers( ...
        fullfile(ctrl_dir, 'controllers.csv'), opt.max_error);

    fT = opt.FT;
    [h, r] = ghz_detuning(fT);
    write(opt.out, sprintf('ghz_detuning_%g.csv', fT), h, r);
    [h, r] = tfim_preparation(fT);
    write(opt.out, sprintf('tfim_preparation_%g.csv', fT), h, r);
    [h, r] = ghz_dephasing(fT);
    write(opt.out, sprintf('ghz_dephasing_%g.csv', fT), h, r);
    [h, r] = closed_limit(problem);
    write(opt.out, 'closed_limit.csv', h, r);
    [h, r] = state_variance(problem, controllers);
    write(opt.out, sprintf('state_variance_%g.csv', fT), h, r);
end

function s = settings()
    % Python HOLD, N_MAX, TFIM_SITES, TFIM_FIELDS, CHAIN_LINKS, SUBSTEPS,
    % MARGIN_TOL, and DEFAULT_ETA of scripts/_drivers.py.
    s = struct('hold', 4, 'n_max', 6, 'tfim_sites', [2, 3, 4], ...
        'tfim_fields', [1.0, 0.5, 0.25], 'chain_links', 16, 'substeps', 64, ...
        'margin_tol', 1e-8, 'eta', 1e-6);
end

function write(out, name, headers, rows)
    % Write one table.
    path = fullfile(out, name);
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
end

function c = choi_speed(B_list, dt)
    % Choi speed dt sum_k ||traceless(B_k)||_F / sqrt(N).
    N = size(B_list{1}, 1);
    total = 0;
    for k = 1:numel(B_list)
        B = B_list{k};
        total = total + norm(B - trace(B) / N * eye(N), 'fro');
    end
    c = dt * total / sqrt(N);
end

function M = site_op(single, q, n)
    % single on site q (1-based) of n qubits.
    M = 1;
    for i = 1:n
        if i == q; M = kron(M, single); else; M = kron(M, eye(2)); end
    end
end

function [prep, hold_list, detuning, ghz] = ghz_problem(n, hold_count)
    % Nominal unit-interval Hamiltonians and the detuning.
    X = [0, 1; 1, 0];
    Y = [0, -1i; 1i, 0];
    Z = [1, 0; 0, -1];
    prep = {pi / 4 * site_op(Y, 1, n)};
    I = eye(2^n);
    for q = 1:n - 1
        prep{end + 1} = pi / 4 * (I - site_op(Z, q, n)) * (I - site_op(X, q + 1, n)); %#ok<AGROW>
    end
    hold_list = repmat({zeros(2^n)}, 1, hold_count);
    detuning = site_op(Z, 1, n);
    for q = 2:n
        detuning = detuning + site_op(Z, q, n);
    end
    detuning = detuning / 2;
    ghz = zeros(2^n, 1);
    ghz(1) = 1 / sqrt(2);
    ghz(end) = 1 / sqrt(2);
end

function [headers, rows] = ghz_detuning(fT)
    % GHZ preparation and hold under the collective detuning.
    s = settings();
    headers = {'n', 'C_state_hold', 'C_choi_hold', 'r_state_hold', ...
        'crossing_state_hold', 'f_at_r_state', 'r_gate_hold', ...
        'crossing_gate_hold', 'C_state_all', 'r_state_all', 'M_all', ...
        'M_upper_all', 'n_evals_all'};
    rows = cell(s.n_max, numel(headers));
    for n = 1:s.n_max
        [prep, hold_list, detuning, ghz] = ghz_problem(n, s.hold);
        zero = zeros(2^n, 1);
        zero(1) = 1;
        assert(qrobustness.states.state_fidelity(ghz, ...
            qrobustness.states.propagate_state(prep, 1.0, zero)) > 1 - 1e-12);
        % Hold only: the structure commutes, the bound is attained.
        dets = repmat({detuning}, 1, s.hold);
        C_hold = qrobustness.states.state_speed(dets, 1.0);
        r_state = acos(fT) / C_hold;
        exact_state = 2 * acos(fT) / (n * s.hold);
        s_gate = choi_speed(dets, 1.0);
        r_gate = acos(fT) / s_gate;
        exact_gate = 2 * acos(fT^(1.0 / n)) / s.hold;
        f_hold = qrobustness.states.state_fidelity(ghz, ...
            qrobustness.states.propagate_state( ...
                cellfun(@(d) r_state * d, dets, 'UniformOutput', false), 1.0, ghz));
        % Preparation and hold together, detuning throughout.
        allH = [prep, hold_list];
        C_all = qrobustness.states.state_speed(repmat({detuning}, 1, numel(allH)), 1.0);
        f_all = @(mu) qrobustness.states.state_fidelity(ghz, ...
            qrobustness.states.propagate_state( ...
                cellfun(@(h) h + mu * detuning, allH, 'UniformOutput', false), 1.0, zero));
        m = qrobustness.states.state_angular_margin(f_all, C_all, fT, ...
            'margin_tol', s.margin_tol, 'return_diagnostics', true, 'eta', s.eta);
        rows(n, :) = {n, C_hold, s_gate, r_state, exact_state, f_hold, r_gate, ...
            exact_gate, C_all, acos(fT) / C_all, m.M, m.M_upper, m.n_evals};
    end
end

function [H, dH_unit] = tfim(L, h)
    % Open TFIM chain -sum Z_i Z_{i+1} - h sum X_i, and -sum X_i.
    X = [0, 1; 1, 0];
    Z = [1, 0; 0, -1];
    zz = zeros(2^L);
    for i = 1:L - 1
        zz = zz + site_op(Z, i, L) * site_op(Z, i + 1, L);
    end
    xs = zeros(2^L);
    for i = 1:L
        xs = xs + site_op(X, i, L);
    end
    H = -zz - h * xs;
    dH_unit = -xs;
end

function P = parity(L)
    % Parity P = prod_j X_j; commutes with H and dH/dmu.
    P = 1;
    for i = 1:L
        P = kron(P, [0, 1; 1, 0]);
    end
end

function [mu, evals] = prep_continuation(f, gap_at, s_half, fT, sign_step, eta)
    % Re-centred continuation with the gapped-preparation radius.
    % Returns the certified prefix and the fidelity-evaluation count.
    mu = 0;
    evals = 0;
    thT = acos(fT);
    for k = 1:100000
        F = f(mu);
        evals = evals + 1;
        if F - fT < eta
            break
        end
        r = qrobustness.states.gapped_preparation_radius( ...
            thT - acos(min(F, 1.0)), gap_at(mu), s_half);
        if r <= 0
            break
        end
        mu = mu + sign_step * r;
    end
    mu = abs(mu);
end

function [lo, hi] = resolved_crossing(f, fT, start, sign_step)
    % Crossing beyond a safe start: outward search, then bisection.
    % Bracket: lo safe, hi unsafe; hi is Inf if none is found.
    tol = 1e-10;
    lo = start;
    step = max(start, 1e-6);
    hi = lo + step;
    while f(sign_step * hi) >= fT
        lo = hi;
        step = 2 * step;
        hi = lo + step;
        if hi > 1e3
            hi = Inf;
            return
        end
    end
    while (hi - lo) > tol * hi
        mid = 0.5 * (lo + hi);
        if f(sign_step * mid) >= fT; lo = mid; else; hi = mid; end
    end
end

function [headers, rows] = tfim_preparation(fT)
    % Gapped TFIM ground-state preparation in its parity sector.
    s = settings();
    headers = {'L', 'h0', 'parity', 'gap', 'gap_global', 'spread', ...
        'spread_global', 'C_prep_fd', 'C_prep_sigma', 'C_prep_spread', ...
        'r_one_step', 'r_integrated', 'angle_exact_at_r_integrated', ...
        'chain_bound_at_r_integrated', 'M_minus', 'evals_minus', ...
        'crossing_lo_minus', 'crossing_hi_minus', 'M_plus', 'evals_plus', ...
        'crossing_lo_plus', 'crossing_hi_plus'};
    rows = cell(0, numel(headers));
    for L = s.tfim_sites
        for h0 = s.tfim_fields
            [H0, dH_unit] = tfim(L, h0);
            dH = h0 * dH_unit;  % relative field error: dH/dmu
            P = parity(L);
            [chi, ~, gap_global] = qrobustness.states.nondegenerate_eigenvector(H0, 1);
            s_global = qrobustness.states.half_spread(dH);
            % Ground-state parity sector: restricted gap, spread and chain
            % bounds certify the same state.
            sector = qrobustness.states.symmetry_sector(H0, P, 1);
            [chi_s, ~, gap0] = qrobustness.states.nondegenerate_eigenvector(H0, 1, P);
            assert(qrobustness.states.state_fidelity(chi, chi_s) > 1 - 1e-12);
            s_sec = qrobustness.states.half_spread(dH, sector);

            ground = @(mu) ground_state(H0 + mu * dH);
            f = @(mu) qrobustness.states.state_fidelity(chi, ground(mu));
            gap_at = @(mu) ground_gap(H0 + mu * dH);

            hstep = 1e-6;
            p_plus = ground(hstep);
            p_minus = ground(-hstep);
            dpsi = (p_plus * (p_plus' * chi) - p_minus * (p_minus' * chi)) / (2 * hstep);
            c_fd = norm(dpsi - (chi' * dpsi) * chi);
            r1 = qrobustness.states.gapped_preparation_radius(acos(fT), gap0, s_sec);
            r_int = qrobustness.states.integrated_preparation_radius(acos(fT), gap0, s_sec);
            % Tightness at the integrated radius: exact preparation angle
            % and chained two-point bound over CHAIN_LINKS equal links.
            mus = linspace(0, r_int, s.chain_links + 1);
            chain_hs = arrayfun(@(mu) H0 + mu * dH, mus, 'UniformOutput', false);
            chain_bound = qrobustness.states.preparation_chain_angle(chain_hs, 1, [], P);
            exact_angle = qrobustness.states.fs_angle(chi, ground(r_int));
            row = {L, h0, round(real(chi' * P * chi)), gap0, gap_global, s_sec, ...
                s_global, c_fd, qrobustness.states.preparation_speed(dH, chi, gap0), ...
                qrobustness.states.preparation_speed(dH, chi, gap0, 'spread', sector), ...
                r1, r_int, exact_angle, chain_bound};
            for sign_step = [-1.0, 1.0]
                % The continuation uses the global gap and half-spread.
                [M, ev] = prep_continuation(f, gap_at, s_global, fT, sign_step, s.eta);
                [lo, hi] = resolved_crossing(f, fT, M, sign_step);
                row = [row, {M, ev, lo, hi}]; %#ok<AGROW>
            end
            rows(end + 1, :) = row; %#ok<AGROW>
        end
    end
end

function psi = ground_state(H)
    % Nondegenerate ground state of H.
    psi = qrobustness.states.nondegenerate_eigenvector(H, 1);
end

function gap = ground_gap(H)
    % Gap of the nondegenerate ground state of H on the whole space.
    [~, ~, gap] = qrobustness.states.nondegenerate_eigenvector(H, 1);
end

function [headers, rows] = ghz_dephasing(fT)
    % GHZ hold under common-rate local dephasing versus the analytic crossing.
    s = settings();
    headers = {'n', 'D_half', 'r_one_step', 'M', 'M_upper', 'n_evals', 'crossing'};
    rows = cell(s.n_max, numel(headers));
    qT = fT^2;
    for n = 1:s.n_max
        dn = qrobustness.lindblad.common_rate_local_dnorm(n);
        D = s.hold * dn.value_certified;
        L = D / 2;
        q = @(g) 0.5 * (1 + exp(-2 * n * g * s.hold));
        if n <= 4
            ghz = zeros(2^n, 1);
            ghz(1) = 1 / sqrt(2);
            ghz(end) = 1 / sqrt(2);
            ops = qrobustness.lindblad.local_dephasing_ops(n);
            Gz = qrobustness.lindblad.dissipator(ops{1});
            for k = 2:n
                Gz = Gz + qrobustness.lindblad.dissipator(ops{k});
            end
            for g = [1e-3, 1e-2, 0.1]
                rho = qrobustness.openstates.evolve_density( ...
                    repmat({g * Gz}, 1, s.hold), 1.0, ghz * ghz');
                assert(abs(real(ghz' * rho * ghz) - q(g)) < 1e-12);
            end
        end
        r0 = (1 - qT) / L;
        exact = -log(2 * qT - 1) / (2 * n * s.hold);
        m = qrobustness.openstates.open_state_fidelity_margin(q, D, qT, ...
            'omega', [0, Inf], 'margin_tol', s.margin_tol, ...
            'return_diagnostics', true, 'eta', s.eta);
        rows(n, :) = {n, L, r0, m.M_plus, m.M_upper_plus, m.n_evals, exact};
    end
end

function [headers, rows] = closed_limit(problem)
    % Hamiltonian-superoperator diamond norms: closed form and solver-free.
    headers = {'structure', 'spread', 'closed_form_certified', 'sdp_raw', ...
        'sdp_certified', 'sdp_solver', 'free_certified'};
    names = {'H0', 'H1', 'H2'};
    rows = cell(numel(names), numel(headers));
    for k = 1:numel(names)
        B = problem.(names{k});
        S = qrobustness.lindblad.hamiltonian_superop(B);
        w = sort(real(eig((B + B') / 2)));
        exact = qrobustness.lindblad.hamiltonian_dnorm(S);
        free = qrobustness.lindblad.diamond_norm(S);
        rows(k, :) = {names{k}, w(end) - w(1), exact.value_certified, [], [], ...
            'none', free.value_certified};
    end
end

function total = integrated_sigma(Hs, dt, B_list, psi0, substeps)
    % int_0^T sigma_t dt of the structure in the nominal state (Simpson).
    total = 0;
    psi = psi0(:);
    ts = linspace(0, dt, substeps + 1);
    h = ts(2) - ts(1);
    for k = 1:numel(Hs)
        H = (Hs{k} + Hs{k}') / 2;
        [V, D] = eig(H);
        w = real(diag(D));
        coeffs = V' * psi;
        vals = zeros(1, numel(ts));
        for i = 1:numel(ts)
            p = V * (exp(-1i * w * ts(i)) .* coeffs);
            v = B_list{k} * p;
            vals(i) = norm(v - (p' * v) * p);
        end
        total = total + h / 3 * (vals(1) + vals(end) + 4 * sum(vals(2:2:end - 1)) ...
            + 2 * sum(vals(3:2:end - 2)));
        psi = V * (exp(-1i * w * dt) .* coeffs);
    end
end

function [headers, rows] = state_variance(problem, controllers)
    % State speed, Choi speed and int sigma_t dt per controller, structure, state.
    s = settings();
    headers = {'controller', 'structure', 'state', 'C_state', 'C_choi', 'int_sigma'};
    dim = problem.dim;
    e100 = zeros(dim, 1);
    e100(5) = 1;  % |100>
    plus = ones(dim, 1) / sqrt(dim);
    states = {'e100', e100; 'plus', plus};
    names = {'H0', 'H1', 'H2'};
    rows = cell(0, numel(headers));
    for idx = 1:numel(controllers)
        c = controllers{idx};
        dt = c.tf / c.tau;
        Hs = cell(1, c.tau);
        lists = {cell(1, c.tau), cell(1, c.tau), cell(1, c.tau)};
        for k = 1:c.tau
            Hs{k} = problem.H0 + c.u1(k) * problem.H1 + c.u2(k) * problem.H2;
            lists{1}{k} = problem.H0;
            lists{2}{k} = c.u1(k) * problem.H1;
            lists{3}{k} = c.u2(k) * problem.H2;
        end
        for j = 1:numel(names)
            C_state = qrobustness.states.state_speed(lists{j}, dt);
            C_choi = choi_speed(lists{j}, dt);
            for st = 1:size(states, 1)
                rows(end + 1, :) = {idx, names{j}, states{st, 1}, C_state, C_choi, ...
                    integrated_sigma(Hs, dt, lists{j}, states{st, 2}, s.substeps)}; %#ok<AGROW>
            end
        end
    end
end

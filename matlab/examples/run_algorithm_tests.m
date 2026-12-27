% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_algorithm_tests(varargin)
%RUN_ALGORITHM_TESTS Checks of the continuation algorithm against known answers.
%   Writes rays_<FT>.csv: (1) single-qubit pi-pulse detuning ray at
%   F_T = 0.25 with Lipschitz and angular steps; (2) a curve that touches
%   F_T before crossing it; (3) the detuning ray with bounded evaluation
%   error, with and without the matching band.
%   Writes crosstalk_<FT>.csv: joint-gauge and angular radii and the
%   directional margin along (1, -1)/sqrt(2) for nearly dependent
%   structures u1 H1 and u1 (H1 + kappa H2) on the main ensemble.
%   Columns, rows and order as Python.
%
%   Name-value options:
%     'root'        - repository root (default: detected)
%     'out'         - output directory (default results/algorithm-tests-<engine>)
%     'FT'          - threshold F_T (default 0.999)
%     'controllers' - crosstalk on first N controllers (default 0 = all)
%
%   True crossings: SciPy brentq and bounded minimize_scalar ports
%   (same iterations, xtol 2e-12, rtol 4 eps; xatol 1e-12).
%   Sampled boundary directions:
%   qrobustness.multiparam.sphere_directions(2, 64, 0), NumPy stream.
%
%   Peer of scripts/run_algorithm_tests.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'controllers', 0);
    parse(p, varargin{:});
    opt = p.Results;
    for name = {'FT', 'controllers'}
        if ischar(opt.(name{1})); opt.(name{1}) = str2double(opt.(name{1})); end
    end
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        engine = 'matlab';
        if qrobustness.compat.is_octave(); engine = 'octave'; end
        opt.out = fullfile(opt.root, 'results', ['algorithm-tests-' engine]);
    end
    [headers, rows] = rays(opt.FT);
    qrobustness.compat.write_table_csv(fullfile(opt.out, sprintf('rays_%g.csv', opt.FT)), ...
        headers, rows);
    fprintf('Wrote %s\n', fullfile(opt.out, sprintf('rays_%g.csv', opt.FT)));
    [headers, rows] = crosstalk(opt.root, opt.FT, opt.controllers);
    qrobustness.compat.write_table_csv(fullfile(opt.out, sprintf('crosstalk_%g.csv', opt.FT)), ...
        headers, rows);
    fprintf('Wrote %s\n', fullfile(opt.out, sprintf('crosstalk_%g.csv', opt.FT)));
end

function [headers, rows] = crosstalk(root, ft, first)
    kappas = [1.0, 0.3, 0.1, 0.03, 0.01];
    eta = 1e-6;
    margin_tol = 1e-8;
    diag_dir = [1; -1] / sqrt(2);
    ctrl = fullfile(root, 'data', 'controllers', 'problem9_tf15_K32_quasi-newton');
    problem = qrobustness.load_problem(fullfile(ctrl, 'problem9.mat'));
    controllers = qrobustness.load_controllers(fullfile(ctrl, 'controllers.csv'), 1e-4);
    if first > 0
        controllers = controllers(1:min(first, numel(controllers)));
    end
    dim = problem.dim;
    H1 = problem.H1;
    H2 = problem.H2;
    sphere = qrobustness.multiparam.sphere_directions(2, 64, 0);
    headers = {'controller', 'kappa', 'gram_corr_max', 'r_poly_diag', 'r_gauge_diag', ...
        'r_ang_diag', 'gain_gauge', 'gain_ang', 'minF_gauge_boundary', ...
        'minF_ang_boundary', 'M_diag', 'Mupper_diag', 'nev_diag'};
    rows = cell(0, numel(headers));
    for idx = 1:numel(controllers)
        c = controllers{idx};
        tau = c.tau;
        dt = c.tf / tau;
        u1 = c.u1(:).';
        Hs = cell(1, tau);
        for k = 1:tau
            Hs{k} = problem.H0 + u1(k) * H1 + c.u2(k) * H2;
        end
        F0 = qrobustness.gate_fidelity(qrobustness.propagator(Hs, dt), problem.Uf);
        for kappa = kappas
            s0 = arrayfun(@(a) a * H1, u1, 'UniformOutput', false);
            s1 = arrayfun(@(a) a * (H1 + kappa * H2), u1, 'UniformOutput', false);
            fid = @(x) structure_fidelity(Hs, s0, s1, x, dt, problem.Uf);
            C = [qrobustness.structure_constant('control', H1, dt, tau, u1), ...
                 qrobustness.structure_constant('control', H1 + kappa * H2, dt, tau, u1)];
            L = [qrobustness.lipschitz_constant(ft, dim, C(1)); ...
                 qrobustness.lipschitz_constant(ft, dim, C(2))];
            G = qrobustness.multiparam.joint_gauge({s0, s1}, dt);
            A = qrobustness.multiparam.angular_gauge({s0, s1}, dt);
            surplus = F0 - ft;
            gauge_radius = @(d) qrobustness.lengthspace.margin_from(surplus, ...
                qrobustness.multiparam.joint_gauge_L_dir(G, d(:), ft, dim));
            r_poly = surplus / (L.' * abs(diag_dir));
            r_gauge = gauge_radius(diag_dir);
            r_ang = qrobustness.multiparam.angular_gauge_boundary_radius(A, diag_dir, F0, ft);
            min_gauge = Inf;
            min_ang = Inf;
            for k = 1:size(sphere, 1)
                d = sphere(k, :).';
                min_gauge = min(min_gauge, fid(gauge_radius(d) * d));
                min_ang = min(min_ang, fid( ...
                    qrobustness.multiparam.angular_gauge_boundary_radius(A, d, F0, ft) * d));
            end
            res = qrobustness.multiparam.directional_margin(fid, L, ft, diag_dir, ...
                'L_dir', qrobustness.multiparam.joint_gauge_L_dir(G, diag_dir, ft, dim), ...
                'angular_gauge', A, 'eta', eta, 'margin_tol', margin_tol, ...
                'return_diagnostics', true);
            corr = 0;
            for k = 1:numel(G.grams)
                P = G.grams{k};
                if P(1, 1) > 0 && P(2, 2) > 0
                    corr = max(corr, abs(P(1, 2)) / sqrt(P(1, 1) * P(2, 2)));
                end
            end
            rows(end + 1, :) = {idx, kappa, corr, r_poly, r_gauge, r_ang, ...
                r_gauge / r_poly, r_ang / r_poly, min_gauge, min_ang, res.M_plus, ...
                res.M_upper_plus, res.n_evals}; %#ok<AGROW>
        end
    end
end

function F = structure_fidelity(Hs, s0, s1, x, dt, Uf)
    Hp = cell(1, numel(Hs));
    for k = 1:numel(Hs)
        Hp{k} = Hs{k} + x(1) * s0{k} + x(2) * s1{k};
    end
    F = qrobustness.gate_fidelity(qrobustness.propagator(Hp, dt), Uf);
end

function [headers, rows] = rays(ft)
    T = 1.0;
    tau = 8;
    omega = pi;
    dt = T / tau;
    sq_ft_low = 0.25;
    noise_amp = 1e-9;
    noise_freq = 1.0e5;
    touch_a = 0.01;
    touch_ft = 0.9;
    eta = 1e-6;
    margin_tol = 1e-8;
    X = [0, 1; 1, 0];
    Z = [1, 0; 0, -1];
    H_list = repmat({omega * X / 2}, 1, tau);
    F = @(delta) detuning_fidelity(H_list, Z / 2, delta, dt, X);
    F_exact = @(delta) omega / hypot(omega, delta) * abs(sin(hypot(omega, delta) * T / 2));
    C = qrobustness.structure_constant('drift', Z / 2, dt, tau);

    % (a) non-monotone: first crossing below the first zero of the Rabi
    % curve, then a revival island above sq_ft_low.
    z1 = sqrt((2 * pi)^2 - omega^2);
    first = brentq(@(d) F_exact(d) - sq_ft_low, 1e-6, z1);
    z2 = sqrt((4 * pi)^2 - omega^2);
    peak = fminbound(@(d) -F_exact(d), z1, z2, 1e-12);
    island = [brentq(@(d) F_exact(d) - sq_ft_low, z1, peak), ...
              brentq(@(d) F_exact(d) - sq_ft_low, peak, z2)];
    L = qrobustness.lipschitz_constant(sq_ft_low, 2, C);
    headers = {'case', 'FT', 'M', 'M_upper', 'reason', 'n_unresolved', 'n_evals', ...
        'first_unsafe', 'prefix_ok', 'witness_ok', 'island_lo', 'island_hi', ...
        'touch_point', 'noise'};
    rows = cell(0, numel(headers));
    s = C / sqrt(2);
    th = acos(sq_ft_low);
    for rule = {'lipschitz', 'angular'}
        extra = {};
        if strcmp(rule{1}, 'angular')
            extra = {'safe_radius_fn', @(Fv) max(0, (th - acos(min(Fv, 1))) / s)};
        end
        res = qrobustness.iterative_margin(F, L, sq_ft_low, 'eta', eta, ...
            'margin_tol', margin_tol, 'return_diagnostics', true, extra{:});
        rows(end + 1, :) = ray_row(['revival_' rule{1}], sq_ft_low, res, first, ...
            {island(1), island(2), '', ''}); %#ok<AGROW>
    end

    % (b) touches F_T at mu = 1 and crosses it at mu = 2.
    % g = F_T + A (1 - mu)^2 (2 - mu) / 2, |g'| <= 4 A on [0, 3].
    touch = @(mu) touch_ft + touch_a * (1 - mu)^2 * (2 - mu) / 2;
    res = qrobustness.iterative_margin(touch, 4 * touch_a, touch_ft, 'eta', eta, ...
        'omega', [0, 3], 'margin_tol', margin_tol, 'return_diagnostics', true);
    rows(end + 1, :) = ray_row('touch', touch_ft, res, 2.0, {'', '', 1.0, ''});

    % (c) bounded evaluation error at the paper threshold, with and without
    % the matching band.
    first_c = brentq(@(d) F_exact(d) - ft, 1e-6, z1);
    noisy = @(d) F(d) + noise_amp * sin(noise_freq * d);
    Lc = qrobustness.lipschitz_constant(ft, 2, C);
    for band = [0, noise_amp]
        res = qrobustness.iterative_margin(noisy, Lc, ft, 'eta', eta, ...
            'margin_tol', margin_tol, 'eval_tol', band, 'return_diagnostics', true);
        rows(end + 1, :) = ray_row(sprintf('noisy_band%g', band), ft, res, first_c, ...
            {'', '', '', noise_amp}); %#ok<AGROW>
    end
end

function row = ray_row(name, ft, res, first, extra)
    witness_ok = ~isfinite(res.M_upper_plus) || res.M_upper_plus >= first * (1 - 1e-9);
    row = [{name, ft, res.M_plus, res.M_upper_plus, res.reason_plus, res.n_unresolved, ...
        res.n_evals, first, double(res.M_plus <= first * (1 + 1e-12)), double(witness_ok)}, extra];
end

function F = detuning_fidelity(H_list, dH, delta, dt, target)
    Hp = cell(1, numel(H_list));
    for k = 1:numel(H_list)
        Hp{k} = H_list{k} + delta * dH;
    end
    F = qrobustness.gate_fidelity(qrobustness.propagator(Hp, dt), target);
end

function xcur = brentq(f, xa, xb)
    % SciPy's brentq (scipy/optimize/Zeros/brentq.c), xtol 2e-12, rtol 4 eps.
    xtol = 2e-12;
    rtol = 4 * eps;
    xpre = xa;
    xcur = xb;
    xblk = 0;
    fblk = 0;
    spre = 0;
    scur = 0;
    fpre = f(xpre);
    fcur = f(xcur);
    if fpre == 0; xcur = xpre; return; end
    if fcur == 0; return; end
    if sign(fpre) == sign(fcur)
        error('brentq:sign', 'f(a) and f(b) must have different signs');
    end
    for i = 1:100
        if fpre ~= 0 && fcur ~= 0 && sign(fpre) ~= sign(fcur)
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        end
        if abs(fblk) < abs(fcur)
            xpre = xcur; xcur = xblk; xblk = xpre;
            fpre = fcur; fcur = fblk; fblk = fpre;
        end
        delta = (xtol + rtol * abs(xcur)) / 2;
        sbis = (xblk - xcur) / 2;
        if fcur == 0 || abs(sbis) < delta
            return
        end
        if abs(spre) > delta && abs(fcur) < abs(fpre)
            if xpre == xblk
                stry = -fcur * (xcur - xpre) / (fcur - fpre);
            else
                dpre = (fpre - fcur) / (xpre - xcur);
                dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
            end
            if 2 * abs(stry) < min(abs(spre), 3 * abs(sbis) - delta)
                spre = scur;
                scur = stry;
            else
                spre = sbis;
                scur = sbis;
            end
        else
            spre = sbis;
            scur = sbis;
        end
        xpre = xcur;
        fpre = fcur;
        if abs(scur) > delta
            xcur = xcur + scur;
        elseif sbis > 0
            xcur = xcur + delta;
        else
            xcur = xcur - delta;
        end
        fcur = f(xcur);
    end
    error('brentq:maxiter', 'brentq did not converge');
end

function xf = fminbound(func, x1, x2, xatol)
    % SciPy's minimize_scalar(method='bounded') (Brent's method on [x1, x2]).
    sqrt_eps = sqrt(2.2e-16);
    golden_mean = 0.5 * (3.0 - sqrt(5.0));
    a = x1;
    b = x2;
    fulc = a + golden_mean * (b - a);
    nfc = fulc;
    xf = fulc;
    rat = 0;
    e = 0;
    fx = func(xf);
    num = 1;
    ffulc = fx;
    fnfc = fx;
    xm = 0.5 * (a + b);
    tol1 = sqrt_eps * abs(xf) + xatol / 3.0;
    tol2 = 2.0 * tol1;
    while abs(xf - xm) > (tol2 - 0.5 * (b - a))
        golden = true;
        if abs(e) > tol1
            golden = false;
            r = (xf - nfc) * (fx - ffulc);
            q = (xf - fulc) * (fx - fnfc);
            p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if q > 0.0; p = -p; end
            q = abs(q);
            r = e;
            e = rat;
            if abs(p) < abs(0.5 * q * r) && p > q * (a - xf) && p < q * (b - xf)
                rat = (p + 0.0) / q;
                x = xf + rat;
                if (x - a) < tol2 || (b - x) < tol2
                    rat = tol1 * (sign(xm - xf) + ((xm - xf) == 0));
                end
            else
                golden = true;
            end
        end
        if golden
            if xf >= xm
                e = a - xf;
            else
                e = b - xf;
            end
            rat = golden_mean * e;
        end
        x = xf + (sign(rat) + (rat == 0)) * max(abs(rat), tol1);
        fu = func(x);
        num = num + 1;
        if fu <= fx
            if x >= xf; a = xf; else; b = xf; end
            fulc = nfc; ffulc = fnfc;
            nfc = xf; fnfc = fx;
            xf = x; fx = fu;
        else
            if x < xf; a = x; else; b = x; end
            if fu <= fnfc || nfc == xf
                fulc = nfc; ffulc = fnfc;
                nfc = x; fnfc = fu;
            elseif fu <= ffulc || fulc == xf || fulc == nfc
                fulc = x; ffulc = fu;
            end
        end
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * abs(xf) + xatol / 3.0;
        tol2 = 2.0 * tol1;
        if num >= 500
            break
        end
    end
end

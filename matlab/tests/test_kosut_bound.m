function test_kosut_bound()
%TEST_KOSUT_BOUND Tests for +qrobustness/+kosut.
%   Peer of python/tests/test_kosut.py.

    this_dir = fileparts(mfilename('fullpath'));
    root = fileparts(fileparts(this_dir));
    addpath(fullfile(root, 'matlab'));

    tol = 1e-10;
    SX = [0 1; 1 0];
    SY = [0 -1i; 1i 0];
    SZ = [1 0; 0 -1];

    % --- F_lb monotone, correct endpoints ------------------------------------
    ymax = qrobustness.kosut.t_omega_max();
    assert(abs(ymax - 1.8776) < 1e-4, 'T_OMEGA_MAX value');
    assert(abs(qrobustness.kosut.fidelity_bound(0) - 1) < tol, 'F_lb(0) = 1');
    ys = linspace(0, ymax, 50);
    Fs = arrayfun(@(y) qrobustness.kosut.fidelity_bound(y), ys);
    assert(all(diff(Fs) <= 1e-14), 'F_lb must be non-increasing');
    assert(qrobustness.kosut.fidelity_bound(ymax) == 0, 'F_lb vacuous at ymax');
    assert(qrobustness.kosut.fidelity_bound(2 * ymax) == 0, 'F_lb vacuous beyond');

    % --- closed-form threshold inversion is exact ----------------------------
    for FT = [0.9 0.99 0.999 0.9999]
        y = qrobustness.kosut.threshold_time_bandwidth(FT);
        assert(abs(qrobustness.kosut.fidelity_bound(y) - FT) < 1e-12, ...
            'threshold inversion at FT=%g', FT);
    end
    assert(qrobustness.kosut.threshold_time_bandwidth(0.999, 1e-4) < ...
           qrobustness.kosut.threshold_time_bandwidth(0.999), ...
           'nominal error must tighten the threshold');
    assert(qrobustness.kosut.threshold_time_bandwidth(0.999, 2e-3) == 0, ...
           'no headroom -> nothing certifiable');

    % --- absorption of the nominal error: angular is the sufficient form ---
    for FT = [0.9 0.99 0.999]
        for eps0 = [0 1e-6 1e-4 1e-3]
            F_eff = qrobustness.kosut.effective_threshold(FT, eps0);
            if F_eff >= 1; continue; end
            assert(abs(acos(F_eff) + acos(1 - eps0) - acos(FT)) < 1e-12, ...
                'angular absorption must exhaust exactly the target angle');
        end
    end
    assert(abs(qrobustness.kosut.effective_threshold(0.999, 0) - 0.999) < tol, ...
        'eps0 = 0 leaves the threshold unchanged');
    % Angular is tighter than additive for eps0 > 0, hence conservative.
    assert(qrobustness.kosut.effective_threshold(0.999, 1e-4) > ...
           qrobustness.kosut.effective_threshold(0.999, 1e-4, 'additive'), ...
           'angular threshold must dominate the additive one');
    assert(qrobustness.kosut.effective_threshold(0.999, 1.001e-3) == 1, ...
           'exhausted angular budget -> nothing certifiable');
    % Direct regression on F_eff = cos(acos(FT) - acos(F0)).
    for FT = [0.9 0.99 0.999 0.9999]
        for eps0 = [0 1e-7 1e-5 1e-4 5e-4]
            F0 = 1 - eps0;
            if acos(F0) >= acos(FT); continue; end
            assert(abs(qrobustness.kosut.effective_threshold(FT, eps0) - ...
                       cos(acos(FT) - acos(F0))) < 1e-15, ...
                'effective_threshold closed form at FT=%g eps0=%g', FT, eps0);
        end
    end
    % Equality: collinear single-qubit Z rotations add angles exactly, so
    % the target fidelity sits on FT.
    Uf = eye(2);
    for FT = [0.9 0.99 0.999]
        for eps0 = [1e-6 1e-4 1e-3]
            F0 = 1 - eps0;
            F_eff = qrobustness.kosut.effective_threshold(FT, eps0);
            if F_eff >= 1; continue; end
            a = 2 * acos(F0);
            b = 2 * acos(F_eff);
            U_S = diag(exp(-0.5i * a * [1; -1]));
            U = diag(exp(-0.5i * (a + b) * [1; -1]));
            assert(abs(abs(trace(Uf' * U_S)) / 2 - F0) < 1e-12, 'nominal at F0');
            assert(abs(abs(trace(U_S' * U)) / 2 - F_eff) < 1e-12, 'achieved at F_eff');
            assert(abs(abs(trace(Uf' * U)) / 2 - FT) < 1e-12, ...
                'collinear rotation must saturate the angular threshold');
        end
    end
    % 1 - eps_0 is a fidelity: eps_0 outside [0, 1] is rejected.
    assert_error(@() qrobustness.kosut.effective_threshold(0.999, -1e-12), ...
        'qrobustness:kosut:BadEps', ...
        'negative nominal_error');
    assert_error(@() qrobustness.kosut.effective_threshold(0.999, 1 + 1e-9), ...
        'qrobustness:kosut:BadEps', ...
        'nominal_error above 1');
    assert(qrobustness.kosut.effective_threshold(0.999, 1) == 1, ...
        'eps0 = 1 is admissible and vacuous');

    % --- the rates scale correctly; the margin inverts the bound --------------
    [H_list, dt] = deterministic_pwc(0, 5, 0.3, SX, SY, SZ);
    dH_list = repmat({0.3 * SX}, 1, numel(H_list));
    rates = qrobustness.kosut.uncertainty_rates(H_list, dH_list, dt);

    assert(abs(rates.T - numel(H_list) * dt) < tol, 'T');
    assert(abs(rates.w_unc - 0.3 * norm(SX, 2)) < tol, 'w_unc');
    assert(rates.w_avg >= 0 && rates.w_dev >= 0, 'non-negative rates');
    assert(abs(qrobustness.kosut.time_bandwidth(rates, 0)) < tol, 'TOb(0) = 0');
    assert(abs(qrobustness.kosut.time_bandwidth(rates, -0.02) - ...
               qrobustness.kosut.time_bandwidth(rates, 0.02)) < tol, 'TOb symmetric');
    assert(qrobustness.kosut.time_bandwidth(rates, 0.01) < ...
           qrobustness.kosut.time_bandwidth(rates, 0.02), 'TOb increasing');

    FT = 0.999;
    M = qrobustness.kosut.margin(rates, FT);
    assert(M > 0, 'positive margin');
    assert(abs(qrobustness.kosut.fidelity_bound_at(rates, M) - FT) < 1e-9, ...
        'margin inverts F_lb');
    assert(qrobustness.kosut.fidelity_bound_at(rates, 1.01 * M) < FT, ...
        'beyond margin the bound drops below FT');

    % --- the rates match a brute-force interaction-picture sample -------------
    [H_list, dt] = deterministic_pwc(3, 4, 0.3, SX, SY, SZ);
    dH_list = repmat({0.5 * SY}, 1, numel(H_list));
    rates = qrobustness.kosut.uncertainty_rates(H_list, dH_list, dt, 40, 201);

    nsamp = 400;
    P = eye(2);
    samples = cell(1, numel(H_list) * nsamp);
    idx = 0;
    ss = linspace(0, dt, nsamp + 1);
    ss = ss(1:end - 1);
    for k = 1:numel(H_list)
        for j = 1:nsamp
            US = expm(-1i * H_list{k} * ss(j)) * P;
            idx = idx + 1;
            samples{idx} = US' * dH_list{k} * US;
        end
        P = expm(-1i * H_list{k} * dt) * P;
    end
    Havg = zeros(2);
    for j = 1:idx
        Havg = Havg + samples{j};
    end
    Havg = Havg / idx;
    assert(abs(norm(Havg, 2) - rates.w_avg) <= 1e-3 * rates.w_avg, 'w_avg brute force');
    dev = 0;
    for j = 1:idx
        dev = max(dev, norm(samples{j} - Havg, 2));
    end
    assert(abs(dev - rates.w_dev) <= 1e-2 * rates.w_dev, 'w_dev brute force');

    % --- the bound lower-bounds the true perturbed fidelity ------
    [H_list, dt] = deterministic_pwc(7, 6, 0.3, SX, SY, SZ);
    Hhat = SZ;
    dH_list = repmat({Hhat}, 1, numel(H_list));
    rates = qrobustness.kosut.uncertainty_rates(H_list, dH_list, dt);
    Uf = qrobustness.propagator(H_list, dt);   % nominal exact: F_nom = 1
    for delta = [1e-4 1e-3 5e-3 1e-2 3e-2]
        Hp = cell(size(H_list));
        for k = 1:numel(H_list)
            Hp{k} = H_list{k} + delta * Hhat;
        end
        Fp = qrobustness.gate_fidelity(qrobustness.propagator(Hp, dt), Uf);
        assert(Fp >= qrobustness.kosut.fidelity_bound_at(rates, delta) - 1e-12, ...
            'bound violated at delta=%g', delta);
    end

    % --- the implied margin is conservative against the true crossing ---------
    [H_list, dt] = deterministic_pwc(11, 6, 0.3, SX, SY, SZ);
    dH_list = repmat({SZ}, 1, numel(H_list));
    rates = qrobustness.kosut.uncertainty_rates(H_list, dH_list, dt);
    Uf = qrobustness.propagator(H_list, dt);
    M = qrobustness.kosut.margin(rates, 0.999);
    Hp = cell(size(H_list));
    for k = 1:numel(H_list)
        Hp{k} = H_list{k} + M * SZ;
    end
    assert(qrobustness.gate_fidelity(qrobustness.propagator(Hp, dt), Uf) >= 0.999, ...
        'implied margin must not exceed the true threshold radius');

    % --- degenerate and invalid inputs ---------------------------------------
    [H_list, dt] = deterministic_pwc(5, 3, 0.3, SX, SY, SZ);
    zero_list = repmat({zeros(2)}, 1, numel(H_list));
    rates0 = qrobustness.kosut.uncertainty_rates(H_list, zero_list, dt);
    assert(rates0.w_unc == 0, 'zero structure -> zero w_unc');
    assert(isinf(qrobustness.kosut.margin(rates0, 0.999)), 'zero structure -> Inf margin');

    assert_error(@() qrobustness.kosut.uncertainty_rates({}, {}, dt), ...
        'qrobustness:kosut:EmptyH', 'empty H_list');
    assert_error(@() qrobustness.kosut.uncertainty_rates(H_list, {SX}, dt), ...
        'qrobustness:kosut:LenMismatch', 'length mismatch');
    assert_error(@() qrobustness.kosut.uncertainty_rates(H_list, zero_list, 0), ...
        'qrobustness:kosut:BadDt', 'dt <= 0');
    assert_error(@() qrobustness.kosut.threshold_time_bandwidth(1.0), ...
        'qrobustness:kosut:BadFT', 'FT out of range');
    assert_error(@() qrobustness.kosut.fidelity_bound(-0.1), ...
        'qrobustness:kosut:NegTOb', 'negative T*Omega_bnd');

    % Peer of test_kosut.py:test_samples_follow_the_capped_grid.
    % Eigenvalue range 1: one cycle is 2*pi. n_dev_max = 4 leaves 3 steps.
    Hcap = {0.5 * [1 0; 0 -1]};
    capped = qrobustness.kosut.uncertainty_rates(Hcap, {eye(2)}, 1, [], 3, [], 4, false, 50);
    assert(capped.n_dev_used == 4, 'capped grid size');
    assert(abs(capped.dev_samples_per_cycle - 6 * pi) < 1e-12, ...
        'samples/cycle %g, expected 6*pi', capped.dev_samples_per_cycle);
    assert(~capped.dev_resolved, 'a capped grid is not resolved');

    % --- centred structures and trajectory bounds (test_kosut.py) --
    rel = @(a, b) abs(a - b) <= 1e-10 * abs(b);
    H = 0.5 * pi * SX;
    r = qrobustness.kosut.uncertainty_rates(repmat({H}, 1, 8), repmat({SZ / 2}, 1, 8), ...
        1 / 8, [], [], [], [], [], [], true);
    assert(r.centred, 'centred flag');
    assert(rel(r.w_avg_traj_gram, 0.40652048783163114), 'qubit Gram bound');
    assert(rel(r.w_avg_traj_dual_lo, 0.31829015398985355), 'qubit dual grid maximum');
    assert(rel(r.w_avg_traj_dual, 0.3183678900159216), 'qubit dual bound');
    assert(r.w_avg_traj_dual_lo <= 1 / pi && 1 / pi <= r.w_avg_traj_dual, ...
        'dual bracket contains the pi-pulse supremum 1/pi');
    assert(rel(qrobustness.kosut.margin(r, 0.999, 0, 'angular', 'trajectory'), ...
        0.13183565288082533), 'qubit centred M^K_tv');

    I2 = eye(2);
    Z1 = kron(SZ, I2);
    Z2 = kron(I2, SZ);
    X1 = kron(SX, I2);
    X2 = kron(I2, SX);
    drift = pi * Z1 * Z2 + pi * (Z1 - Z2) / 10;
    H2 = cell(1, 5);
    for k = 1:5
        H2{k} = drift + sin(1.7 * k) * X1 + cos(2.3 * k + 0.5) * X2;
    end
    r = qrobustness.kosut.uncertainty_rates(H2, repmat({drift}, 1, 5), 0.3, ...
        [], [], [], [], [], [], true);
    assert(abs(r.w_unc - 1.1 * pi) <= 1e-12 * pi, 'centred drift w_unc');
    assert(rel(r.w_avg, 3.3180592415465617), 'centred drift w_avg');
    assert(abs(r.w_dev - 3.6881054842010492) <= 1e-8 * 3.69, 'centred drift w_dev');
    assert(rel(r.w_avg_traj_tri, 3.455751918948772), 'centred drift triangle');
    assert(rel(r.w_avg_traj_gram, 5.2830054658486985), 'centred drift Gram');
    assert(isnan(r.w_avg_traj_dual), 'no dual bound beyond a qubit');
    assert(abs(qrobustness.kosut.margin(r, 0.999) - 0.008681751436752327) <= 1e-8 * 0.0087, ...
        'centred drift M^K');
    assert(abs(qrobustness.kosut.margin(r, 0.999, 0, 'angular', 'trajectory') - ...
        0.00826310866888119) <= 1e-8 * 0.0083, 'centred drift M^K_tv');
    raw = qrobustness.kosut.uncertainty_rates(H2, repmat({drift}, 1, 5), 0.3);
    assert(~raw.centred && abs(raw.w_unc - 1.2 * pi) <= 1e-12 * pi, 'default is uncentred');
    assert(raw.w_avg_traj == raw.w_avg_traj_tri && isnan(raw.w_avg_traj_gram), ...
        'default keeps the triangle bound');

    dH2 = cell(1, 5);
    for k = 1:5
        dH2{k} = sin(1.7 * k) * X1 + 0.3 * eye(4);
    end
    r = qrobustness.kosut.uncertainty_rates(H2, dH2, 0.3, [], [], [], [], [], [], true);
    assert(abs(r.w_unc - 0.9916648104524686) <= 1e-12, 'shifted control w_unc');
    assert(rel(r.w_avg, 0.49339602625295476), 'shifted control w_avg');
    assert(rel(r.w_avg_traj_tri, 0.6931242117138261), 'shifted control triangle');
    assert(rel(r.w_avg_traj_gram, 0.9840577942153951), 'shifted control Gram');
    assert(abs(qrobustness.kosut.margin(r, 0.999, 0, 'angular', 'trajectory') - ...
        0.04059088157189057) <= 1e-8 * 0.0406, 'shifted control M^K_tv');

    Hq = cell(1, 5);
    for k = 1:5
        Hq{k} = 0.5 * SZ + sin(1.7 * k) * SX + cos(2.3 * k + 0.5) * SY;
    end
    r = qrobustness.kosut.uncertainty_rates(Hq, repmat({SZ + 0.7 * I2}, 1, 5), 0.3, ...
        [], [], [], [], [], [], true);
    assert(abs(r.w_unc - 1) <= 1e-14, 'shifted qubit w_unc');
    assert(rel(r.w_avg_traj_gram, 0.9782434494669925), 'shifted qubit Gram');
    assert(rel(r.w_avg_traj_dual_lo, 0.9582431646947277), 'shifted qubit dual grid maximum');
    assert(rel(r.w_avg_traj_dual, 0.958477196488349), 'shifted qubit dual bound');
    assert(r.w_avg_traj == r.w_avg_traj_dual, 'smallest bound selected');

    % --- margin-maximising shift (test_kosut.py) ------------------
    near = @(a, b, t) abs(a - b) <= t * max(abs(b), 1);
    Dc = repmat({drift}, 1, 5);
    dX = cell(1, 5);
    dV = cell(1, 5);
    for k = 1:5
        dX{k} = sin(1.7 * k) * X1;
        dV{k} = sin(1.7 * k) * Z1 + 0.2 * k * eye(4);
    end
    cases = {Dc, -0.1943427259002963, 0.008994543683517304, -0.3141592653589793, 0.00826310866888119; ...
             dX, -0.0003171228692867844, 0.05661532139347991, 0, 0.04059088157189057; ...
             dV, -3.6204835263259345e-06, 0.1229884860903243, 0, 0.040590881571890565};
    for c = 1:3
        o = qrobustness.kosut.shifted_rates(H2, cases{c, 1}, 0.3, 0.999);
        mc = qrobustness.kosut.margin(o.constant, 0.999);
        mt = qrobustness.kosut.margin(o.trajectory, 0.999, 0, 'angular', 'trajectory');
        assert(near(mc, cases{c, 3}, 1e-9), 'shifted constant margin, case %d', c);
        assert(near(mt, cases{c, 5}, 1e-9), 'shifted trajectory margin, case %d', c);
        assert(abs(o.constant.shift - cases{c, 2}) <= 1e-8, 'constant shift, case %d', c);
        assert(abs(o.trajectory.shift - cases{c, 4}) <= 1e-8, 'trajectory shift, case %d', c);
        raw = qrobustness.kosut.uncertainty_rates(H2, cases{c, 1}, 0.3, [], [], [], [], [], [], false, [], [], 0);
        mid = qrobustness.kosut.uncertainty_rates(H2, cases{c, 1}, 0.3, [], [], [], [], [], [], true);
        assert(mc >= qrobustness.kosut.margin(raw, 0.999) * (1 - 1e-12), 'not worse than raw');
        assert(mc >= qrobustness.kosut.margin(mid, 0.999) * (1 - 1e-12), 'not worse than mid');
    end
    assert(strcmp(o.constant.shift_family, 'mid'), 'non-uniform centres use the mid family');
    o = qrobustness.kosut.shifted_rates(repmat({H}, 1, 8), repmat({SZ / 2 + 0.3 * I2}, 1, 8), 1 / 8, 0.999);
    assert(near(qrobustness.kosut.margin(o.constant, 0.999), 0.13330886092846275, 1e-9), 'qubit constant');
    assert(near(qrobustness.kosut.margin(o.trajectory, 0.999, 0, 'angular', 'trajectory'), ...
        0.13183565288082533, 1e-9), 'qubit trajectory');
    assert(abs(o.trajectory.shift - 0.3) <= 1e-8, 'qubit trajectory shift');

    % --- KLR continuation radius (test_kosut.py) ------------------
    build = @(s) cellfun(@(Hk) Hk + s * drift, H2, 'UniformOutput', false);
    rad = qrobustness.kosut.klr_radius_fn(build, Dc, 0.3, 0.999);
    assert(near(rad(1, 0), 0.008994543683517304, 1e-9), 'radius at the nominal');
    assert(near(rad(0.9999, 0.004), 0.006218416643643891, 1e-9), 'radius at a centre');
    assert(near(rad(0.9995, -0.003), 0.002702144327224823, 1e-9), 'radius at a negative centre');
    assert(rad(0.999, 0) == 0, 'no radius at F_T');
    o = qrobustness.kosut.shifted_rates(H2, Dc, 0.3, 0.999, [], [], [], [], {'constant'});
    assert(isfield(o, 'constant') && ~isfield(o, 'trajectory'), 'class selection');

    % --- upper end of M^K_tv: lower bounds on the trajectory measures ---
    % Peer of test_kosut.py:test_trajectory_lower_bounds_below_every_upper_bound,
    % test_trajectory_lower_bound_exact_cases and
    % test_trajectory_bracket_shared_reference.
    refs = {Dc, 0.00826310866888119, 0.008896846594723971, 0.008595125862059499, ...
            3.318059241546561, 6.765106187899949; ...
            dX, 0.04059088157189057, 0.0525947783750503, 0.05258766358966527, ...
            0.5251325992596539, 1.508462104766941; ...
            dV, 0.040590881571890565, 0.043722364930595524, 0.0437014747239679, ...
            0.641051464297261, 1.6219244833015773};
    for c = 1:3
        r = qrobustness.kosut.uncertainty_rates(H2, refs{c, 1}, 0.3, [], [], [], [], [], [], ...
            true, [], [], [], true);
        assert(r.w_avg_traj_lo <= r.w_avg_traj_tri * (1 + 1e-12), 'below triangle, case %d', c);
        assert(r.w_avg_traj_lo <= r.w_avg_traj_gram * (1 + 1e-12), 'below Gram, case %d', c);
        assert(r.w_dev_traj_lo <= r.w_dev_traj * (1 + 1e-12), 'deviation below, case %d', c);
        assert(qrobustness.kosut.margin_upper(r, 0.999) >= ...
            qrobustness.kosut.margin(r, 0.999, 0, 'angular', 'trajectory'), 'upper >= lower, case %d', c);
        b = qrobustness.kosut.trajectory_margin_bracket(H2, refs{c, 1}, 0.3, 0.999);
        assert(b.lo <= b.hi_at_shift && b.hi_at_shift <= b.hi, 'bracket ordered, case %d', c);
        assert(near(b.lo, refs{c, 2}, 1e-9), 'bracket lower end, case %d', c);
        assert(near(b.hi, refs{c, 3}, 1e-6), 'bracket upper end, case %d', c);
        assert(near(b.hi_at_shift, refs{c, 4}, 1e-8), 'upper end at the shift, case %d', c);
        assert(near(b.w_avg_traj_lo, refs{c, 5}, 1e-8), 'averaged lower bound, case %d', c);
        assert(near(b.w_dev_traj_lo, refs{c, 6}, 1e-8), 'deviation lower bound, case %d', c);
        assert(b.pieces == 32, 'pieces, case %d', c);
    end
    r = qrobustness.kosut.uncertainty_rates(Hq, repmat({SZ + 0.7 * I2}, 1, 5), 0.3, ...
        [], [], [], [], [], [], true, [], [], [], true);
    assert(r.w_avg_traj_lo <= r.w_avg_traj_dual * (1 + 1e-12), 'qubit below the dual bound');
    assert(abs(r.w_avg_traj_lo - r.w_avg_traj_dual_lo) <= 2e-3 * r.w_avg_traj_dual_lo, ...
        'qubit ascent near the dual grid maximum');
    r = qrobustness.kosut.uncertainty_rates(repmat({H}, 1, 8), repmat({SZ / 2}, 1, 8), ...
        1 / 8, [], [], [], [], [], [], true, [], [], [], true);
    assert(abs(r.w_avg_traj_lo - 1 / pi) <= 1e-6 / pi, 'pi-pulse supremum 1/pi');
    assert(r.w_avg_traj_dual_lo <= r.w_avg_traj_lo && r.w_avg_traj_lo <= r.w_avg_traj_dual, ...
        'ascent inside the dual bracket');
    assert(r.w_dev_traj_lo <= 0.5 + 1 / pi && abs(r.w_dev_traj_lo - 0.5 - 1 / pi) <= 1e-4, ...
        'spike deviation w_unc + Omega');
    b = qrobustness.kosut.trajectory_margin_bracket(repmat({H}, 1, 8), repmat({H}, 1, 8), ...
        1 / 8, 0.999);
    assert(abs(b.w_avg_traj_lo - pi / 2) <= 1e-12 * pi, 'commuting supremum ||A||');
    assert(abs(b.hi - b.lo) <= 1e-12 * b.lo, 'commuting bracket closes');

end

function [H_list, dt] = deterministic_pwc(seed, tau, dt, SX, SY, SZ)
%DETERMINISTIC_PWC Piecewise-constant single-qubit Hamiltonians from a fixed closed form, no RNG.
    H_list = cell(1, tau);
    for k = 1:tau
        f1 = sin(1.7 * (k + seed));
        f2 = cos(2.3 * (k + seed) + 0.5);
        H_list{k} = 0.5 * SZ + f1 * SX + f2 * SY;
    end
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later

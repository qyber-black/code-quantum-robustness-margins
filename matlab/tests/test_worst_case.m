% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_worst_case()
%TEST_WORST_CASE Certificates for the worst case over input states.
%   Peer of python/tests/test_worst_case.py; same values.
%   Soundness: each bound versus exact propagation, a sampled locally
%   optimised input-state minimum, and the dephasing closed form.
%   Driven channel versus input lower bounds on diamond distance.

    rng(17);
    X = [0 1; 1 0];
    Y = [0 -1i; 1i 0];
    Z = [1 0; 0 -1];
    I2 = eye(2);
    LOWER = [0 1; 0 0];
    H_list = {X + 0.3 * Z, 0.5 * Y - Z};
    S = {{Z, Z}, {X, 0.5 * X + Y}};
    DT = [0.4, 0.6];
    Q_list = {[0.3 0.5 0; 0.5 -0.1 0.2i; 0 -0.2i -0.2], [0.4 0 0.3; 0 0 0; 0.3 0 -0.4]};
    QS = {{diag([1 0 -1]), diag([1 0 -1])}, {[0 1 0; 1 0 1; 0 1 0], [0 -1i 0; 1i 0 0; 0 0 0]}};
    Q_DT = [0.5, 0.7];
    rel = @(a, b) abs(a - b) <= 1e-10 * max(1, abs(b));
    amp = @qrobustness.worstcase.worst_case_amplitude;
    ang = @qrobustness.worstcase.worst_case_angle;

    check_amplitude(amp, ang, X, Y, Z, I2);
    check_brute_force(amp, ang);

    % Gauge reference values (qubit and qutrit).
    x = [0.7, -0.4];
    m = [0.3, 0.2];
    g = qrobustness.worstcase.worst_case_gauge(S, DT);
    assert(rel(qrobustness.worstcase.worst_case_gauge_C(g, x), 0.8208877417070265));
    assert(rel(qrobustness.worstcase.worst_case_gauge_C_box(g, m), 0.36872149422499606));
    assert(rel(qrobustness.worstcase.worst_case_gauge_separable(g, m), 0.5141640786499874));
    assert(rel(qrobustness.worstcase.worst_case_gauge_alpha(g), 1.0723805294763609));
    gq = qrobustness.worstcase.worst_case_gauge(QS, Q_DT);
    assert(rel(qrobustness.worstcase.worst_case_gauge_C(gq, x), 1.0035275517228563));
    assert(rel(qrobustness.worstcase.worst_case_gauge_C_box(gq, m), 0.451155281280883));
    assert(rel(qrobustness.worstcase.worst_case_gauge_separable(gq, m), 0.6414213562373094));
    assert(rel(qrobustness.worstcase.worst_case_gauge_alpha(gq), 1.42828568570857));
    budget = qrobustness.worstcase.worst_case_gauge_budget(0.9999, 0.999);
    assert(rel(budget, acos(0.999) - acos(0.9999)));
    Cx = qrobustness.worstcase.worst_case_gauge_C(g, x);
    assert(rel(qrobustness.worstcase.worst_case_gauge_boundary_radius(g, x, 0.9999, 0.999), budget / Cx));
    assert(rel(qrobustness.worstcase.worst_case_gauge_inradius(g, 0.9999, 0.999), ...
               budget / qrobustness.worstcase.worst_case_gauge_alpha(g)));
    assert(qrobustness.worstcase.worst_case_gauge_contains(g, x * 0.99 * budget / Cx, 0.9999, 0.999));
    assert(~qrobustness.worstcase.worst_case_gauge_contains(g, x * 1.01 * budget / Cx, 0.9999, 0.999));
    Ld = qrobustness.worstcase.worst_case_gauge_L_dir(g, x, 0.999);
    assert(rel(Ld, sqrt(1 - 0.999^2) * Cx));
    rl = qrobustness.worstcase.worst_case_gauge_lipschitz_radius(g, x, 0.9999, 0.999);
    assert(rel(rl, (0.9999 - 0.999) / Ld) && rl <= budget / Cx);
    assert_error(@() qrobustness.worstcase.worst_case_gauge_C(g, 1), 'qrobustness:worstcase:Weights', 'short displacement');
    assert_error(@() qrobustness.worstcase.worst_case_gauge_C_box(g, [-1, 1]), 'qrobustness:worstcase:Widths', 'negative width');

    check_gauge_soundness(H_list, S, DT, ang);
    check_gauge_soundness(Q_list, QS, Q_DT, ang);

    % Speeds: a single Pauli string has equal worst-case and average speeds.
    XI = kron(X, I2);
    worst = qrobustness.worstcase.worst_case_fs_margin({XI, XI}, 0.5, 0.9999, 0.999);
    avg = qrobustness.timevarying.fs_margin({XI, XI}, 0.5, 0.9999, 0.999);
    assert(rel(worst.speed, avg.speed) && rel(worst.speed, 1));
    assert(rel(worst.r, acos(0.999) - acos(0.9999)));
    ZZ = kron(Z, I2) + kron(I2, Z);
    worst = qrobustness.worstcase.worst_case_fs_margin({ZZ}, 1, 0.9999, 0.999);
    avg = qrobustness.timevarying.fs_margin({ZZ}, 1, 0.9999, 0.999);
    assert(rel(worst.speed, 2) && rel(avg.speed, sqrt(2)));
    assert_error(@() qrobustness.worstcase.worst_case_fs_margin({XI}, 1, 0.999, 0.999), ...
                 'qrobustness:worstcase:Surplus', 'no surplus');

    % The single-structure radius is sound for sign trajectories.
    U0 = propagate(H_list, S, DT, [], 1);
    Uf = expm(-0.02i * Y) * U0;
    F0 = amp(U0, Uf);
    mg = qrobustness.worstcase.worst_case_fs_margin(S{2}, DT, F0, 0.99);
    assert(rel(mg.r, (acos(0.99) - acos(F0)) / mg.speed));
    for t = 1:20
        signs = sign(randn(2, 5));
        U = propagate(H_list, S, DT, @(k, i) [0, mg.r * signs(k, i)], 5);
        assert(amp(U, Uf) >= 0.99 - 1e-12);
    end

    % Ray coefficients: reference values and soundness.
    d = [0.7, -0.4];
    c = qrobustness.worstcase.worst_case_ray_coefficients(H_list, S, DT, d, 4);
    assert(rel(c.path, 0.8208877417070264) && rel(c.a, 0.7952495998786804));
    assert(rel(c.b, 0.09524613815959887) && rel(c.correction, 0.009638197304701928));
    cq = qrobustness.worstcase.worst_case_ray_coefficients(Q_list, QS, Q_DT, d, 4);
    assert(rel(cq.path, 1.0035275517228563) && rel(cq.a, 0.9380137180018122));
    assert(rel(cq.b, 0.1195560705271198) && rel(cq.correction, 0.014195803640033592));
    check_ray(H_list, S, DT, d, c, ang);
    check_ray(Q_list, QS, Q_DT, d, cq, ang);
    finer = qrobustness.worstcase.worst_case_ray_coefficients(H_list, S, DT, d, 64);
    assert(abs(finer.a - c.a) <= 1e-12 && finer.correction < c.correction);

    check_conditional_idle(X, Z, amp);

    % Box: reference values and soundness.
    box = qrobustness.worstcase.worst_case_box(H_list, S, DT, m, 4);
    assert(rel(box.A_sep, 0.5141640786499875) && rel(box.A_gram, 0.39859670571591277));
    assert(rel(box.B, 0.10406308566491894) && rel(box.path, 0.368721494224996));
    assert(box.A == min(box.A_sep, box.A_gram));
    qbox = qrobustness.worstcase.worst_case_box(Q_list, QS, Q_DT, m, 4);
    assert(rel(qbox.A_sep, 0.6414213562373096) && rel(qbox.A_gram, 0.44965553196006086));
    assert(rel(qbox.B, 0.09001668934230986) && rel(qbox.path, 0.451155281280883));
    check_box(H_list, S, DT, m, box, ang);
    check_box(Q_list, QS, Q_DT, m, qbox, ang);
    assert_error(@() qrobustness.worstcase.worst_case_box(H_list, S, DT, [0.3, -0.2]), ...
                 'qrobustness:worstcase:Box', 'negative width');

    % Continuation with the radius recomputed at each centre.
    build = @(mu) {H_list{1} + mu(1) * S{1}{1} + mu(2) * S{2}{1}, ...
                   H_list{2} + mu(1) * S{1}{2} + mu(2) * S{2}{2}};
    ray = @(s) amp(propagate(build(s * d), S, DT, [], 1), Uf);
    rfn = qrobustness.worstcase.worst_case_radius_fn(build, S, DT, [0; 0], d, 0.99, 4);
    assert(rfn(F0, 0) >= (acos(0.99) - acos(F0)) / qrobustness.worstcase.worst_case_gauge_C(g, d));
    res = qrobustness.iterative_margin(ray, 1, 0.99, 'omega', [-5, 5], 'safe_radius_at_fn', rfn);
    assert(res.M > 0);
    for s = linspace(-res.M_minus, res.M_plus, 41)
        assert(ray(s) >= 0.99 - 1e-12);
    end

    check_lindblad(X, Z, I2, LOWER, amp);
    check_channel(X, Y, Z, I2, LOWER, Q_list);
end

function check_amplitude(amp, ang, X, Y, Z, I2)
    dg = @(varargin) diag(exp(1i * [varargin{:}]));
    assert(abs(amp(dg(0, 0.4, -0.2), eye(3)) - cos(0.3)) <= 1e-14);
    assert(abs(amp(exp(2i) * dg(0, 0.4, -0.2), eye(3)) - cos(0.3)) <= 1e-14);
    assert(amp(dg(0, 2.1, -2.1), eye(3)) == 0 && amp(dg(0, pi), eye(2)) == 0);
    assert(abs(ang(dg(0, 2.1, -2.1), eye(3)) - pi / 2) <= 1e-15);
    assert(abs(amp(dg(3, -3), eye(2)) - cos(pi - 3)) <= 1e-14);
    assert(amp(dg(0.7), 1) == 1);
    assert(abs(ang(dg(0, 1e-9), eye(2)) - 5e-10) <= 5e-16);
    n = [0.3, -0.5, 0.8] / norm([0.3, -0.5, 0.8]);
    U = expm(-0.9i * (n(1) * X + n(2) * Y + n(3) * Z));
    assert(abs(amp(U, I2) - abs(cos(0.9))) <= 1e-13);
    W = eye(4);
    W(3:4, 3:4) = expm(-0.05i * Z) * expm(-0.03i * X);
    assert(abs(amp(W, eye(4)) - cos(0.03) * cos(0.05)) <= 1e-14);
    assert(abs(amp(W, W) - 1) <= 1e-15);
    assert_error(@() amp(eye(2), eye(3)), 'qrobustness:worstcase:Shape', 'size mismatch');
    assert_error(@() amp(1.1 * eye(2), eye(2)), 'qrobustness:worstcase:Unitary', 'not unitary');
    assert_error(@() amp(NaN(2), eye(2)), 'qrobustness:worstcase:Finite', 'not finite');
end

function check_brute_force(amp, ang)
    for N = 2:4
        for epsv = [0.05, 0.4, 3.0]
            A = randn(N) + 1i * randn(N);
            H = (A + A') / 2;
            W = expm(-1i * epsv * H / norm(H, 2));
            F = amp(W, eye(N));
            value = @(v) abs(unit(v, N)' * W * unit(v, N));
            best = Inf;
            for t = 1:2000
                best = min(best, value(randn(2 * N, 1)));
            end
            opts = optimset('TolX', 1e-12, 'TolFun', 1e-14, 'MaxFunEvals', 20000, 'MaxIter', 20000);
            for t = 1:6
                xopt = fminsearch(value, randn(2 * N, 1), opts);
                best = min(best, value(xopt));
            end
            assert(F <= best + 1e-12);
            assert(best <= F + 1e-5);
            if F > 0
                psi = witness(W);
                assert(abs(abs(psi' * W * psi) - F) <= 1e-12);
            end
            assert(abs(cos(ang(W, eye(N))) - F) <= 1e-15);
        end
    end
end

function psi = unit(v, N)
    psi = v(1:N) + 1i * v(N + 1:end);
    psi = psi / norm(psi);
end

function psi = witness(W)
    % A unit state attaining the hull distance, from the two arc endpoints.
    [V, D] = eig(W);
    a = angle(diag(D));
    [a, order] = sort(a);
    gaps = [diff(a); 2 * pi - (a(end) - a(1))];
    [~, i] = max(gaps);
    psi = V(:, order(mod(i, numel(a)) + 1)) + V(:, order(i));
    psi = psi / norm(psi);
end

function U = propagate(H_list, S, dt, delta_fn, n)
    % Propagator with delta_fn(k, i) on sub-step i of interval k.
    N = size(H_list{1}, 1);
    U = eye(N);
    for k = 1:numel(H_list)
        for i = 1:n
            Hk = H_list{k};
            if ~isempty(delta_fn)
                delta = delta_fn(k, i);
                for j = 1:numel(S)
                    Hk = Hk + delta(j) * S{j}{k};
                end
            end
            U = expm(-1i * dt(k) / n * Hk) * U;
        end
    end
end

function check_gauge_soundness(H_list, S, dt, ang)
    N = size(H_list{1}, 1);
    g = qrobustness.worstcase.worst_case_gauge(S, dt);
    U0 = propagate(H_list, S, dt, [], 1);
    R = randn(N) + 1i * randn(N);
    Uf = U0 * expm(-0.05i * (R + R'));
    theta0 = ang(U0, Uf);
    alpha = qrobustness.worstcase.worst_case_gauge_alpha(g);
    for t = 1:20
        x = randn(1, 2) * (0.01 + 0.49 * rand());
        Ux = propagate(H_list, S, dt, @(k, i) x, 1);
        Cx = qrobustness.worstcase.worst_case_gauge_C(g, x);
        assert(ang(Ux, Uf) <= theta0 + Cx + 1e-12);
        assert(Cx <= alpha * norm(x) + 1e-12);
    end
    m = [0.3, 0.2];
    Cb = qrobustness.worstcase.worst_case_gauge_C_box(g, m);
    assert(Cb <= qrobustness.worstcase.worst_case_gauge_separable(g, m) + 1e-15);
    for t = 1:20
        signs = sign(randn(2, 6, 2));
        U = propagate(H_list, S, dt, @(k, i) reshape(signs(k, i, :), 1, 2) .* m, 6);
        assert(ang(U, Uf) <= theta0 + Cb + 1e-12);
    end
end

function check_ray(H_list, S, dt, d, c, ang)
    U0 = propagate(H_list, S, dt, [], 1);
    for r = [0.05, 0.2, 0.6, 1.5]
        U = propagate(H_list, S, dt, @(k, i) r * d, 1);
        assert(ang(U, U0) <= min(c.path * r, c.a * r + c.b * r^2) + 1e-12);
    end
end

function check_box(H_list, S, dt, m, box, ang)
    U0 = propagate(H_list, S, dt, [], 1);
    for t = 1:20
        signs = sign(randn(2, 8, 2));
        U = propagate(H_list, S, dt, @(k, i) reshape(signs(k, i, :), 1, 2) .* m, 8);
        assert(ang(U, U0) <= qrobustness.worstcase.worst_case_box_bound(box) + 1e-12);
    end
    assert(qrobustness.worstcase.worst_case_box_radius(box, 0.5) >= 0.5 / box.path);
    g = qrobustness.worstcase.worst_case_gauge(S, dt);
    assert(abs(box.path - qrobustness.worstcase.worst_case_gauge_C_box(g, m)) <= 1e-12 * box.path);
end

function check_conditional_idle(X, Z, amp)
    idle_radius = 0.030948153875019188;
    idle_crossing = 0.03162804943757034;
    P1 = diag([0, 1]);
    A = kron(P1, X);
    B = kron(P1, Z);
    E = zeros(4);
    S = {{A, E}, {E, B}};
    rel = @(a, b) abs(a - b) <= 1e-12 * max(1, abs(b));
    c = qrobustness.worstcase.worst_case_ray_coefficients({E, E}, S, 1, [0.3, -0.5], 3);
    assert(rel(c.a, hypot(0.3, 0.5)) && rel(c.b, 0.15) && rel(c.path, 0.8) && c.correction == 0);
    c = qrobustness.worstcase.worst_case_ray_coefficients({E, E}, S, 1, [1, 1], 3);
    budget = acos(0.999);
    assert(rel(qrobustness.lengthspace.chord_coefficients_radius(c, budget), idle_radius));
    assert(rel(sqrt(2) * idle_radius + idle_radius^2, budget));
    assert(rel(idle_crossing, acos(sqrt(0.999))));
    U = propagate({E, E}, S, [1, 1], @(k, i) [idle_crossing, idle_crossing], 1);
    assert(abs(amp(U, eye(4)) - 0.999) <= 1e-14);
    box = qrobustness.worstcase.worst_case_box({E, E}, S, 1, [1, 1], 2);
    assert(rel(box.A_sep, 2) && rel(box.A_gram, sqrt(2)) && rel(box.B, 1) && rel(box.path, 2));
    assert(rel(qrobustness.worstcase.worst_case_box_radius(box, budget), idle_radius));
    % Continuation from the idle brackets the exact crossing.
    build = @(mu) {mu(1) * A, mu(2) * B};
    ray = @(s) amp(propagate(build(s * [1; 1]), S, [1, 1], [], 1), eye(4));
    rfn = qrobustness.worstcase.worst_case_radius_fn(build, S, 1, [0; 0], [1; 1], 0.999, 3);
    assert(rel(rfn(1, 0), idle_radius));
    res = qrobustness.iterative_margin(ray, 1, 0.999, 'safe_radius_at_fn', rfn);
    assert(res.M_plus >= idle_radius && res.M_plus <= idle_crossing);
end

function check_lindblad(X, Z, I2, LOWER, amp)
    % Deprecated e-based budget and margin must keep working.
    state = warning('off', 'qrobustness:worstcase:Deprecated');
    cleanup = onCleanup(@() warning(state));
    % Unitary channels: e = sqrt(1 - F_wc^2).
    % Solver-free bound: tight for a qubit, conservative for a qutrit.
    for N = 2:3
        A = randn(N) + 1i * randn(N);
        U = expm(-0.3i * (A + A') / 2);
        F = amp(U, eye(N));
        e = qrobustness.worstcase.worst_case_channel_error(qrobustness.lindblad.unitary_superop(U), eye(N));
        assert(e >= sqrt(1 - F^2) - 1e-12);
        if N == 2
            assert(e <= sqrt(1 - F^2) + 1e-6);
        else
            assert(e <= 1.5 * sqrt(1 - F^2));
        end
    end
    assert(qrobustness.worstcase.worst_case_channel_error(qrobustness.lindblad.unitary_superop(I2), I2) == 0);

    % Idle dephasing: closed form e(gamma) = (1 - exp(-2 gamma T))/2.
    gamma0 = 0.05;
    FT = 0.99;
    derr = @(gm) 0.5 * (1 - exp(-2 * gm));
    DZ = qrobustness.lindblad.dissipator(Z);
    G0 = qrobustness.lindblad.generator(zeros(2), {Z}, gamma0);
    S0 = qrobustness.lindblad.channel({G0, G0}, 0.5);
    e0 = qrobustness.worstcase.worst_case_channel_error(S0, I2);
    assert(abs(e0 - derr(gamma0)) <= 1e-9 && e0 >= derr(gamma0) - 1e-15);
    budget = qrobustness.worstcase.worst_case_channel_budget(S0, I2, FT);
    assert(abs(budget - 0.09348606881131417) <= 1e-6);
    unit_gauge = qrobustness.worstcase.worst_case_diamond_gauge({{DZ, DZ}}, 0.5, 'x', 1);
    assert(abs(unit_gauge - 1) <= 1e-9 && unit_gauge >= 1 - 1e-15);
    boxg = qrobustness.worstcase.worst_case_diamond_gauge({{DZ, DZ}}, 0.5, 'm', 0.1);
    assert(abs(boxg - 0.1 * unit_gauge) <= 1e-12 * unit_gauge);
    for x = [-0.04, 0.02, 0.1, budget / unit_gauge]
        assert(derr(gamma0 + x) <= e0 + abs(x) * unit_gauge + 1e-15);
    end
    assert(derr(gamma0 + budget / unit_gauge) <= sqrt(1 - FT^2));
    assert_error(@() qrobustness.worstcase.worst_case_diamond_gauge({{DZ, DZ}}, 0.5), ...
                 'qrobustness:worstcase:Gauge', 'neither x nor m');
    assert_error(@() qrobustness.worstcase.worst_case_channel_budget(S0, I2, 0), ...
                 'qrobustness:worstcase:Threshold', 'zero threshold');

    % Driven qubit: reference values and input lower bounds on distance.
    H0 = 0.8 * X;
    Uf = expm(-1i * H0);
    HZ = qrobustness.lindblad.hamiltonian_superop(Z);
    G0 = qrobustness.lindblad.generator(H0, {Z, LOWER}, [0.02, 0.01]);
    S0 = qrobustness.lindblad.channel({G0, G0}, 0.5);
    budget = qrobustness.worstcase.worst_case_channel_budget(S0, Uf, FT);
    m = [0.02, 0.05];
    gauge = qrobustness.worstcase.worst_case_diamond_gauge({{DZ, DZ}, {HZ, HZ}}, 0.5, 'm', m);
    assert(abs(budget - 0.11622999110988418) <= 1e-6 && abs(gauge - 0.05385164807510764) <= 1e-6);
    e0 = sqrt(1 - FT^2) - budget;
    Sf = qrobustness.lindblad.unitary_superop(Uf);
    for t = 1:6
        delta = sign(randn(2, 2)) .* m;
        G = cell(1, 2);
        for k = 1:2
            G{k} = qrobustness.lindblad.generator(H0 + delta(k, 2) * Z, {Z, LOWER}, [0.02 + delta(k, 1), 0.01]);
        end
        J = qrobustness.lindblad.choi_matrix(qrobustness.lindblad.channel(G, 0.5) - Sf);
        assert(input_lower_bound(J, 2) <= e0 + gauge + 1e-12);
    end

    % Margin on the half diamond distance for the dephasing rate.
    eT = sqrt(1 - FT^2);
    res = qrobustness.worstcase.worst_case_open_margin(derr, 1, eT, 'mu0', gamma0);
    crossing = -0.5 * log(1 - 2 * eT);
    assert(res.M_plus <= crossing - gamma0 + 1e-12 && res.M_plus >= crossing - gamma0 - 1e-5);
    assert(abs(res.M_minus - gamma0) <= 1e-12);
    assert_error(@() qrobustness.worstcase.worst_case_open_margin(@(gm) 0, 1, 1.5), ...
                 'qrobustness:worstcase:Threshold', 'threshold above one');
end

function e = input_lower_bound(J, N)
    % (1/2) ||(I kron R) J (I kron R')||_1 over inputs with ||R||_F = 1.
    e = 0;
    for t = 1:40
        if t == 1
            R = eye(N) / sqrt(N);
        else
            R = randn(N) + 1i * randn(N);
            R = R / norm(R, 'fro');
        end
        K = kron(eye(N), R);
        Y = K * J * K';
        e = max(e, 0.5 * sum(abs(eig((Y + Y') / 2))));
    end
end

function check_channel(X, Y, Z, I2, LOWER, Q_list)
    % Worst-case channel fidelity F_wcch, threshold F_T^2.
    % Values from python/tests/test_worst_case.py.
    fid = @qrobustness.worstcase.worst_case_channel_fidelity;
    val = @qrobustness.worstcase.worst_case_channel_value;
    wit = @qrobustness.worstcase.worst_case_channel_witness;
    low = @qrobustness.worstcase.worst_case_channel_lower;
    rr = @qrobustness.worstcase.worst_case_rate_radius;
    usup = @qrobustness.lindblad.unitary_superop;
    CHANNEL_DRIVEN = [0.9991002699676022, 0.9742629012808274, 0.9743015509135298, 0.9870168651902319];
    CHANNEL_RAY = [0.01900026996760218, 0.019312224422017188, 0.019339394543520984];
    CHANNEL_UNITARY = [0.2527476123902955, 0.6907747847119566];
    CHANNEL_PSI = [1, 0.5i; 0.3, -0.2];

    % Unitary channels: F_wcch = F_wc^2.
    % The witness search reaches it.
    Us = {expm(-1i * (X + 0.3 * Z)), expm(-1i * Q_list{1})};
    for c = 1:2
        U = Us{c};
        N = size(U, 1);
        F = fid(U, eye(N));
        assert(abs(F - CHANNEL_UNITARY(c)) <= 1e-12 * CHANNEL_UNITARY(c));
        assert(abs(F - qrobustness.worstcase.worst_case_amplitude(U, eye(N))^2) <= 1e-14);
        w = wit(usup(U), eye(N));
        assert(abs(w.value - F) <= 1e-9 && w.value >= F - 1e-12);
        assert(isequal(size(w.psi), [N, N]) && abs(norm(w.psi, 'fro') - 1) <= 1e-12);
    end

    % Driven qubit: reference values.
    % No sampled input falls below the bound.
    H0 = 0.8 * X;
    U0 = expm(-1i * H0);
    Uf = expm(-0.03i * Y) * U0;
    G0 = qrobustness.lindblad.generator(H0, {Z, LOWER}, [0.02, 0.01]);
    S0 = qrobustness.lindblad.channel({G0, G0}, 0.5);
    F0 = fid(U0, Uf);
    lower = low(S0, U0, Uf);
    w = wit(S0, Uf);
    v = val(S0, Uf, CHANNEL_PSI);
    assert(abs(F0 - CHANNEL_DRIVEN(1)) <= 1e-12);
    assert(abs(lower - CHANNEL_DRIVEN(2)) <= 1e-6);
    assert(abs(w.value - CHANNEL_DRIVEN(3)) <= 1e-8);
    assert(abs(v - CHANNEL_DRIVEN(4)) <= 1e-12);
    assert(abs(v - explicit_value(S0, Uf, CHANNEL_PSI)) <= 1e-12);
    assert(lower <= w.value && w.value <= v);
    assert(abs(w.value - val(S0, Uf, w.psi)) <= 1e-12);
    for k = 1:2
        for t = 1:200
            psi = randn(2, k) + 1i * randn(2, k);
            assert(val(S0, Uf, psi) >= lower - 1e-12);
        end
    end
    assert_error(@() val(S0, Uf, zeros(2, 1)), 'qrobustness:worstcase:Input', 'zero input');
    assert_error(@() wit(S0, Uf, 'ancilla', 0), 'qrobustness:worstcase:Ancilla', 'no ancilla');
    assert_error(@() low(S0, eye(3), Uf), 'qrobustness:worstcase:Channel', 'nominal size');

    % Idle dephasing: F_wcch = (1 + exp(-2 g))/2.
    % The lower bound is exact.
    for g = [0.05, 0.3]
        S = qrobustness.lindblad.channel({qrobustness.lindblad.generator(zeros(2), {Z}, g)}, 1);
        exact = 0.5 * (1 + exp(-2 * g));
        assert(abs(getfield(wit(S, I2), 'value') - exact) <= 1e-12); %#ok<GFLD>
        lg = low(S, I2, I2);
        assert(abs(lg - exact) <= 1e-9 && lg <= exact + 1e-15);
    end

    % Dephasing ray on the driven qubit: one-step radius and continuation.
    FT = 0.99;
    L = qrobustness.lindblad.rate_lipschitz(2, 1);
    build = @(g) qrobustness.lindblad.channel({qrobustness.lindblad.generator(H0, {Z}, g), ...
                                               qrobustness.lindblad.generator(H0, {Z}, g)}, 0.5);
    r0 = rr(F0, L, FT);
    assert(abs(r0 - CHANNEL_RAY(1)) <= 1e-12 * CHANNEL_RAY(1));
    assert(rr(0.5, L, FT) == 0);
    [rfn, lfn] = qrobustness.worstcase.worst_case_channel_radius_fn(build, U0, Uf, L, FT);
    assert(abs(rfn(F0, 0) - r0) <= 1e-12 * r0);
    res = qrobustness.iterative_margin(lfn, L, FT^2, 'omega', [0, Inf], 'safe_radius_at_fn', rfn);
    assert(abs(res.M_plus - CHANNEL_RAY(2)) <= 1e-6);
    assert(r0 <= res.M_plus && res.M_plus <= CHANNEL_RAY(3));
    for g = linspace(0, res.M_plus, 9)
        assert(getfield(wit(build(g), Uf), 'value') >= FT^2); %#ok<GFLD>
    end
    assert(getfield(wit(build(1.001 * CHANNEL_RAY(3)), Uf), 'value') < FT^2); %#ok<GFLD>
    assert(abs(rfn(1, 0.01) - rfn(lfn(0.01), 0.01)) <= 1e-15);
    assert_error(@() rr(F0, 0, FT), 'qrobustness:worstcase:Lipschitz', 'zero L');
    assert_error(@() qrobustness.worstcase.worst_case_channel_radius_fn(build, U0, Uf, L, 0), ...
                 'qrobustness:worstcase:Threshold', 'zero threshold');
end

function v = explicit_value(S, Uf, psi)
    % sum_ab (Uf x_a)' Phi(x_a x_b') (Uf x_b) with the ancilla written out.
    N = size(Uf, 1);
    psi = psi / norm(psi, 'fro');
    v = 0;
    for a = 1:size(psi, 2)
        for b = 1:size(psi, 2)
            rho = psi(:, a) * psi(:, b)';
            out = reshape(S * rho(:), N, N);
            v = v + (Uf * psi(:, a))' * out * (Uf * psi(:, b));
        end
    end
    v = real(v);
end

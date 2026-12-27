% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_sensitivity_and_input()
%TEST_SENSITIVITY_AND_INPUT Sensitivity-aware Choi bounds, input-specific gauge,
%   preparation chains.
%   Peer of python/tests/test_sensitivity_and_input.py; same values.

    X = [0 1; 1 0];
    Y = [0 -1i; 1i 0];
    Z = [1 0; 0 -1];
    LOWER = [0 1; 0 0];
    H_list = {X + 0.3 * Z, 0.5 * Y - Z};
    S = {{Z, Z}, {X, 0.5 * X + Y}};
    DT = [0.4, 0.6];
    rel = @(a, b) abs(a - b) <= 1e-9 * max(1, abs(b));

    % Ray coefficients: commuting reduction, values, soundness.
    P1 = diag([0, 1]);
    A = kron(P1, X);
    B = kron(P1, Z);
    E = zeros(4);
    c = qrobustness.lengthspace.chord_ray_coefficients({E, E}, {{A, E}, {E, B}}, 1, [1, 1], 3);
    assert(rel(c.path, sqrt(2)) && rel(c.a, 1) && rel(c.b, 1 / sqrt(2)) && c.correction == 0);
    d = [0.7, -0.4];
    c = qrobustness.lengthspace.chord_ray_coefficients(H_list, S, DT, d, 4);
    assert(rel(c.path, 0.8208877417070264) && rel(c.a, 0.79524959987868));
    assert(rel(c.b, 0.0992384102000342) && rel(c.correction, 0.013630469345137277));
    for r = [0.05, 0.2, 0.6, 1.5]
        theta = choi_angle(H_list, S, DT, @(k, i) r * d, 1);
        assert(theta <= min(c.path * r, c.a * r + c.b * r^2) + 1e-12);
    end
    assert(qrobustness.lengthspace.chord_coefficients_radius(c, 0.3) >= 0.3 / c.path);

    % Box: values, conditional idle, sampled sign patterns.
    m = [0.3, 0.2];
    box = qrobustness.timevarying.chord_box(H_list, S, DT, m, 'q', 4, 'grid_n', 12);
    assert(rel(box.A_dual, 0.43818514524802354) && rel(box.A_gram, 0.39859670571591277));
    assert(rel(box.B, 0.10406308566491894) && rel(box.path, 0.3687214942249961));
    assert(rel(box.rho, 0.11812565299238524) && box.n_grid == 864);
    patterns = [1 1; -1 1; 1 -1; -1 -1];
    for v = 1:4
        for w = 1:4
            sig = @(k, i) (k == 1) * patterns(v, :) .* m + (k == 2) * patterns(w, :) .* m;
            theta = choi_angle(H_list, S, DT, sig, 1);
            assert(theta <= qrobustness.timevarying.chord_box_bound(box) + 1e-12);
        end
    end
    idle = qrobustness.timevarying.chord_box({E, E}, {{A, E}, {E, B}}, 1, [1, 1], 'q', 2);
    assert(rel(idle.A_gram, 1) && rel(idle.B, 1 / sqrt(2)) && isinf(idle.A_dual));
    assert(rel(qrobustness.timevarying.chord_box_radius(idle, acos(0.999)), 0.0433936017929295));

    % A position-aware radius sees the centre.
    res = qrobustness.iterative_margin(@(mu) 1 - mu^2, 2, 0.5, ...
                                       'safe_radius_at_fn', @(F, mu) (F - 0.5) / 2);
    assert(abs(res.M - sqrt(0.5)) <= 1e-5 * sqrt(0.5));

    % Directional continuation with the recomputed chord radius.
    build = @(mu) {H_list{1} + mu(1) * S{1}{1} + mu(2) * S{2}{1}, ...
                   H_list{2} + mu(1) * S{1}{2} + mu(2) * S{2}{2}};
    fid = @(mu) trace_amplitude(build(mu), H_list, DT);
    rfn = qrobustness.multiparam.chord_radius_fn(build, S, DT, [0; 0], d, 0.99, 4);
    assert(rfn(1, 0) >= acos(0.99) / c.path);
    res = qrobustness.multiparam.directional_margin(fid, [1, 1], 0.99, d, 'build_H_list', build, ...
        'Hhat_lists', S, 'dt', DT, 'chord_q', 4, 'omega', [-5, 5]);
    for s = linspace(-res.M_minus, res.M_plus, 41)
        assert(fid(s * d(:)) >= 0.99 - 1e-12);
    end

    % Input-specific gauge: values and special cases.
    G0 = {qrobustness.lindblad.generator(H_list{1}, {LOWER, Z}, [0.1, 0.05]), ...
          qrobustness.lindblad.generator(H_list{2}, {LOWER, Z}, [0.1, 0.05])};
    DZ = qrobustness.lindblad.dissipator(Z);
    HX = qrobustness.lindblad.hamiltonian_superop(X);
    Ks = {{DZ, DZ}, {HX, HX}};
    st = qrobustness.lindblad.input_gauge(G0, Ks, DT, 'x', [0.2, 0.3], 'q', 4, 'nominal_amplification', 1);
    bx = qrobustness.lindblad.input_gauge(G0, Ks, DT, 'm', [0.2, 0.3], 'q', 4, 'nominal_amplification', 1);
    sr = qrobustness.lindblad.input_gauge(G0, Ks, DT, 'x', [0.2, 0.3], 'q', 4, ...
                                          'rho0', [0.75 0.25; 0.25 0.25], 'nominal_amplification', 1);
    assert(rel(st.value, 0.49210599675483635) && rel(bx.value, 0.4948742220036976));
    assert(rel(sr.value, 0.2667792029841758) && rel(st.correction, 0.10266342736600464));
    Hd = diag([1, -1, 0, 0]);
    g = qrobustness.lindblad.input_gauge({zeros(16)}, {{qrobustness.lindblad.hamiltonian_superop(Hd)}}, ...
                                         1, 'x', 1);
    assert(rel(g.value, norm(Hd, 'fro') / 2));
    g = qrobustness.lindblad.input_gauge({zeros(4)}, {{DZ}}, 1, 'x', 1, 'rho0', diag([1, 0]));
    assert(g.value < 1e-12);
    assert_error(@() qrobustness.lindblad.input_gauge({zeros(4)}, {{DZ}}, 1), ...
                 'qrobustness:lindblad:InputGauge', 'neither x nor m');

    % Change of units preserves both chord certificates.
    for scale = [1, 1e-170, 1e170]
        ray = qrobustness.lengthspace.chord_ray_coefficients({zeros(2)}, {{scale * Z}}, 1 / scale, 1, 1);
        box = qrobustness.timevarying.chord_box({zeros(2)}, {{scale * Z}}, 1 / scale, 1, 'q', 1, 'grid_n', 1);
        assert(rel(ray.path, 1) && rel(ray.a, 1) && ray.b == 0);
        assert(rel(qrobustness.lengthspace.chord_coefficients_radius(ray, 0.1), 0.1));
        assert(rel(box.path, 1) && rel(qrobustness.timevarying.chord_box_bound(box), 1));
        assert(rel(qrobustness.timevarying.chord_box_radius(box, 0.1), 0.1));
    end

    unit = qrobustness.timevarying.chord_box({zeros(2)}, {{X}, {Z}}, 1, [1, 1], 'q', 1, 'grid_n', 1);
    scaled = qrobustness.timevarying.chord_box({zeros(2)}, {{1e-170 * X}, {1e-170 * Z}}, ...
        1, [1e170, 1e170], 'q', 1, 'grid_n', 1);
    assert(unit.B > 0 && rel(unit.B, scaled.B) && rel(unit.A, scaled.A) && rel(unit.path, scaled.path));

    for phase = [1e-170, 1e170]
        box = qrobustness.timevarying.chord_box({zeros(2)}, {{phase * Z}}, 1, 1, 'q', 1, 'grid_n', 1);
        assert(rel(box.A_gram / phase, 1));
        assert(rel(qrobustness.timevarying.chord_box_bound(box) / phase, 1));
        assert(rel(qrobustness.timevarying.chord_box_radius(box, 0.1) * phase, 0.1));
    end
    box = qrobustness.timevarying.chord_box({zeros(2)}, {{1e-170 * X}, {1e-170 * Z}}, ...
        1, [1, 1], 'q', 1, 'grid_n', 1);
    assert(isinf(box.B) && qrobustness.timevarying.chord_box_bound(box) == box.path);
    assert(qrobustness.timevarying.chord_box_radius(box, 0.1) == 0.1 / box.path);

    % Signed nominal maps can amplify transported Choi input.
    amp = exp(6);
    exact = exp(6) * (1 - exp(-8)) / 8;
    for cap = {[], amp}
        g = qrobustness.lindblad.input_gauge({-3 * DZ, 4 * DZ}, {{0 * DZ, DZ}}, 1, ...
            'x', 1, 'q', 1, 'amplification', amp, 'nominal_amplification', cap{1});
        assert(g.value >= amp * exact);
    end

    HZ = qrobustness.lindblad.hamiltonian_superop(10 * Z);
    exact_dnorm = @(G) 2 * isequal(G, DZ) + 20 * isequal(G, HZ);
    g = qrobustness.lindblad.input_gauge({HZ}, {{DZ}}, 1, 'x', 1, 'q', 1, ...
        'rho0', diag([1, 0]), 'nominal_amplification', 1, 'dnorm', exact_dnorm);
    assert(rel(g.value, 1) && g.correction == 0);
    g = qrobustness.lindblad.input_gauge({HZ}, {{DZ}}, 1, 'x', 1, 'q', 1, 'rho0', diag([1, 0]));
    assert(g.value == 0);

    % Time-local helpers.
    assert(rel(qrobustness.lindblad.integrated_negativity([0.1, -0.2, 0; -0.05, 0, 0], [1, 2, 1]), 0.45));
    assert(rel(qrobustness.lindblad.time_local_factor(0.5), exp(1)));
    assert(rel(qrobustness.lindblad.time_local_mean_factor(0.2, 0.5), (exp(1) - exp(0.4)) / 0.6));
    assert(rel(qrobustness.lindblad.time_local_mean_factor(0.3, 0.3), exp(0.6)));
    weighted = qrobustness.lindblad.integrated_negativity([-1; 0.5], 1, [2; 3]);
    assert(rel(qrobustness.lindblad.time_local_factor(weighted), exp(8)));
    D1 = qrobustness.openstates.open_speed({DZ}, 1, [], true);
    D2 = qrobustness.openstates.open_speed({DZ}, 1, [], true, 2);
    assert(rel(D2, 2 * D1));

    % Preparation chain.
    chain = cell(1, 6);
    hs = linspace(0, 0.5, 6);
    for i = 1:6
        chain{i} = -(Z + hs(i) * X);
    end
    [total, links] = qrobustness.states.preparation_chain_angle(chain);
    assert(rel(total, 0.23207650510869737) && numel(links) == 5);
    [angle, ~] = qrobustness.states.eigen_link_angle([1; 0], zeros(2));
    assert(abs(angle - pi / 2) < 1e-15);
end

function theta = choi_angle(H_list, S, DT, delta_fn, n)
    % Choi angle between nominal and perturbed qubit propagators.
    U0 = eye(2);
    U = eye(2);
    for k = 1:numel(H_list)
        U0 = expm(-1i * DT(k) * H_list{k}) * U0;
        for i = 1:n
            delta = delta_fn(k, i);
            Hk = H_list{k};
            for j = 1:numel(S)
                Hk = Hk + delta(j) * S{j}{k};
            end
            U = expm(-1i * DT(k) / n * Hk) * U;
        end
    end
    theta = acos(min(1, abs(trace(U0' * U)) / 2));
end

function F = trace_amplitude(Hs, H_list, DT)
    U0 = eye(2);
    U = eye(2);
    for k = 1:numel(H_list)
        U0 = expm(-1i * DT(k) * H_list{k}) * U0;
        U = expm(-1i * DT(k) * Hs{k}) * U;
    end
    F = abs(trace(U0' * U)) / 2;
end

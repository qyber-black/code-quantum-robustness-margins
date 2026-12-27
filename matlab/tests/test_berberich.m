% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_berberich()
%TEST_BERBERICH Parity values for +qrobustness/+berberich.
%   Peer of python/tests/test_berberich.py (the two-interval hand formula).

    SZ = [1 0; 0 -1];
    dt = 0.5;
    FT = 0.99;
    H = {0.2 * SZ, 0.4 * SZ};
    dH = {SZ, 2 * SZ};
    rates = struct('w_avg', 0.3);

    indep = qrobustness.berberich.margin(H, dH, dt, FT, 'uncertainty', 'independent');
    sys = qrobustness.berberich.margin(H, dH, dt, FT, ...
        'uncertainty', 'systematic', 'rates', rates);

    assert(abs(indep.m - 0.08878922250864604) < 1e-12, 'independent margin');
    assert(abs(sys.m - 0.21645013028302632) < 1e-12, 'systematic margin');
    assert(indep.magnus_ok && sys.magnus_ok, 'Magnus condition on this example');

    assert_error(@() qrobustness.berberich.margin(H, dH, dt, FT, 'nominal_error', 1.5), ...
        'qrobustness:berberich:nominal_error', 'nominal_error out of range');
    % Largely negative w_avg makes the systematic step overshoot the Magnus bound.
    bad = struct('w_avg', -1e6);
    assert_error(@() qrobustness.berberich.margin({SZ}, {SZ}, 1.0, FT, ...
        'uncertainty', 'systematic', 'rates', bad), ...
        'qrobustness:berberich:Magnus', 'Magnus condition failed');

    % Centred structures (test_berberich.py).
    SX = [0 1; 1 0];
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
    D5 = repmat({drift}, 1, 5);
    ind = qrobustness.berberich.margin(H2, D5, 0.3, 0.999, 'centred', true);
    sys2 = qrobustness.berberich.margin(H2, D5, 0.3, 0.999, ...
        'uncertainty', 'systematic', 'centred', true);
    assert(abs(ind.w_max - 1.1 * pi) < 1e-12 * pi, 'centred w_max');
    assert(abs(ind.m - 0.008476295194874113) < 1e-10 * 0.0085, 'centred independent margin');
    assert(abs(sys2.m - 0.008775329899594) < 1e-8 * 0.0088, 'centred systematic margin');
    raw_rates = qrobustness.kosut.uncertainty_rates(H2, D5, 0.3);
    assert_error(@() qrobustness.berberich.margin(H2, D5, 0.3, 0.999, ...
        'uncertainty', 'systematic', 'rates', raw_rates, 'centred', true), ...
        'qrobustness:berberich:centred', 'raw rates with centred structures');

    % Margin-maximising shift (test_berberich.py).
    bs = qrobustness.berberich.best_shift_margin(H2, D5, 0.3, 0.999, 0, 'systematic');
    bi = qrobustness.berberich.best_shift_margin(H2, D5, 0.3, 0.999);
    assert(abs(bs.m - 0.00907294331881366) < 1e-9 * 0.0091, 'best systematic margin');
    assert(abs(bs.shift + 0.1943427259002963) < 1e-8, 'best systematic shift');
    assert(abs(bi.m - 0.008476295194874113) < 1e-10 * 0.0085, 'best independent margin');
    assert(bs.m >= sys2.m, 'not worse than the centred systematic margin');

    circuit_bound_checks(H2, D5);
end

function circuit_bound_checks(H2, D5)
%CIRCUIT_BOUND_CHECKS Full circuit bound, Eq. (11) (test_berberich.py).
    beta = acos(0.999);
    SX = [0 1; 1 0];
    SZ = [1 0; 0 -1];
    P1 = diag([0 1]);
    A = kron(P1, SX);
    B = kron(P1, SZ);
    Z = zeros(4);
    % Conditional idle: sqrt2 a + a^2 <= sin beta (trace),
    % sqrt2 a + 2 asin(a^2/2) <= beta.
    a_tr = fzero(@(a) sqrt(2) * a + a^2 - sin(beta), [0 1]);
    a_sp = fzero(@(a) sqrt(2) * a + 2 * asin(a^2 / 2) - beta, [0 1]);
    assert(abs(a_tr - 0.030938053367706) < 1e-12, 'analytic conditional idle');
    tr = qrobustness.berberich.circuit_static_margin({Z, Z}, {A, B}, 1.0, beta, 'trace');
    sp = qrobustness.berberich.circuit_static_margin({Z, Z}, {A, B}, 1.0, beta, 'spectral');
    assert(abs(tr.m / a_tr - 1) < 1e-10, 'conditional idle, trace form');
    assert(abs(sp.m / a_sp - 1) < 1e-10, 'conditional idle, spectral form');
    tv = qrobustness.berberich.circuit_trajectory_coefficients({Z, Z}, {A, B}, 1.0);
    m_tv = qrobustness.berberich.circuit_trajectory_margin(tv, beta, 'trace');
    assert(abs(m_tv / a_tr - 1) < 1e-10, 'conditional idle, trajectory relaxation');
    % Exact idle diag(1, -1, 0): m T = sin beta, identity component ignored.
    D = diag([1 -1 0]);
    idle = qrobustness.berberich.circuit_static_margin(repmat({zeros(3)}, 1, 4), ...
        repmat({D}, 1, 4), 0.5, beta);
    assert(abs(idle.m * 2 / sin(beta) - 1) < 1e-10, 'exact idle');
    idle2 = qrobustness.berberich.circuit_static_margin(repmat({zeros(3)}, 1, 4), ...
        repmat({D + 0.7 * eye(3)}, 1, 4), 0.5, beta);
    assert(abs(idle2.m / idle.m - 1) < 1e-10, 'identity component');
    % Shared reference values (python/tests/test_berberich.py).
    [G, phase] = qrobustness.berberich.interval_error_generators(H2, D5, 0.3, 0.01);
    [C, s] = qrobustness.berberich.circuit_terms(G);
    assert(abs(C / 0.0006327789993425287 - 1) < 1e-8, 'commutator term');
    assert(abs(s / 0.04797631966005246 - 1) < 1e-10, 'half-spread term');
    assert(abs(phase / 0.011281907967742973 - 1) < 1e-8, 'largest phase');
    C1 = cell(1, 5);
    for k = 1:5
        C1{k} = cos(2.3 * k + 0.5) * kron(eye(2), SX);
    end
    names = {'D5', 'C1'};
    lists = {D5, C1};
    static_ref = [0.009207442266275366, 0.009208360210715017; ...
                  0.009210476075650686, 0.009211394614494672; ...
                  0.06450655023902535, 0.06444134581009636; ...
                  0.06452762357621039, 0.06446237692632556];
    tv_ref = [0.008476295194874112, 0.008479073747739228, 6.085568900783369; ...
              0.041105037230233114, 0.04111851853219203, 1.2277469227560767];
    forms = {'trace', 'spectral'};
    for i = 1:2
        for f = 1:2
            r = qrobustness.berberich.circuit_static_margin(H2, lists{i}, 0.3, beta, forms{f});
            row = static_ref(2 * (i - 1) + f, :);
            assert(abs(r.m_plus / row(1) - 1) < 1e-9, sprintf('%s %s plus ray', names{i}, forms{f}));
            assert(abs(r.m_minus / row(2) - 1) < 1e-9, sprintf('%s %s minus ray', names{i}, forms{f}));
        end
        tv = qrobustness.berberich.circuit_trajectory_coefficients(H2, lists{i}, 0.3);
        m1 = qrobustness.berberich.circuit_trajectory_margin(tv, beta, 'trace');
        m2 = qrobustness.berberich.circuit_trajectory_margin(tv, beta, 'spectral');
        assert(abs(m1 / tv_ref(i, 1) - 1) < 1e-9, sprintf('%s trajectory, trace', names{i}));
        assert(abs(m2 / tv_ref(i, 2) - 1) < 1e-9, sprintf('%s trajectory, spectral', names{i}));
        assert(abs(tv.a_gram / tv_ref(i, 3) - 1) < 1e-9, sprintf('%s window Gram bound', names{i}));
    end
    assert(isinf(qrobustness.berberich.circuit_angle(3, 0, 'spectral')), 'spectral form past C = 2');
    assert(~qrobustness.berberich.circuit_certifies(0, 0, 0, 'trace'), 'empty budget');
end

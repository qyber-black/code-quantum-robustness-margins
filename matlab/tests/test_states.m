% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_states()
%TEST_STATES State-fidelity margins: attained speed, small-angle accuracy, Python parity.
%   Fixture written by scripts/gen_states_parity.py.

    % Speed attained: equal superposition of extreme eigenvectors of a
    % structure commuting with the drift.
    B = diag([-0.4, 0.3, 1.1]);
    psi0 = [1; 0; 1] / sqrt(2);
    C = qrobustness.states.state_speed(repmat({B}, 1, 4), 0.3);
    assert(abs(C - 4 * 0.3 * 0.75) < 1e-14);
    for mu = linspace(0, 0.9 * (pi / 2) / C, 7)
        psi = qrobustness.states.propagate_state(repmat({mu * B}, 1, 4), 0.3, psi0);
        assert(abs(qrobustness.states.fs_angle(psi0, psi) - C * mu) < 1e-12);
    end
    for theta = [1e-12, 1e-8, 1e-3, 1]
        phi = [cos(theta); sin(theta)];
        assert(abs(qrobustness.states.fs_angle([1; 0], phi) / theta - 1) < 1e-12);
    end
    assert_error(@() qrobustness.states.trajectory_radius(0, 1), 'qrobustness:states:budget', 'no budget');
    tr = qrobustness.states.trajectory_radius(0.4, 2);
    assert(abs(tr.r - 0.2) < 1e-15);

    % Parity with the Python reference.
    f = states_fixture();
    s = f.states;
    state = @(sv, mu) qrobustness.states.propagate_state(cellfun(@(h, a, b) h + sv * a + mu * b, f.H, f.A, f.B, ...
                                                          'UniformOutput', false), f.dt, f.psi0);
    rel = @(a, b) abs(a - b) <= 1e-9 * max(abs(b), 1e-12) + 1e-12;
    assert(rel(qrobustness.states.state_speed(f.B, f.dt), s.C));
    assert(rel(qrobustness.states.state_speed_joint({f.B, f.A}, f.dt, [0.7, -0.4]), s.C_joint));
    assert(rel(qrobustness.states.fs_angle(state(0, 0), state(0.3, 0.2)), s.fs_angle));
    target = state(0, 0.05);
    fid = @(mu) qrobustness.states.state_fidelity(target, state(0, mu));
    m = qrobustness.states.state_angular_margin(fid, s.C, s.FT, 'k_max', 20000);
    assert(rel(m.M_minus, s.state_margin(1)) && rel(m.M_plus, s.state_margin(2)));
    [psi_p, E_p, gap_p] = qrobustness.states.nondegenerate_eigenvector(f.H{1} + 0.2 * f.A{1}, 1);
    assert(rel(E_p, s.prep_E) && rel(gap_p, s.prep_gap));
    assert(rel(qrobustness.states.preparation_speed(f.A{1}, psi_p, gap_p), s.prep_sigma));
    assert(rel(qrobustness.states.preparation_speed(f.A{1}, psi_p, gap_p, 'spread'), s.prep_spread));
    assert(s.prep_sigma <= s.prep_spread);
    assert(rel(qrobustness.states.gapped_preparation_radius(0.1, gap_p, qrobustness.states.half_spread(f.A{1}), s.C), s.prep_radius));
    % Integrated radius; values from python/tests/test_states.py.
    r_int = qrobustness.states.integrated_preparation_radius(0.0447, 1, 0.5);
    assert(abs(r_int - 0.08552029147708927) <= 1e-12 * 0.0856);
    assert(r_int > qrobustness.states.gapped_preparation_radius(0.0447, 1, 0.5));
    r_c = qrobustness.states.integrated_preparation_radius(0.0447, 1, 0.5, 0.3);
    assert(abs(r_c - 0.054897263726453475) <= 1e-9 * 0.055);
    assert(qrobustness.states.integrated_preparation_radius(0, 1, 0.5) == 0);
    assert(isinf(qrobustness.states.integrated_preparation_radius(0.1, 1, 0)));
    assert_error(@() qrobustness.states.nondegenerate_eigenvector(diag([0, 0, 1]), 1), 'qrobustness:states:degenerate', 'degenerate');

    % Symmetry sectors; values from python/tests/test_states.py.
    [H, dH, P] = tfim3();
    [~, ~, gap] = qrobustness.states.nondegenerate_eigenvector(H, 1);
    assert(abs(gap - 0.02931658012883842) <= 1e-10 * 0.0293);
    [W, level] = qrobustness.states.symmetry_sector(H, P, 1);
    assert(isequal(size(W), [8, 4]) && level == 1 && norm(P * W - W) < 1e-12);
    [psi, E, gap_s] = qrobustness.states.nondegenerate_eigenvector(H, 1, P);
    assert(abs(E + 2.09292308277717) <= 1e-12 * 2.1);
    assert(abs(gap_s - 1.8722396629060094) <= 1e-10 * 1.88);
    [~, E1, gap1] = qrobustness.states.nondegenerate_eigenvector(H, 2, P);
    assert(abs(E1 + 2.06360650264833) <= 1e-12 * 2.1);
    assert(abs(gap1 - 1.8136065026483301) <= 1e-10 * 1.82);
    assert(abs(qrobustness.states.half_spread(dH, W) - 0.5) <= 1e-12);
    assert(abs(qrobustness.states.half_spread(dH) - 0.75) <= 1e-12);
    assert(abs(qrobustness.states.preparation_speed(dH, psi, gap_s) - 0.26563269063387196) <= 1e-9 * 0.27);
    assert(abs(qrobustness.states.preparation_speed(dH, psi, gap_s, 'spread', W) - 0.2670598267445748) <= 1e-10 * 0.27);
    hs = arrayfun(@(m) H + m * dH, linspace(0, 0.1, 5), 'UniformOutput', false);
    [total, links] = qrobustness.states.preparation_chain_angle(hs, 1, [], P);
    assert(abs(total - 0.02656436269334333) <= 1e-9 * 0.027 && numel(links) == 4);
    assert(qrobustness.states.preparation_chain_angle(hs) > 50 * total);
    psi_end = qrobustness.states.nondegenerate_eigenvector(hs{end}, 1);
    assert(abs(qrobustness.states.fs_angle(psi, psi_end) - 0.023853507102734494) <= 1e-9 * 0.024);
    % Input leaking out of the sector: the bound still covers the true angle.
    target = qrobustness.states.nondegenerate_eigenvector(H + 0.05 * dH, 1);
    leak = [0.3; -0.1; 0.2; 0.5; -0.4; 0.1; 0.0; 0.2];
    for scale = [0, 1e-3, 1e-1, 1]
        phi = psi + scale * leak;
        phi = phi / norm(phi);
        [angle, nxt] = qrobustness.states.eigen_link_angle(phi, H + 0.05 * dH, 1, [], P);
        assert(abs(nxt' * target) > 1 - 1e-12);
        assert(qrobustness.states.fs_angle(phi, target) <= angle + 1e-12 && angle <= pi / 2);
    end
    Hd = diag([0, 1, 2, 3]);
    S = diag([1, -1, 1, -1]);
    [Wd, level] = qrobustness.states.symmetry_sector(Hd, S, 3);
    assert(level == 2 && norm(S * Wd - Wd) < 1e-12);
    [~, E, gap] = qrobustness.states.nondegenerate_eigenvector(Hd, 3, S);
    assert(E == 2 && gap == 2);
    assert_error(@() qrobustness.states.symmetry_sector(diag([0, 0, 1]), diag([1, -1, -1]), 1), ...
                 'qrobustness:states:ambiguous', 'degenerate across sectors');
    assert_error(@() qrobustness.states.symmetry_sector(Hd, ones(4), 1), 'qrobustness:states:symmetry', 'not commuting');
    assert_error(@() qrobustness.states.symmetry_sector(Hd, triu(ones(4)), 1), 'qrobustness:states:symmetry', 'not Hermitian');
    assert_error(@() qrobustness.states.half_spread(ones(4), Wd), 'qrobustness:states:invariant', 'not invariant');
end

function [H, dH, P] = tfim3()
%TFIM3 Open TFIM chain, L = 3, h = 1/4, its derivative and the parity.
    X = [0, 1; 1, 0];
    Z = [1, 0; 0, -1];
    I = eye(2);
    xs = kron(kron(X, I), I) + kron(kron(I, X), I) + kron(kron(I, I), X);
    H = -kron(kron(Z, Z), I) - kron(kron(I, Z), Z) - 0.25 * xs;
    dH = -0.25 * xs;
    P = kron(kron(X, X), X);
end

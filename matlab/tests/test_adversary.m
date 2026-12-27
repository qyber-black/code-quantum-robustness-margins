% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_adversary()
%TEST_ADVERSARY Adversarial trajectory witnesses (qrobustness.adversary).
%   Peer of python/tests/test_adversary.py; same values.

    X = [0 1; 1 0];
    Z = [1 0; 0 -1];
    I2 = eye(2);
    U1 = [0.9, -0.4, 1.1, 0.3, -0.8, 0.5];
    U2 = [0.2, 0.7, -0.6, 1.0, 0.4, -0.3];
    DT = 0.25;
    DELTA = [0.02; -0.01; 0.03; 0.0; -0.02; 0.01];
    H0 = 0.7 * kron(Z, Z);
    X1 = kron(X, I2);
    X2 = kron(I2, X);
    H = cell(1, 6);
    S = cell(1, 6);
    Uf = eye(4);
    for k = 1:6
        H{k} = H0 + U1(k) * X1 + U2(k) * X2;
        S{k} = U1(k) * X1;
        Uf = expm(-1i * DT * (H{k} + 0.01 * (k == 1) * X2)) * Uf;
    end
    rel = @(a, b) abs(a - b) <= 1e-9 * max(1, abs(b));

    ref_value = struct('avg', 0.9998622763761147, 'wc', 0.9998320406371047);
    ref_grad = struct('avg', [-0.002838775970009649, 0.0015302238140702776, -0.004477291898799259, ...
                              -0.0011612955156547256, 0.00260453136242227, -0.0011452053002084398], ...
                      'wc', [-0.003336587354151866, 0.0017556113606200646, -0.005000375667057327, ...
                             -0.0012583937047842167, 0.0026799690387147132, -0.0010950103289851369]);
    kinds = {'avg', 'wc'};
    for c = 1:2
        kind = kinds{c};
        [F, g, psi] = qrobustness.adversary.trajectory_value_and_gradient(H, S, DELTA, DT, Uf, kind);
        assert(rel(F, ref_value.(kind)));
        assert(max(abs(g(:).' - ref_grad.(kind))) <= 1e-11);
        assert(isempty(psi) == strcmp(kind, 'avg'));
        F2 = qrobustness.adversary.trajectory_value(H, S, DELTA, DT, Uf, kind);
        assert(F2 == F);
        % Central differences.
        h = 1e-6;
        fd = zeros(6, 1);
        for k = 1:6
            e = zeros(6, 1);
            e(k) = h;
            fd(k) = (qrobustness.adversary.trajectory_value(H, S, DELTA + e, DT, Uf, kind) ...
                     - qrobustness.adversary.trajectory_value(H, S, DELTA - e, DT, Uf, kind)) / (2 * h);
        end
        assert(max(abs(g - fd)) <= 1e-8);
    end

    % Arc state against the worst-case amplitude.
    [~, ~, ~, Pref] = qrobustness.adversary.segments(H, S, DELTA, DT);
    [F, psi] = qrobustness.adversary.arc_state(Uf' * Pref{end});
    assert(abs(norm(psi) - 1) <= 1e-14);
    assert(abs(F - qrobustness.worstcase.worst_case_amplitude(Pref{end}, Uf)) <= 1e-12);
    assert(qrobustness.adversary.arc_state(diag(exp(1i * [0, 2, 4]))) == 0);

    % Gram matrix and directions.
    G = qrobustness.adversary.sensitivity_gram(H, S, DT);
    assert(isequal(G, G.') && min(eig(G)) >= -1e-14);
    assert(rel(trace(G), 0.1955098411415019));
    assert(rel(G(1, 2), -0.02094613641344077) && rel(G(3, 6), 0.018151586931450057));
    [~, g0] = qrobustness.adversary.trajectory_value_and_gradient(H, S, zeros(6, 1), DT, Uf, 'avg');
    [labels, dirs] = qrobustness.adversary.witness_directions(g0, G, 2, 3);
    ref_labels = {'gradient', 'const+', 'const-', 'gram1+', 'gram1-', 'gram2+', 'gram2-', ...
                  'square1', 'square2', 'square3'};
    ref_dirs = [-1 1 1 -1 1 -1; 1 1 1 1 1 1; -1 -1 -1 -1 -1 -1; 1 -1 1 1 -1 1; -1 1 -1 -1 1 -1; ...
                1 -1 1 -1 1 -1; -1 1 -1 1 -1 1; 1 1 1 -1 -1 -1; 1 1 -1 -1 1 1; 1 -1 -1 1 -1 -1].';
    assert(isequal(labels, ref_labels) && isequal(dirs, ref_dirs));
    for tau = [8, 20, 96]
        [~, sq] = qrobustness.adversary.witness_directions(ones(tau, 1), eye(tau), 0, 6);
        for j = 1:6
            assert(sum(sq(2:end, 3 + j) ~= sq(1:end - 1, 3 + j)) == j);
        end
    end

    % Projected descent stays in the box and descends.
    fun = @(x) qrobustness.adversary.trajectory_value_and_gradient(H, S, x, DT, Uf, 'avg');
    F0 = fun(zeros(6, 1));
    [F, x, ~, it, ev] = qrobustness.adversary.descend_box(fun, 0.5 * ones(6, 1), 0.03, 0, 50);
    assert(max(abs(x)) <= 0.03 && F < F0 && it >= 1 && ev >= it + 1);

    % Witnesses: same decisions as Python, values to rounding.
    ref = {{0.053073028702257885, 0.053073028702257885, 0.12729462965712002, 'ray:gram1-', 8, 1416}, ...
           {0.05071022232527861, 0.05071022232527861, 0.12054349408440651, 'ray:warm', 8, 1473}};
    warm = [];
    for c = 1:2
        w = qrobustness.adversary.trajectory_witness(H, S, DT, Uf, 0.999, kinds{c}, 'warm', warm);
        r = ref{c};
        assert(w.found && rel(w.m_adv, r{1}) && rel(w.m_ray, r{2}) && rel(w.m_const, r{3}));
        assert(strcmp(w.start, r{4}) && w.levels == r{5} && w.evaluations == r{6});
        assert(max(abs(w.delta)) == w.m_adv);
        F = qrobustness.adversary.trajectory_value(H, S, w.delta, DT, Uf, kinds{c});
        assert(F == w.F_adv && F < 0.999);
        warm = w.delta;
    end

    % Nominal violation, and a structure that cannot lower |Tr|.
    w = qrobustness.adversary.trajectory_witness(H, S, DT, Uf, 0.9999999, 'avg');
    assert(w.found && w.m_adv == 0 && strcmp(w.start, 'nominal'));
    w = qrobustness.adversary.trajectory_witness(H, repmat({eye(4)}, 1, 6), DT, Uf, 0.999, 'avg', ...
                                                 'm_cap', 0.5);
    assert(~w.found && isnan(w.m_adv) && isempty(w.delta));
    assert_error(@() qrobustness.adversary.trajectory_value(H, S, DELTA, DT, Uf, 'best'), ...
                 'qrobustness:adversary:Case', 'an unknown case');

    % npz reader returns the stored four-qubit problem.
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    s = qrobustness.compat.read_npz(fullfile(root, 'data', 'controllers', 'chain4q_tf24_K96_lbfgs', 'problem.npz'));
    assert(s.tau == 96 && s.tf == 24 && isequal(size(s.Uf), [16, 16]));
    assert(norm(s.Uf' * s.Uf - eye(16)) <= 1e-12);
end

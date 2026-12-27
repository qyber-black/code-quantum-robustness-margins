% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_paulisum()
%TEST_PAULISUM Pauli-sum Gram data and separable weights vs shared values
%   and the dense library.
%   REF values from python/tests/test_paulisum.py:
%   A = 2 XZ + II/2, B = XZ - 3 YY, C = (ZI + XI)/4 on two qubits.

    A = qrobustness.paulisum.pauli_sum({'XZ', 'II', 'XZ'}, [1, 0.5, 1]);
    B = qrobustness.paulisum.pauli_sum({'XZ', 'YY'}, [1, -3]);
    C = qrobustness.paulisum.pauli_sum({'ZI', 'XI'}, [0.25, 0.25]);
    lists = {{A, qrobustness.paulisum.scaled(A, 2)}, {B, B}, {C, qrobustness.paulisum.scaled(C, 0)}};
    dts = [0.5, 0.25];

    ref_Q1 = [4, 2, 0; 2, 10, 0; 0, 0, 0.125];
    ref_Q2 = [16, 4, 0; 4, 10, 0; 0, 0, 0];
    ref_choi = [2, 3.1622776601683795, 0.35355339059327373];
    ref_bound = [2, 4, 0.5];
    ref_exact = [true, false, false];
    ref_w = [2, 2.3717082451262845, 0.17677669529663687];
    ref_s = [2, 3, 0.25];
    ref_cost = [13, 10, 12, 8, 26];
    ref_half_spread = [2, 4, 0.35355339059327373];

    % Canonical form.
    assert(isequal(A.labels, {'II', 'XZ'}) && isequal(A.coeffs, [0.5, 2]));
    assert(isequal(C.labels, {'XI', 'ZI'}));
    Z = qrobustness.paulisum.pauli_sum({'ZZ', 'ZZ'}, [1, -1]);
    assert(isempty(Z.labels) && isempty(Z.coeffs));
    T = qrobustness.paulisum.traceless_part(A);
    assert(isequal(T.labels, {'XZ'}) && isequal(T.coeffs, 2));

    % Reference values.
    Q = qrobustness.paulisum.interval_grams(lists);
    assert(isequal(Q{1}, ref_Q1) && isequal(Q{2}, ref_Q2));
    ops = {A, B, C};
    for j = 1:3
        assert(abs(qrobustness.paulisum.choi_speed(ops{j}) - ref_choi(j)) <= 1e-15 * ref_choi(j));
        [b, e] = qrobustness.paulisum.half_spread_bound(ops{j});
        assert(b == ref_bound(j) && e == ref_exact(j));
    end
    [w, s, exact] = qrobustness.paulisum.separable_weights(lists, dts);
    assert(all(abs(w - ref_w) <= 1e-15 * ref_w));
    assert(isequal(s, ref_s) && isequal(exact, ref_exact));
    c = qrobustness.paulisum.gram_cost(lists);
    assert(isequal([c.lookups, c.products, c.entries, c.terms, c.stored], ref_cost));

    % Dense library: Grams and half-spreads.
    dense = cell(1, 3);
    for j = 1:3
        dense{j} = {qrobustness.paulisum.to_matrix(lists{j}{1}, 2), qrobustness.paulisum.to_matrix(lists{j}{2}, 2)};
    end
    G = qrobustness.lengthspace.interval_grams(dense, true, true);
    for k = 1:2
        assert(max(abs(G{k}(:) - Q{k}(:))) <= 1e-14);
    end
    for j = 1:3
        h = qrobustness.states.half_spread(qrobustness.paulisum.to_matrix(ops{j}));
        assert(abs(h - ref_half_spread(j)) <= 1e-14 * ref_half_spread(j));
    end

    % Pauli matrices are Kronecker products, qubit 1 leftmost.
    one = struct('I', eye(2), 'X', [0, 1; 1, 0], 'Y', [0, -1i; 1i, 0], 'Z', [1, 0; 0, -1]);
    letters = 'IXYZ';
    for a = 1:4
        for b = 1:4
            label = [letters(a), letters(b)];
            M = kron(one.(label(1)), one.(label(2)));
            assert(isequal(qrobustness.paulisum.to_matrix(qrobustness.paulisum.pauli_sum({label}, 1)), M));
        end
    end

    % Invalid input.
    assert_error(@() qrobustness.paulisum.pauli_sum({'XQ'}, 1), 'qrobustness:paulisum:Label', 'bad letter');
    assert_error(@() qrobustness.paulisum.pauli_sum({'X', 'XX'}, [1, 1]), 'qrobustness:paulisum:Label', 'mixed lengths');
    assert_error(@() qrobustness.paulisum.pauli_sum({'X'}, [1, 2]), 'qrobustness:paulisum:Size', 'count');
    assert_error(@() qrobustness.paulisum.pauli_sum({'X'}, 1i), 'qrobustness:paulisum:Coefficient', 'complex');
    assert_error(@() qrobustness.paulisum.pauli_sum({'X'}, NaN), 'qrobustness:paulisum:Coefficient', 'NaN');
    X = qrobustness.paulisum.pauli_sum({'X'}, 1);
    XX = qrobustness.paulisum.pauli_sum({'XX'}, 1);
    assert_error(@() qrobustness.paulisum.gram({X, XX}), 'qrobustness:paulisum:Qubits', 'qubit counts');
    assert_error(@() qrobustness.paulisum.interval_grams({{A}, {A, A}}), 'qrobustness:paulisum:Structures', 'ragged');
    assert_error(@() qrobustness.paulisum.separable_weights(lists, -1), 'qrobustness:paulisum:Durations', 'duration');
    assert_error(@() qrobustness.paulisum.to_matrix(Z), 'qrobustness:paulisum:Qubits', 'empty sum');
    assert_error(@() qrobustness.paulisum.to_matrix(XX, 3), 'qrobustness:paulisum:Qubits', 'qubit count');
end

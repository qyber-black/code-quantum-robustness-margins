% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_nprandom()
%TEST_NPRANDOM qrobustness.nprandom draws NumPy default_rng bit for bit.
%   Values from python/tests/test_nprandom_reference.py, checked against NumPy.

    ref = struct();
    ref(1).seed = 0;
    ref(1).raw = {'11749869230777074271', '4976686463289251617', '755828109848996024'};
    ref(1).random = {'3f90ec9ed84d0bc0', '3fea064f4f059bca', '3fed354b2f34c803'};
    ref(1).normal = {'3ff4dd2f26bd103c', '3fee4e7cbc69bca3', 'bfe684ffc1daaf28'};
    ref(1).uniform = {'3ffbd83a01e3d5ae', '3ff436f1d351c00c', 'bfffd321e5d5105c'};
    ref(1).int2 = [0, 1, 1, 0, 1, 1, 1, 0];
    ref(1).int3 = 0;
    ref(1).int31 = 1853662621;
    ref(1).choice = [-1, 1, -1, -1, -1, -1];
    ref(1).norep = [10, 3, 31, 20, 0, 16, 28, 26];
    ref(1).after = '3fe5eff5be6c250e';
    ref(2).seed = 20260801;
    ref(2).raw = {'7850863605856063888', '4284639571502882761', '16020588964769590123'};
    ref(2).random = {'3febb2b56780e027', '3fe7a82467cfaf55', '3fee1e2dce4f28ae'};
    ref(2).normal = {'bff6146418ec5fe4', 'bfd6e2828513c982', 'bfbac41a8085249d'};
    ref(2).uniform = {'3fe22133702f081c', 'bfe8dec9db185278', 'bfd901bcc83b0518'};
    ref(2).int2 = [1, 1, 1, 1, 1, 1, 0, 0];
    ref(2).int3 = 0;
    ref(2).int31 = 623434605;
    ref(2).choice = [-1, 1, 1, -1, 1, 1];
    ref(2).norep = [24, 30, 19, 17, 7, 1, 8, 21];
    ref(2).after = '3fe5e50e3424c737';

    for r = ref
        g = qrobustness.nprandom.default_rng(r.seed);
        for i = 1:3
            [x, g] = qrobustness.nprandom.next_uint64(g);
            assert(strcmp(uint64_string(x), r.raw{i}), 'seed %d: raw draw %d', r.seed, i);
        end
        [x, g] = qrobustness.nprandom.random(g, 3);
        check_hex(x, r.random, r.seed, 'random');
        [x, g] = qrobustness.nprandom.standard_normal(g, 3);
        check_hex(x, r.normal, r.seed, 'standard_normal');
        [x, g] = qrobustness.nprandom.uniform(g, -2, 2, 3);
        check_hex(x, r.uniform, r.seed, 'uniform');
        [k, g] = qrobustness.nprandom.integers(g, 0, 2, 8);
        assert(isequal(k, r.int2), 'seed %d: integers(0, 2, 8)', r.seed);
        [k, g] = qrobustness.nprandom.integers(g, 0, 3);
        assert(k == r.int3, 'seed %d: integers(3)', r.seed);
        [k, g] = qrobustness.nprandom.integers(g, 0, 2^31);
        assert(k == r.int31, 'seed %d: integers(2^31)', r.seed);
        [x, g] = qrobustness.nprandom.choice(g, [-1, 1], 6);
        assert(isequal(x, r.choice), 'seed %d: choice with replacement', r.seed);
        [x, g] = qrobustness.nprandom.choice(g, 32, 8, false);
        assert(isequal(x, r.norep), 'seed %d: choice without replacement', r.seed);
        [x, ~] = qrobustness.nprandom.random(g, 1);
        check_hex(x, {r.after}, r.seed, 'random after');
    end

    % The 304th normal of seed 0 takes the ziggurat tail branch.
    g = qrobustness.nprandom.default_rng(0);
    [x, g] = qrobustness.nprandom.standard_normal(g, 400);
    check_hex(x([304, 400]), {'c00e2d9e98d87bc6', '3fdc6a5ae74c0370'}, 0, 'tail');
    [x, ~] = qrobustness.nprandom.random(g, 1);
    check_hex(x, {'3fc6289670bf4c3c'}, 0, 'random after the tail');

    % A batch of draws equals the same number of single draws.
    g = qrobustness.nprandom.default_rng(7);
    [xb, gb] = qrobustness.nprandom.next_uint64_batch(g, 5);
    for i = 1:5
        [x, g] = qrobustness.nprandom.next_uint64(g);
        assert(x == xb(i), 'batch draw %d', i);
    end
    assert(isequal(g.state, gb.state), 'batch state');
end

function check_hex(x, expected, seed, what)
    for i = 1:numel(expected)
        got = lower(num2hex(x(i)));
        assert(strcmp(got, expected{i}), 'seed %d: %s draw %d is %s, expected %s', ...
            seed, what, i, got, expected{i});
    end
end

function s = uint64_string(x)
    % Decimal digits of a uint64 without a double round trip.
    s = '';
    while x > 0
        q = idivide(x, uint64(10), 'floor');
        s = [char('0' + double(x - q * 10)), s]; %#ok<AGROW>
        x = q;
    end
    if isempty(s); s = '0'; end
end

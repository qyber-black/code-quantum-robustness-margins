% SPDX-FileCopyrightText: (C) 2014 Melissa O'Neill <oneill@pcg-random.org>
% SPDX-FileCopyrightText: (C) 2019 Kevin Sheppard
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause AND MIT
function g = default_rng(seed)
%DEFAULT_RNG NumPy's default_rng(seed): a PCG64 generator seeded through SeedSequence.
%   seed - nonnegative integer below 2^53
%   g    - state passed to and returned by the other nprandom functions.
%          Fields: state and inc (128-bit integers as eight 16-bit limbs,
%          least significant first), has_uint32, and uinteger (NumPy's
%          buffered upper half of a 64-bit draw for 32-bit requests).
%
%   Stream equals numpy.random.default_rng(seed) bit for bit. MATLAB
%   integer classes saturate, so 32-, 64- and 128-bit modular arithmetic
%   is exact in doubles on 16-bit limbs.
%
%   Peer of numpy.random.default_rng (PCG64, SeedSequence).

    if ~(isscalar(seed) && seed >= 0 && seed == floor(seed) && seed < 2^53)
        error('qrobustness:nprandom:seed', 'seed must be an integer in [0, 2^53)');
    end
    w = seed_sequence(seed, 8);
    % generate_state(4, uint64): v_i = w(2i-1) + 2^32 w(2i); initstate =
    % v_1 * 2^64 + v_2, initseq = v_3 * 2^64 + v_4.
    initstate = [split16(w(3)), split16(w(4)), split16(w(1)), split16(w(2))];
    initseq = [split16(w(7)), split16(w(8)), split16(w(5)), split16(w(6))];
    % inc = (initseq << 1) | 1 (mod 2^128).
    shifted = 2 * initseq;
    inc = mod(shifted, 65536) + [0, floor(shifted(1:7) / 65536)];
    inc(1) = inc(1) + 1;
    g = struct('state', zeros(1, 8), 'inc', inc, 'has_uint32', false, 'uinteger', 0);
    g.state = qrobustness.nprandom.pcg_step(g.state, g.inc);
    g.state = add128(g.state, initstate);
    g.state = qrobustness.nprandom.pcg_step(g.state, g.inc);
end

function limbs = split16(v)
    % 32-bit word as two 16-bit limbs, least significant first.
    limbs = [mod(v, 65536), floor(v / 65536)];
end

function c = add128(a, b)
    c = a + b;
    for i = 1:7
        carry = floor(c(i) / 65536);
        c(i) = c(i) - carry * 65536;
        c(i + 1) = c(i + 1) + carry;
    end
    c(8) = mod(c(8), 65536);
end

function out = seed_sequence(seed, n_words)
    % numpy.random.SeedSequence(seed).generate_state(n_words, uint32).
    init_a = 1135663077;   % 0x43b0d7e5
    mult_a = 2468251765;   % 0x931e8875
    init_b = 2337405405;   % 0x8b51f9dd
    mult_b = 1492356589;   % 0x58f38ded
    entropy = [];
    n = seed;
    while n > 0
        entropy(end + 1) = mod(n, 2^32); %#ok<AGROW>
        n = floor(n / 2^32);
    end
    if isempty(entropy)
        entropy = 0;
    end
    pool = zeros(1, 4);
    hash_const = init_a;
    for i = 1:4
        value = 0;
        if i <= numel(entropy)
            value = entropy(i);
        end
        [pool(i), hash_const] = hashmix(value, hash_const, mult_a);
    end
    for src = 1:4
        for dst = 1:4
            if src ~= dst
                [h, hash_const] = hashmix(pool(src), hash_const, mult_a);
                pool(dst) = mix(pool(dst), h);
            end
        end
    end
    for src = 5:numel(entropy)
        for dst = 1:4
            [h, hash_const] = hashmix(entropy(src), hash_const, mult_a);
            pool(dst) = mix(pool(dst), h);
        end
    end
    out = zeros(1, n_words);
    hash_const = init_b;
    for i = 1:n_words
        value = bitxor(pool(mod(i - 1, 4) + 1), hash_const);
        hash_const = mul32(hash_const, mult_b);
        value = mul32(value, hash_const);
        out(i) = bitxor(value, floor(value / 65536));
    end
end

function [value, hash_const] = hashmix(value, hash_const, mult_a)
    value = bitxor(value, hash_const);
    hash_const = mul32(hash_const, mult_a);
    value = mul32(value, hash_const);
    value = bitxor(value, floor(value / 65536));
end

function r = mix(x, y)
    r = mod(mul32(3389127133, x) - mul32(1232336661, y), 2^32);  % 0xca01f9dd, 0x4973f715
    r = bitxor(r, floor(r / 65536));
end

function c = mul32(a, b)
    % a * b mod 2^32 exactly: each partial product stays below 2^49.
    a_hi = floor(a / 65536);
    a_lo = a - a_hi * 65536;
    c = mod(a_lo * b + mod(a_hi * b, 65536) * 65536, 2^32);
end

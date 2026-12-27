% SPDX-FileCopyrightText: (C) 2014 Melissa O'Neill <oneill@pcg-random.org>
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND MIT
function [x, g, states] = next_uint64_batch(g, n)
%NEXT_UINT64_BATCH n consecutive 64-bit PCG64 outputs in one call.
%   g      - generator from qrobustness.nprandom.default_rng
%   n      - number of draws
%   x      - 1-by-n uint64 row, as n calls of next_uint64; g - the advanced
%            generator
%   states - n-by-8 limb states after each draw. A caller that consumes
%            only the first k draws can rewind with g.state = states(k, :).
%
%   LCG step and XSL-RR output are inlined, so long streams are several
%   times faster than repeated next_uint64 in Octave.
%
%   Peer of NumPy's pcg64_next64, repeated.

    mult = [63045, 40908, 57188, 17285, 23972, 8134, 60677, 9056];
    % c = s * mult (mod 2^128) as one product with the lower-triangular
    % Toeplitz matrix of multiplier limbs; entries stay below 2^38.
    T = toeplitz(mult, [mult(1), zeros(1, 7)]);
    inc = g.inc(:);
    s = g.state(:);
    x = zeros(1, n, 'uint64');
    states = zeros(n, 8);
    for t = 1:n
        c = inc + T * s;
        carry = floor(c / 65536);
        while any(carry(1:7))
            c = c - 65536 * carry + [0; carry(1:7)];
            carry = floor(c / 65536);
        end
        c(8) = mod(c(8), 65536);
        s = c;
        states(t, :) = s.';
        v = bitxor(s(1:4), s(5:8));
        y = uint64(v(1) + 65536 * v(2) + 4294967296 * v(3)) + bitshift(uint64(v(4)), 48);
        rot = floor(s(8) / 1024);
        if rot > 0
            y = bitor(bitshift(y, -rot), bitshift(y, 64 - rot));
        end
        x(t) = y;
    end
    if n > 0
        g.state = s.';
    end
end

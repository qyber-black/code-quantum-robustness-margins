% SPDX-FileCopyrightText: (C) 2005-2017 NumPy Developers
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
function [v, g] = bounded_uint32(g, span)
%BOUNDED_UINT32 One integer in [0, span] by Lemire's rejection on 32-bit draws.
%   g    - generator from qrobustness.nprandom.default_rng
%   span - inclusive upper end, below 2^32
%   v    - the draw (double); g - the advanced generator
%
%   Peer of buffered_bounded_lemire_uint32 (and the 32-bit branch of
%   random_bounded_uint64). The 64-bit product of a 32-bit draw and
%   span + 1 is split at 2^16 so every partial product is exact.

    if span == 0
        v = 0;
        return
    end
    if span == 4294967295
        [v, g] = qrobustness.nprandom.next_uint32(g);
        return
    end
    excl = span + 1;
    [x, g] = qrobustness.nprandom.next_uint32(g);
    [hi, lo] = mul_split(x, excl);
    if lo < excl
        threshold = mod(4294967295 - span, excl);
        while lo < threshold
            [x, g] = qrobustness.nprandom.next_uint32(g);
            [hi, lo] = mul_split(x, excl);
        end
    end
    v = hi;
end

function [hi, lo] = mul_split(x, r)
    % x * r = hi * 2^32 + lo for x < 2^32, r <= 2^32.
    x_hi = floor(x / 65536);
    a = x_hi * r;
    b = (x - x_hi * 65536) * r;
    a_lo = mod(a, 65536);
    t = a_lo * 65536 + b;
    lo = mod(t, 2^32);
    hi = (a - a_lo) / 65536 + (t - lo) / 2^32;
end

% SPDX-FileCopyrightText: (C) 2005-2017 NumPy Developers
% SPDX-FileCopyrightText: (C) 2019 Kevin Sheppard
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
function [k, g] = integers(g, low, high, n)
%INTEGERS Integers in [low, high), as numpy Generator.integers(low, high, n).
%   g         - generator from qrobustness.nprandom.default_rng
%   low, high - range; high - low - 1 below 2^32
%   n         - number of draws (default 1)
%   k         - 1-by-n row of doubles; g - the advanced generator
%
%   Lemire multiply-shift rejection on 32-bit draws, as NumPy
%   random_bounded_uint64_fill for ranges that fit 32 bits.
%
%   Peer of numpy.random.Generator.integers.

    if nargin < 4; n = 1; end
    span = high - low - 1;
    if span < 0 || span >= 2^32 || span ~= floor(span)
        error('qrobustness:nprandom:range', 'need low < high and high - low <= 2^32');
    end
    k = zeros(1, n);
    for i = 1:n
        [v, g] = qrobustness.nprandom.bounded_uint32(g, span);
        k(i) = low + v;
    end
end

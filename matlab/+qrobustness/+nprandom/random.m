% SPDX-FileCopyrightText: (C) 2005-2017 NumPy Developers
% SPDX-FileCopyrightText: (C) 2019 Kevin Sheppard
% SPDX-FileCopyrightText: (C) 2014 Melissa O'Neill <oneill@pcg-random.org>
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause AND MIT
function [u, g] = random(g, n)
%RANDOM Doubles in [0, 1), as numpy Generator.random.
%   g - generator from qrobustness.nprandom.default_rng
%   n - number of draws (default 1)
%   u - 1-by-n row of (x >> 11) 2^-53 for 64-bit draws x; g - the advanced
%       generator
%
%   Peer of numpy.random.Generator.random.

    if nargin < 2; n = 1; end
    [x, g] = qrobustness.nprandom.next_uint64_batch(g, n);
    u = double(bitshift(x, -11)) * 2^-53;
end

% SPDX-FileCopyrightText: (C) 2014 Melissa O'Neill <oneill@pcg-random.org>
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND MIT
function [x, g] = next_uint64(g)
%NEXT_UINT64 One 64-bit PCG64 output (XSL-RR), as NumPy's random_raw.
%   g - generator from qrobustness.nprandom.default_rng
%   x - uint64 draw; g - the advanced generator
%
%   Peer of NumPy's pcg64_next64.

    g.state = qrobustness.nprandom.pcg_step(g.state, g.inc);
    s = g.state;
    v = bitxor(s(1:4), s(5:8));
    x = bitor(bitor(uint64(v(1)), bitshift(uint64(v(2)), 16)), ...
              bitor(bitshift(uint64(v(3)), 32), bitshift(uint64(v(4)), 48)));
    rot = floor(s(8) / 1024);
    if rot > 0
        x = bitor(bitshift(x, -rot), bitshift(x, 64 - rot));
    end
end

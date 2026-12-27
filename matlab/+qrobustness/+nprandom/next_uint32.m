% SPDX-FileCopyrightText: (C) 2014 Melissa O'Neill <oneill@pcg-random.org>
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND MIT
function [x, g] = next_uint32(g)
%NEXT_UINT32 One 32-bit draw, the low half of a 64-bit draw with the high half buffered.
%   g - generator from qrobustness.nprandom.default_rng
%   x - the draw, a double in [0, 2^32); g - the advanced generator
%
%   Peer of NumPy's pcg64_next32.

    if g.has_uint32
        g.has_uint32 = false;
        x = g.uinteger;
        return
    end
    [v, g] = qrobustness.nprandom.next_uint64(g);
    g.has_uint32 = true;
    g.uinteger = double(bitshift(v, -32));
    x = double(bitand(v, uint64(4294967295)));
end

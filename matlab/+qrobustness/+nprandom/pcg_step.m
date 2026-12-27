% SPDX-FileCopyrightText: (C) 2014 Melissa O'Neill <oneill@pcg-random.org>
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND MIT
function state = pcg_step(state, inc)
%PCG_STEP One PCG64 LCG step, state * 0x2360ED051FC65DA44385DF649FCCF645 + inc (mod 2^128).
%   state, inc - 128-bit integers as eight 16-bit limbs, least significant
%                first. The partial products stay below 2^35, so the
%                double arithmetic is exact.
%
%   Internal to qrobustness.nprandom.

    persistent mult
    if isempty(mult)
        mult = [63045, 40908, 57188, 17285, 23972, 8134, 60677, 9056];
    end
    c = inc;
    for i = 1:8
        c(i:8) = c(i:8) + state(i) * mult(1:9 - i);
    end
    for i = 1:7
        carry = floor(c(i) / 65536);
        c(i) = c(i) - carry * 65536;
        c(i + 1) = c(i + 1) + carry;
    end
    c(8) = mod(c(8), 65536);
    state = c;
end

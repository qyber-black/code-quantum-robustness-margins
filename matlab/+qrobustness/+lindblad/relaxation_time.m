% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function T1 = relaxation_time(gamma_minus)
%RELAXATION_TIME T_1 = 1/gamma_-; a zero rate gives an infinite time.
%   T1 = qrobustness.lindblad.relaxation_time(gamma_minus)
%
%   Peer of python/src/qrobustness/lindblad.py:relaxation_time.

    g = double(gamma_minus);
    if g < 0
        error('qrobustness:lindblad:Rate', 'gamma_minus must be non-negative');
    end
    if g == 0
        T1 = Inf;
    else
        T1 = 1 / g;
    end
end

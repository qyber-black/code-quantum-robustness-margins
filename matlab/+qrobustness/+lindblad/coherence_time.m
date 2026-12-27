% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function T2 = coherence_time(gamma_z, gamma_minus)
%COHERENCE_TIME Total coherence time T_2 with 1/T_2 = 2 gamma_z + gamma_-/2.
%   T2 = qrobustness.lindblad.coherence_time(gamma_z, gamma_minus)
%
%   gamma_z     - dephasing rate (non-negative)
%   gamma_minus - amplitude-damping rate (non-negative, default 0)
%   T2          - infinite if both rates are zero
%
%   Peer of python/src/qrobustness/lindblad.py:coherence_time.

    if nargin < 2 || isempty(gamma_minus); gamma_minus = 0; end
    gz = double(gamma_z);
    gm = double(gamma_minus);
    if gz < 0 || gm < 0
        error('qrobustness:lindblad:Rate', 'rates must be non-negative');
    end
    inv = 2 * gz + 0.5 * gm;
    if inv == 0
        T2 = Inf;
    else
        T2 = 1 / inv;
    end
end

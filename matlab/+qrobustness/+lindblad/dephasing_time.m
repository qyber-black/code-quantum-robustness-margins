% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function Tphi = dephasing_time(gamma_z)
%DEPHASING_TIME Pure-dephasing time T_phi = 1/(2 gamma_z); infinite for a zero rate.
%   Tphi = qrobustness.lindblad.dephasing_time(gamma_z)
%
%   This equals T_2 only without amplitude damping. See coherence_time.
%
%   Peer of python/src/qrobustness/lindblad.py:dephasing_time.

    g = double(gamma_z);
    if g < 0
        error('qrobustness:lindblad:Rate', 'gamma_z must be non-negative');
    end
    if g == 0
        Tphi = Inf;
    else
        Tphi = 1 / (2 * g);
    end
end

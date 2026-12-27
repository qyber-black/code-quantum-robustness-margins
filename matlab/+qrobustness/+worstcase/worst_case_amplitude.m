% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function F = worst_case_amplitude(U, Uf)
%WORST_CASE_AMPLITUDE Worst-case amplitude F_wc = min_psi |<psi| Uf' U |psi>|.
%   U, Uf - achieved and target unitaries (N x N)
%   F     - distance from 0 to the eigenvalue hull of Uf' U: cos(L/2)
%           when they lie on an arc of length L < pi, otherwise 0
%
%   A single-qubit W in SU(2) with trace 2 cos(phi) has F_wc = |cos(phi)|.
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_amplitude.

    theta = qrobustness.worstcase.worst_case_angle(U, Uf);
    if theta >= pi / 2
        F = 0;
    else
        F = cos(theta);
    end
end

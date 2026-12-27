% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = worst_case_rate_radius(F0, L, FT)
%WORST_CASE_RATE_RADIUS One-step worst-case radius (F_wcch(Phi_0) - F_T^2)/L, else 0.
%   F0 - lower bound on F_wcch(Phi_0): worst_case_channel_fidelity of a
%        unitary nominal or worst_case_channel_lower
%   L  - Lipschitz constant of process fidelity in the rate,
%        (1/2) t_f ||D||_dia (rate_lipschitz), or the diamond gauge of
%        a unit displacement
%   FT - amplitude threshold, 0 < FT <= 1; the channel threshold is FT^2
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_rate_radius.

    if ~(FT > 0 && FT <= 1)
        error('qrobustness:worstcase:Threshold', 'FT must satisfy 0 < FT <= 1.');
    end
    if ~(L > 0)
        error('qrobustness:worstcase:Lipschitz', 'L must be positive.');
    end
    r = max(0, (F0 - FT^2) / L);
end

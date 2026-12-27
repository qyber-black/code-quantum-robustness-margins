% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function L = worst_case_gauge_L_dir(g, d, FT)
%WORST_CASE_GAUGE_L_DIR Directional Lipschitz constant sqrt(1 - F_T^2) C_wc(d) of F_wc.
%   g  - from qrobustness.worstcase.worst_case_gauge
%   d  - direction (p entries)
%   FT - threshold, 0 < FT < 1
%
%   Valid on the safe set F_wc >= F_T, where sin(theta_wc) is at most
%   sqrt(1 - F_T^2).
%
%   Peer of python/src/qrobustness/worstcase.py:WorstCaseGauge.L_dir.

    if ~(FT > 0 && FT < 1)
        error('qrobustness:worstcase:Threshold', 'FT must satisfy 0 < FT < 1.');
    end
    L = sqrt(1 - FT * FT) * qrobustness.worstcase.worst_case_gauge_C(g, d);
end

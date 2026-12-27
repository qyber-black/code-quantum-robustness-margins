% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function tf = worst_case_gauge_contains(g, x, F_nu, FT)
%WORST_CASE_GAUGE_CONTAINS True if C_wc(x) <= arccos F_T - arccos F_nu.
%   g    - from qrobustness.worstcase.worst_case_gauge
%   x    - displacement (p entries)
%   F_nu - worst-case amplitude at the centre
%   FT   - threshold
%
%   Peer of python/src/qrobustness/worstcase.py:WorstCaseGauge.contains.

    tf = qrobustness.worstcase.worst_case_gauge_C(g, x) ...
        <= qrobustness.worstcase.worst_case_gauge_budget(F_nu, FT);
end

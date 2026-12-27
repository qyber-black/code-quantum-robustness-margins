% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function b = worst_case_gauge_budget(F_nu, FT)
%WORST_CASE_GAUGE_BUDGET Angle budget arccos F_T - arccos F_nu on worst-case amplitudes.
%   F_nu - worst-case amplitude at the centre
%   FT   - threshold on the worst-case amplitude
%
%   Peer of python/src/qrobustness/worstcase.py:WorstCaseGauge.budget.

    b = qrobustness.lengthspace.angle_budget(F_nu, FT);
end

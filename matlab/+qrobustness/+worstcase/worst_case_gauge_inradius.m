% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = worst_case_gauge_inradius(g, F_nu, FT)
%WORST_CASE_GAUGE_INRADIUS Certified Euclidean inradius budget/alpha of the region.
%   g    - from qrobustness.worstcase.worst_case_gauge
%   F_nu - worst-case amplitude at the centre
%   FT   - threshold
%
%   Peer of python/src/qrobustness/worstcase.py:WorstCaseGauge.inradius.

    r = qrobustness.lengthspace.margin_from(qrobustness.worstcase.worst_case_gauge_budget(F_nu, FT), ...
                                            qrobustness.worstcase.worst_case_gauge_alpha(g));
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = worst_case_gauge_lipschitz_radius(g, d, F_nu, FT)
%WORST_CASE_GAUGE_LIPSCHITZ_RADIUS Radius (F_nu - F_T)/L_dir(d) of the weaker Lipschitz form.
%   g    - from qrobustness.worstcase.worst_case_gauge
%   d    - direction (p entries)
%   F_nu - worst-case amplitude at the centre
%   FT   - threshold, 0 < FT < 1
%
%   Peer of python/src/qrobustness/worstcase.py:WorstCaseGauge.lipschitz_radius.

    r = qrobustness.lengthspace.margin_from(F_nu - FT, ...
                                            qrobustness.worstcase.worst_case_gauge_L_dir(g, d, FT));
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function tf = angular_gauge_contains(g, x, F_nu, FT)
%ANGULAR_GAUGE_CONTAINS Whether x lies in the certified region C^stat_FS(x) <= budget.
%   tf = qrobustness.multiparam.angular_gauge_contains(g, x, F_nu, FT)
%
%   g    - from qrobustness.multiparam.angular_gauge
%   x    - offset from the safe centre
%   F_nu - fidelity at the centre
%   FT   - fidelity threshold
%
%   Peer of python/src/qrobustness/multiparam.py:AngularGauge.contains.

    tf = qrobustness.lengthspace.path_gauge_C(g, x) ...
        <= qrobustness.multiparam.angular_gauge_budget(F_nu, FT);
end

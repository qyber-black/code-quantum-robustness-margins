% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function v = worst_case_gauge_separable(g, m)
%WORST_CASE_GAUGE_SEPARABLE Separable bound sum_j m_j sum_k dt_k ||H_j^(k)||_c on the box gauge.
%   g - from qrobustness.worstcase.worst_case_gauge
%   m - box half-widths (p entries)
%
%   Peer of python/src/qrobustness/worstcase.py:WorstCaseGauge.separable.

    m = check_widths(g, m);
    v = 0;
    for j = 1:g.p
        speed = 0;
        for k = 1:numel(g.dts)
            speed = speed + g.dts(k) * qrobustness.states.half_spread(g.structures(:, :, j, k));
        end
        v = v + m(j) * speed;
    end
end

function m = check_widths(g, m)
    m = m(:);
    if numel(m) ~= g.p || any(~isfinite(m)) || ~isreal(m)
        error('qrobustness:worstcase:Weights', 'Give one finite entry per structure.');
    end
    if any(m < 0)
        error('qrobustness:worstcase:Widths', 'Box half-widths must be nonnegative.');
    end
end

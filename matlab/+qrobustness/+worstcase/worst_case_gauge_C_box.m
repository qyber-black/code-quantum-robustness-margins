% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function v = worst_case_gauge_C_box(g, m)
%WORST_CASE_GAUGE_C_BOX Supremum of int ||sum_j delta_j(t) H_j||_c dt over |delta_j| <= m_j.
%   g - from qrobustness.worstcase.worst_case_gauge
%   m - box half-widths (p entries)
%
%   Half spread is convex, so each interval term is maximised at a
%   2^p sign vertex. Measurable trajectories may switch vertex between
%   intervals, so the interval sum is exact for them.
%
%   Peer of python/src/qrobustness/worstcase.py:WorstCaseGauge.C_box.

    m = check_widths(g, m);
    p = g.p;
    v = 0;
    for k = 1:numel(g.dts)
        best = 0;
        for s = 0:2^p - 1
            sig = -ones(p, 1);
            sig(logical(bitget(s, 1:p))) = 1;
            X = combine(g.structures(:, :, :, k), sig .* m);
            best = max(best, qrobustness.states.half_spread(X));
        end
        v = v + g.dts(k) * best;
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

function X = combine(S, x)
    % sum_j x_j S(:, :, j) for one interval.
    X = sum(S .* reshape(x, 1, 1, numel(x)), 3);
end

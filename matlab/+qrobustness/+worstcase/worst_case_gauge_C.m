% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function v = worst_case_gauge_C(g, x)
%WORST_CASE_GAUGE_C Gauge value C_wc(x) = sum_k dt_k ||sum_j x_j H_j^(k)||_c.
%   g - from qrobustness.worstcase.worst_case_gauge
%   x - displacement (p entries)
%
%   Peer of python/src/qrobustness/worstcase.py:WorstCaseGauge.C.

    x = check_weights(g, x);
    v = 0;
    for k = 1:numel(g.dts)
        v = v + g.dts(k) * qrobustness.states.half_spread(combine(g.structures(:, :, :, k), x));
    end
end

function x = check_weights(g, x)
    x = x(:);
    if numel(x) ~= g.p || any(~isfinite(x)) || ~isreal(x)
        error('qrobustness:worstcase:Weights', 'Give one finite entry per structure.');
    end
end

function X = combine(S, x)
    % sum_j x_j S(:, :, j) for one interval.
    X = sum(S .* reshape(x, 1, 1, numel(x)), 3);
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [v, e, value] = trajectory_best(pc, d, starts)
%TRAJECTORY_BEST Best trajectory ascent over the start vectors.
%   [v, e, value] = qrobustness.kosut.trajectory_best(pc, d, starts)
%
%   starts defaults to qrobustness.kosut.trajectory_starts(pc). The
%   first start wins ties.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_best.

    if nargin < 3 || isempty(starts)
        starts = qrobustness.kosut.trajectory_starts(pc);
    end
    value = -Inf;
    v = [];
    e = [];
    for i = 1:numel(starts)
        [vi, ei, val] = qrobustness.kosut.trajectory_ascent(pc, d, starts{i});
        if val > value
            v = vi;
            e = ei;
            value = val;
        end
    end
end

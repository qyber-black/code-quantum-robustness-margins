% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [t, steps] = ray_crossing(value, x, target, steps)
%RAY_CROSSING Bisect t in (0, 1] for value(t x) < target, from value(x) < target.
%   [t, steps] = qrobustness.adversary.ray_crossing(value, x, target, steps)
%
%   Assumes value(0) >= target. Returns violating end t (t x below
%   target) after steps bisections (default 50).
%
%   Peer of python/src/qrobustness/adversary.py:ray_crossing.

    if nargin < 4; steps = 50; end
    lo = 0;
    t = 1;
    for i = 1:steps %#ok<FXUP>
        mid = 0.5 * (lo + t);
        if value(mid * x) < target
            t = mid;
        else
            lo = mid;
        end
    end
end

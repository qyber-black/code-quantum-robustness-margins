% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function lo = true_crossing(fn, ft, seed, varargin)
%TRUE_CROSSING Certified lower end of the true threshold crossing.
%   fn   - one-parameter fidelity handle
%   ft   - threshold
%   seed - point with fn >= ft (normally a certified margin); sets initial upper end
%   lo   - lower end of the final bracket where fn >= ft was evaluated:
%          a lower bound on the crossing, not an estimate
%
%   Name-value options:
%     'lo'      - start the lower end here, not at seed (default [])
%     'steps'   - bisection steps (default 40)
%     'rel_tol' - stop once (hi - lo)/hi < rel_tol (default [], no early stop)
%
%   Upper end grows tenfold from max(10 seed, 1e-6) until fn drops below
%   ft or it reaches 1e3; the bracket is then bisected.
%
%   Peer of scripts/_drivers.py:true_crossing (CROSSING_GROWTH,
%   CROSSING_FLOOR, CROSSING_CAP, CROSSING_STEPS).

    p = inputParser;
    addParameter(p, 'lo', []);
    addParameter(p, 'steps', 40);
    addParameter(p, 'rel_tol', []);
    parse(p, varargin{:});
    growth = 10;
    hi = max(growth * seed, 1e-6);
    lo = p.Results.lo;
    if isempty(lo); lo = seed; end
    while fn(hi) >= ft && hi < 1e3
        lo = hi;
        hi = growth * hi;
    end
    for it = 1:p.Results.steps
        mid = 0.5 * (lo + hi);
        if fn(mid) >= ft; lo = mid; else; hi = mid; end
        if ~isempty(p.Results.rel_tol) && (hi - lo) / hi < p.Results.rel_tol
            break
        end
    end
end

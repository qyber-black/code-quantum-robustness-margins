% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = integrated_preparation_radius(budget, gap, prep_spread, evolution_speed)
%INTEGRATED_PREPARATION_RADIUS Gapped-preparation radius from the integrated speed bound.
%   budget          - angle budget
%   gap             - spectral gap, > 0
%   prep_spread     - s = ||dH||_c of the preparation Hamiltonian derivative
%   evolution_speed - evolution speed C^st (default 0)
%   r               - largest r with
%                     (1/2) log(gap/(gap - 2 s r)) + C^st r <= budget;
%                     without evolution speed,
%                     gap (1 - exp(-2 budget)) / (2 s); otherwise the
%                     lower end of a bisection bracket
%
%   Peer of python/src/qrobustness/states.py:integrated_preparation_radius.

    if nargin < 4 || isempty(evolution_speed)
        evolution_speed = 0;
    end
    if ~(gap > 0)
        error('qrobustness:states:gap', 'The gap must be positive');
    end
    if budget <= 0
        r = 0;
        return
    end
    s = prep_spread;
    C = evolution_speed;
    if s < 0 || C < 0
        error('qrobustness:states:speed', 'Speeds must be non-negative');
    end
    if s == 0
        if C > 0
            r = budget / C;
        else
            r = Inf;
        end
        return
    end
    prep_only = -gap * expm1(-2 * budget) / (2 * s);
    if C == 0
        r = prep_only;
        return
    end
    lo = 0;
    hi = min(budget / C, prep_only);
    for i = 1:200
        mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi
            break
        end
        if 0.5 * log(gap / (gap - 2 * s * mid)) + C * mid <= budget
            lo = mid;
        else
            hi = mid;
        end
    end
    r = lo;
end

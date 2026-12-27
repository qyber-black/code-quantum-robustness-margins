% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function radius = quadratic_radius(a, b, budget)
%QUADRATIC_RADIUS Radius satisfying a*r + b*r^2 <= budget.
% Peer of qrobustness.lengthspace.quadratic_radius.
values = [a, b, budget];
if ~isreal(values) || numel(values) ~= 3 || any(~isfinite(values) | values < 0)
    error('Coefficients and budget must be finite and nonnegative.');
end
if b == 0
    if a == 0
        radius = Inf;
    else
        radius = budget / a;
    end
elseif budget == 0
    radius = 0;
else
    half = a / 2;
    root = hypot(half, sqrt(b) * sqrt(budget));
    if root == 0
        radius = sqrt(budget) / sqrt(b);
    else
        radius = (budget / (1 + half / root)) / root;
    end
end
end

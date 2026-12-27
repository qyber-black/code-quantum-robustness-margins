% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = chord_coefficients_radius(c, budget)
%CHORD_COEFFICIENTS_RADIUS Largest certified r: the larger of the path and chord radii.
%   c      - struct from qrobustness.lengthspace.chord_ray_coefficients
%   budget - angle budget at the centre
%
%   Peer of python/src/qrobustness/lengthspace.py:ChordCoefficients.radius.

    if budget <= 0
        r = 0;
        return
    end
    r = max(qrobustness.lengthspace.margin_from(budget, c.path), ...
            qrobustness.lengthspace.quadratic_radius(c.a, c.b, budget));
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function fn = worst_case_radius_fn(build_H_list, Hhat_lists, dt, mu0, d, FT, q)
%WORST_CASE_RADIUS_FN Worst-case safe radius on the ray mu0 + s d, recomputed at each centre.
%   build_H_list - handle mu -> cell of nominal interval Hamiltonians
%   Hhat_lists   - cell{p}{tau} of structures (unchanged along the ray)
%   dt           - interval length(s)
%   mu0, d       - ray origin and direction
%   FT           - threshold on the worst-case amplitude
%   q            - pieces per interval (default 8)
%   fn           - (F, s) -> radius for 'safe_radius_at_fn': larger of
%                  the path and sensitivity-aware radii of
%                  worst_case_ray_coefficients at budget
%                  arccos F_T - arccos F. Coefficients even in d, so
%                  both sides are covered. Use with a ray function
%                  returning worst_case_amplitude.
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_radius_fn.

    if nargin < 7 || isempty(q)
        q = 8;
    end
    mu0 = mu0(:);
    d = d(:);
    fn = @(F, s) radius(F, s, build_H_list, Hhat_lists, dt, mu0, d, FT, q);
end

function r = radius(F, s, build_H_list, Hhat_lists, dt, mu0, d, FT, q)
    budget = qrobustness.lengthspace.angle_budget(F, FT);
    if ~(budget > 0)
        r = 0;
        return
    end
    c = qrobustness.worstcase.worst_case_ray_coefficients(build_H_list(mu0 + s * d), ...
                                                          Hhat_lists, dt, d, q);
    r = qrobustness.lengthspace.chord_coefficients_radius(c, budget);
end

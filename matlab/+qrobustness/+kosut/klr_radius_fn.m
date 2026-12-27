% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function radius = klr_radius_fn(build_H_list, dH_list, dt, FT)
%KLR_RADIUS_FN KLR safe radius on a ray, recomputed at each centre.
%   radius = qrobustness.kosut.klr_radius_fn(build_H_list, dH_list, dt, FT)
%
%   At centre s with fidelity F (trace amplitude, or worst-case
%   amplitude for worst-case continuation), nominal Hamiltonians are
%   build_H_list(s) and structures are unchanged. The theorem bounds
%   fidelity relative to the achieved gate at s, so the radius is the
%   constant-class M^K there, with nominal error 1 - F absorbed
%   angularly, at the margin-maximising scalar shift (shifted_rates).
%   M^K certifies |delta| <= M^K on both sides of the centre. Returns
%   radius(F, s) for safe_radius_at_fn.
%
%   Peer of python/src/qrobustness/kosut.py:klr_radius_fn.

    radius = @(F, s) klr_radius(build_H_list, dH_list, dt, FT, F, s);
end

function r = klr_radius(build_H_list, dH_list, dt, FT, F, s)
%KLR_RADIUS Constant-class M^K at centre s with fidelity F.
    if ~(F > FT)
        r = 0;
        return
    end
    eps0 = max(0, 1 - F);
    out = qrobustness.kosut.shifted_rates(build_H_list(s), dH_list, dt, FT, eps0, ...
        'angular', [], [], {'constant'});
    r = qrobustness.kosut.margin(out.constant, FT, eps0);
end

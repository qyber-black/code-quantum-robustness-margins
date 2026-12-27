% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function m = systematic_margin_value(model, d, budget, tau, dt)
%SYSTEMATIC_MARGIN_VALUE M^B (systematic) of a kosut shift model at shift d.
%   m = qrobustness.berberich.systematic_margin_value(model, d, budget, tau, dt)
%
%   budget is arccos F_T - theta_0; no Magnus check (selection only).
%
%   Peer of python/src/qrobustness/berberich.py:systematic_margin_value.

    if budget <= 0
        m = 0;
        return
    end
    s_T = sin(budget);
    w = max(model.hi - d, d - model.lo);
    a = tau * (tau - 1) / 2 * (dt * max(w))^2 + dt^2 * sum(w.^2) / 2;
    b = tau * dt * max(model.avg_hi - d, d - model.avg_lo);
    if a <= 0 && b <= 0
        m = Inf;
        return
    end
    m = 2 * s_T / (b + sqrt(b * b + 4 * a * s_T));
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function m = margin_value(T, w_unc, w_avg, w_dev, y)
%MARGIN_VALUE M^K from the rates and the threshold T*Omega_bnd y.
%   m = qrobustness.kosut.margin_value(T, w_unc, w_avg, w_dev, y)
%
%   Positive root of T^2 w_unc w_dev m^2 + 4 T w_avg m = y^2,
%   rationalised. 0 when y <= 0. Inf when the structure is absent.
%
%   Peer of python/src/qrobustness/kosut.py:_margin_value.

    if y <= 0
        m = 0;
        return
    end
    a = T^2 * w_unc * w_dev;
    b = 4 * T * w_avg;
    y2 = y * y;
    if a <= 0 && b <= 0
        m = Inf;
        return
    end
    m = 2 * y2 / (b + sqrt(b * b + 4 * a * y2));
end

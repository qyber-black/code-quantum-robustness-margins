% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [d, m] = choose_shift(model, y, uncertainty, extra)
%CHOOSE_SHIFT The constant shift maximising the margin of a shift model.
%   [d, m] = qrobustness.kosut.choose_shift(model, y, uncertainty, extra)
%
%   0 and extra are always candidates, so the result is never worse.
%   Searched on [min(lo, avg_lo), max(hi, avg_hi)].
%
%   Peer of python/src/qrobustness/kosut.py:choose_shift.

    if nargin < 4; extra = []; end
    lo = min(min(model.lo), model.avg_lo);
    hi = max(max(model.hi), model.avg_hi);
    f = @(x) qrobustness.kosut.shift_model_margin(model, x, y, uncertainty);
    [d, m] = qrobustness.kosut.maximise_scalar(f, lo, hi, [0, extra(:).']);
end

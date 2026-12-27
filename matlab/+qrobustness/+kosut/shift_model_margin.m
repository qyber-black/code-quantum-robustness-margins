% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [m, w_unc, w_avg, w_traj] = shift_model_margin(model, d, y, uncertainty)
%SHIFT_MODEL_MARGIN M^K (or M^K_tv) of a shift model at the constant shift d.
%   [m, w_unc, w_avg, w_traj] = qrobustness.kosut.shift_model_margin(model,
%           d, y, uncertainty)
%
%   y is T*Omega_bnd (threshold_time_bandwidth); uncertainty 'constant'
%   (default) or 'trajectory'. w_traj is the smallest of the triangle,
%   Gram and dual bounds at d.
%
%   Peer of python/src/qrobustness/kosut.py:ShiftModel.margin.

    if nargin < 4 || isempty(uncertainty); uncertainty = 'constant'; end
    norms = max(model.hi - d, d - model.lo);
    w_unc = max(norms);
    w_avg = max(model.avg_hi - d, d - model.avg_lo);
    w_traj = mean(norms);
    if ~isempty(model.gram)
        w_traj = min(w_traj, model.gram(d));
    end
    if ~isempty(model.dual)
        w_traj = min(w_traj, model.dual(d));
    end
    switch lower(char(uncertainty))
        case 'constant'
            m = margin_value(model.T, w_unc, w_avg, model.w_dev, y);
        case 'trajectory'
            m = margin_value(model.T, w_unc, w_traj, w_unc + w_traj, y);
        otherwise
            error('qrobustness:kosut:selectRates', ...
                'uncertainty must be ''constant'' or ''trajectory''');
    end
end

function m = margin_value(T, w_unc, w_avg, w_dev, y)
%MARGIN_VALUE M^K from the rates and threshold T*Omega_bnd y.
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

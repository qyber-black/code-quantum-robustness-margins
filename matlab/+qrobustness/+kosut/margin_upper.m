% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function m = margin_upper(rates, FT, nominal_error, absorption)
%MARGIN_UPPER Upper end of M^K_tv at the shift of the rates.
%   m = qrobustness.kosut.margin_upper(rates, FT, nominal_error, absorption)
%
%   Smaller of: the radius from w_unc, w_avg_traj_lo, w_dev_traj_lo
%   (lower bounds on one sign pattern's measures) and the constant-class
%   margin (delta = 1; sampled w_dev, a lower bound). Needs
%   uncertainty_rates(..., traj_lower = true).
%
%   Peer of python/src/qrobustness/kosut.py:margin_upper.

    if nargin < 3 || isempty(nominal_error); nominal_error = 0; end
    if nargin < 4 || isempty(absorption);    absorption = 'angular'; end
    if ~(isfield(rates, 'w_avg_traj_lo') && isfinite(rates.w_avg_traj_lo) ...
            && isfinite(rates.w_dev_traj_lo))
        error('qrobustness:kosut:TrajLower', ...
            'trajectory lower bounds unavailable; use traj_lower = true');
    end
    y = qrobustness.kosut.threshold_time_bandwidth(FT, nominal_error, absorption);
    m = qrobustness.kosut.margin_value(rates.T, rates.w_unc, rates.w_avg_traj_lo, ...
        rates.w_dev_traj_lo, y);
    m = min(m, qrobustness.kosut.margin(rates, FT, nominal_error, absorption, 'constant'));
end

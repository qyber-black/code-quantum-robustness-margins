% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function m = trajectory_point(model, d, y)
%TRAJECTORY_POINT Upper bound on the trajectory radius m*(d) at one shift.
%   m = qrobustness.kosut.trajectory_point(model, d, y)
%
%   Smallest radius over model candidates (trajectory_upper_model) with
%   w_unc(d) = max_k max(hi_k - d, d - lo_k) and trajectory_measures
%   lower bounds. y is T*Omega_bnd.
%
%   Peer of python/src/qrobustness/kosut.py:TrajectoryUpperModel.point.

    wu = max(max(model.hi - d, d - model.lo));
    m = Inf;
    for i = 1:numel(model.candidates)
        [om, dev] = qrobustness.kosut.trajectory_measures(model, model.candidates{i}, d);
        m = min(m, qrobustness.kosut.margin_value(model.T, wu, om, dev, y));
    end
end

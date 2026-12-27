% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function m = worst_case_fs_margin(Hhat_list, dt, F0, FT)
%WORST_CASE_FS_MARGIN Worst-case radius (arccos F_T - arccos F0)/sum_k dt_k ||Hhat^(k)||_c.
%   Hhat_list - cell{tau} of interval structures
%   dt        - interval length, scalar or one per interval
%   F0        - nominal worst-case amplitude, FT < F0 <= 1
%   FT        - threshold on the worst-case amplitude, 0 < FT <= 1
%   m         - r, speed, theta_0, theta_T, F0; every measurable
%               trajectory with ||delta||_inf <= r keeps F_wc >= F_T
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_fs_margin.

    if ~(FT > 0 && FT <= 1) || ~(F0 > 0 && F0 <= 1)
        error('qrobustness:worstcase:Range', 'Require 0 < FT, F0 <= 1.');
    end
    if ~(F0 > FT)
        error('qrobustness:worstcase:Surplus', 'Require F0 > FT.');
    end
    g = qrobustness.worstcase.worst_case_gauge({Hhat_list}, dt);
    speed = qrobustness.worstcase.worst_case_gauge_separable(g, 1);
    theta_T = acos(FT);
    theta_0 = acos(min(F0, 1));
    m = struct('r', qrobustness.lengthspace.margin_from(theta_T - theta_0, speed), ...
               'speed', speed, 'theta_0', theta_0, 'theta_T', theta_T, 'F0', F0);
end

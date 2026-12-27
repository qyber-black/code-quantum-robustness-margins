% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function result = worst_case_open_margin(error_fn, L, eT, varargin)
%WORST_CASE_OPEN_MARGIN Certified margin of a scalar parameter on the half diamond distance.
%   error_fn - handle parameter -> upper bound on e, e.g. from
%              worst_case_channel_error
%   L        - Lipschitz constant of e, e.g. qrobustness.lindblad.rate_lipschitz
%              or the diamond gauge of a unit displacement
%   eT       - threshold e_T, e.g. sqrt(1 - F_T^2), 0 <= eT <= 1
%   result   - as qrobustness.iterative_margin on 1 - error_fn with threshold
%              1 - e_T, so each safe radius is (e_T - e)/L
%
%   Options pass to iterative_margin. 'omega' defaults to [0, Inf].
%   error_fn > e_T is an uncertified violation, so the bracket's upper
%   end is not a witness.
%
%   Deprecated: e_T = sqrt(1 - F_T^2) differs from F_wcch >= F_T^2. Use
%   iterative_margin with worst_case_channel_radius_fn.
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_open_margin.

    warning('qrobustness:worstcase:Deprecated', ...
            'worst_case_open_margin is deprecated; use worst_case_channel_radius_fn.');
    if ~(eT >= 0 && eT <= 1)
        error('qrobustness:worstcase:Threshold', 'eT must satisfy 0 <= eT <= 1.');
    end
    if ~any(strcmpi(varargin(1:2:end), 'omega'))
        varargin = [{'omega', [0, Inf]}, varargin];
    end
    result = qrobustness.iterative_margin(@(mu) 1 - error_fn(mu), L, 1 - eT, varargin{:});
end

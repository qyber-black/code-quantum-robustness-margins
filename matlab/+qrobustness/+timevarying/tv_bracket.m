% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function br = tv_bracket(varargin)
%TV_BRACKET Alias for qrobustness.timevarying.adversarial_upper_bound.
%   br = qrobustness.timevarying.tv_bracket(H_list, Hhat_list, dt, Uf, FT,
%       r0, m_hi, ...)
%
%   Peer of python/src/qrobustness/timevarying.py:tv_bracket.

    br = qrobustness.timevarying.adversarial_upper_bound(varargin{:});
end

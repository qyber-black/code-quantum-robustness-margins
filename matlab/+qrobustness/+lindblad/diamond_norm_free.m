% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = diamond_norm_free(S, varargin)
%DIAMOND_NORM_FREE Verified solver-free diamond-norm upper bound (the Python name).
%   r = qrobustness.lindblad.diamond_norm_free(S, ...)
%
%   Same as diamond_norm, under the Python name. Options ('iters',
%   'degtol') are passed on.
%
%   Peer of python/src/qrobustness/lindblad.py:diamond_norm_free.

    r = qrobustness.lindblad.diamond_norm(S, varargin{:});
end

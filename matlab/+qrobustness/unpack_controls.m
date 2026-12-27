% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [u1, u2] = unpack_controls(x, tau)
%UNPACK_CONTROLS Split a packed control vector into the two amplitude arrays.
%   [u1, u2] = qrobustness.unpack_controls(x, tau)
%
%   x      - 2 tau packed vector from qrobustness.pack_controls
%   tau    - number of intervals
%   u1, u2 - 1 x tau control amplitudes per interval
%
%   Peer of python/src/qrobustness/optimize.py:unpack_controls.

    u = reshape(double(x(:)), 2, tau);
    u1 = u(1, :);
    u2 = u(2, :);
end

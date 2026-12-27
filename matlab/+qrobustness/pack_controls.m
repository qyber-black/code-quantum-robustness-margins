% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function x = pack_controls(u1, u2)
%PACK_CONTROLS Interleave two control arrays into one vector (u1_1, u2_1, u1_2, u2_2, ...).
%   x = qrobustness.pack_controls(u1, u2)
%
%   u1, u2 - control amplitudes per interval (tau each)
%   x      - 2 tau x 1 packed vector, column-major as in the controller
%            CSV files
%
%   Peer of python/src/qrobustness/optimize.py:pack_controls.

    if numel(u1) ~= numel(u2)
        error('qrobustness:pack_controls:Length', 'u1 and u2 must have equal length');
    end
    u = [double(u1(:)).'; double(u2(:)).'];
    x = u(:);
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [pc, v, e, value] = trajectory_refined(H_list, S_list, dt, d, pieces, pieces_max, phase)
%TRAJECTORY_REFINED Trajectory ascent at the shift d on the data-determined pieces.
%   [pc, v, e, value] = qrobustness.kosut.trajectory_refined(H_list, S_list,
%           dt, d, pieces, pieces_max, phase)
%
%   Best start on pieces (default 16) per interval, then one ascent
%   from its v on trajectory_piece_count pieces (pieces_max 256,
%   phase 0.125) if more.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_refined.

    if nargin < 5 || isempty(pieces);     pieces = 16; end
    if nargin < 6 || isempty(pieces_max); pieces_max = 256; end
    if nargin < 7 || isempty(phase);      phase = 0.125; end
    pc = qrobustness.kosut.trajectory_pieces(H_list, S_list, dt, pieces);
    [v, e, value] = qrobustness.kosut.trajectory_best(pc, d);
    q = qrobustness.kosut.trajectory_piece_count(H_list, dt, pieces, pieces_max, phase);
    if q ~= pc.q
        pc = qrobustness.kosut.trajectory_pieces(H_list, S_list, dt, q);
        [v, e, value] = qrobustness.kosut.trajectory_ascent(pc, d, v);
    end
end

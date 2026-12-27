% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function q = trajectory_piece_count(H_list, dt, pieces, pieces_max, phase)
%TRAJECTORY_PIECE_COUNT Pieces per interval of the trajectory lower bounds.
%   q = qrobustness.kosut.trajectory_piece_count(H_list, dt, pieces,
%       pieces_max, phase)
%
%   pieces (default 16) doubled until every piece advances the largest
%   Bohr phase max_k (lam_max - lam_min)(H_k) h by at most phase
%   (default 0.125) radians, or pieces_max (default 256). Data-fixed,
%   hence the same in every engine.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_piece_count.

    if nargin < 3 || isempty(pieces);     pieces = 16; end
    if nargin < 4 || isempty(pieces_max); pieces_max = 256; end
    if nargin < 5 || isempty(phase);      phase = 0.125; end
    w = 0;
    for k = 1:numel(H_list)
        ev = real(eig((H_list{k} + H_list{k}') / 2));
        w = max(w, max(ev) - min(ev));
    end
    w = w * dt;
    q = pieces;
    while q < pieces_max && w / q > phase
        q = 2 * q;
    end
end

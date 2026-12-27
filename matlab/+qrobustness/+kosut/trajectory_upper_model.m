% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [model, sup, v, value] = trajectory_upper_model(H_list, S_list, dt, d, y, family, pieces, pieces_max, phase)
%TRAJECTORY_UPPER_MODEL Upper bounds on the trajectory radius of one shift family.
%   [model, sup, v, value] = qrobustness.kosut.trajectory_upper_model(H_list,
%           S_list, dt, d, y, family, pieces, pieces_max, phase)
%
%   Pieces and first ascent at d (trajectory_refined). Candidates 'one'
%   and 'sign' at d. While trajectory_sup's maximising shift lies more
%   than 1e-3 of the domain from every d_ref (at most 3 rounds), add a
%   'sign' candidate of the best ascent there, started from every
%   'sign' v and the extreme eigenvectors of <A>. Fields: T, h, lo, hi,
%   candidates (cell), family, q. value is the ascent's averaged
%   measure bound at d.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_upper_model.

    if nargin < 6 || isempty(family);     family = ''; end
    if nargin < 7 || isempty(pieces);     pieces = 16; end
    if nargin < 8 || isempty(pieces_max); pieces_max = 256; end
    if nargin < 9 || isempty(phase);      phase = 0.125; end
    [pc, v, ~, value] = qrobustness.kosut.trajectory_refined(H_list, S_list, dt, d, ...
        pieces, pieces_max, phase);
    model = struct('T', pc.T, 'h', pc.h, 'lo', pc.lo, 'hi', pc.hi, 'family', family, 'q', pc.q);
    model.candidates = {qrobustness.kosut.trajectory_candidate(pc, 'one', d), ...
        qrobustness.kosut.trajectory_candidate(pc, 'sign', d, v)};
    sup = qrobustness.kosut.trajectory_sup(model, y);
    width = max(pc.hi) - min(pc.lo);
    for round = 1:3
        near = Inf;
        starts = {};
        for i = 1:numel(model.candidates)
            c = model.candidates{i};
            near = min(near, abs(sup.d_best - c.d_ref));
            if strcmp(c.rule, 'sign')
                starts{end + 1} = c.vectors(1, :).'; %#ok<AGROW>
            end
        end
        if near <= 1e-3 * width
            break
        end
        one = model.candidates{1};
        starts = [starts, {one.vectors(1, :).', one.vectors(2, :).'}]; %#ok<AGROW>
        v2 = qrobustness.kosut.trajectory_best(pc, sup.d_best, starts);
        model.candidates{end + 1} = qrobustness.kosut.trajectory_candidate(pc, 'sign', ...
            sup.d_best, v2);
        sup = qrobustness.kosut.trajectory_sup(model, y);
    end
end

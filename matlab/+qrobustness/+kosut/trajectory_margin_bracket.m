% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function b = trajectory_margin_bracket(H_list, dH_list, dt, FT, nominal_error, absorption, gram_pieces, dual_grid, ...
                                       pieces, pieces_max, phase)
%TRAJECTORY_MARGIN_BRACKET The bracket [lo, hi] of the KLR trajectory radius M^K_tv.
%   b = qrobustness.kosut.trajectory_margin_bracket(H_list, dH_list, dt, FT,
%       nominal_error, absorption, gram_pieces, dual_grid, pieces,
%       pieces_max, phase)
%
%   b.lo is the shifted_rates trajectory margin (same family, shift and
%   value; sampled w_dev unused). b.hi is an upper bound on the radius
%   certified with the exact measures, for every constant shift of
%   either family. Covers 'const' and 'mid' only; a time- or
%   trajectory-dependent shift is outside. Fields as trajectory_margin_brackets.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_margin_bracket.

    if nargin < 5; nominal_error = []; end
    if nargin < 6; absorption = []; end
    if nargin < 7; gram_pieces = []; end
    if nargin < 8; dual_grid = []; end
    if nargin < 9; pieces = []; end
    if nargin < 10; pieces_max = []; end
    if nargin < 11; phase = []; end
    if isempty(nominal_error); nominal_error = 0; end
    out = qrobustness.kosut.trajectory_margin_brackets(H_list, dH_list, dt, FT, ...
        nominal_error, absorption, gram_pieces, dual_grid, pieces, pieces_max, phase);
    b = out{1};
end

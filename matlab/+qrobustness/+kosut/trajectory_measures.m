% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [om, dev] = trajectory_measures(model, cand, d, e)
%TRAJECTORY_MEASURES Lower bounds on Omega_avg and Omega_avg^dev of one sign pattern.
%   [om, dev] = qrobustness.kosut.trajectory_measures(model, cand, d, e)
%
%   At shift d with signs e (default the candidate rule),
%   c_w = T^-1 (sum_P e_P G_wP - d h sum_P e_P) per vector w.
%   om = max |c_w| lower-bounds ||X_e(d)||.
%   dev = max_w (max(amax_w - d, d - amin_w) + |c_w|) lower-bounds
%   Omega_avg^dev of e with a thin flipped piece. model needs T and h
%   (trajectory_upper_model).
%
%   Peer of python/src/qrobustness/kosut.py:TrajectoryUpperModel.measures.

    if nargin < 4 || isempty(e)
        e = trajectory_signs(cand, d);
    end
    c = (cand.G * e - d * model.h * sum(e)) / model.T;
    om = max(abs(c));
    dev = max(max(cand.amax - d, d - cand.amin) + abs(c));
end

function e = trajectory_signs(cand, d)
%TRAJECTORY_SIGNS Candidate-rule signs at shift d.
    if strcmp(cand.rule, 'one')
        e = ones(size(cand.G, 2), 1);
    else
        e = 2 * double(cand.ratio >= d - cand.tol) - 1;
    end
end

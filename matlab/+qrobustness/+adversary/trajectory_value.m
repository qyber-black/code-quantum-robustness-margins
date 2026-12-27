% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [F, psi] = trajectory_value(H_list, S_list, delta, dt, Uf, kind)
%TRAJECTORY_VALUE Fidelity of the waveform delta (intervals H_k + delta_k S_k).
%   [F, psi] = qrobustness.adversary.trajectory_value(H_list, S_list, delta, dt, Uf, kind)
%
%   kind - 'avg' (default): trace amplitude |Tr(Uf' U)|/N, psi = [];
%          'wc': worst-case value at the arc state and that state
%          (qrobustness.adversary.arc_state)
%
%   Peer of python/src/qrobustness/adversary.py:trajectory_value.

    if nargin < 6; kind = 'avg'; end
    check_kind(kind);
    [~, ~, ~, Pref] = qrobustness.adversary.segments(H_list, S_list, delta, dt);
    W = Uf' * Pref{end};
    if strcmp(kind, 'avg')
        F = abs(trace(W)) / size(W, 1);
        psi = [];
    else
        [F, psi] = qrobustness.adversary.arc_state(W);
    end
end

function check_kind(kind)
    if ~any(strcmp(kind, {'avg', 'wc'}))
        error('qrobustness:adversary:Case', 'case must be ''avg'' or ''wc''.');
    end
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function tf = safe_union_contains(U, mu)
%SAFE_UNION_CONTAINS True if mu lies in any member polytope of the union.
%   tf = qrobustness.multiparam.safe_union_contains(U, mu)
%
%   Peer of python/src/qrobustness/multiparam.py:SafeUnion.contains.

    tf = false;
    for i = 1:numel(U.polytopes)
        if qrobustness.multiparam.polytope_contains(U.polytopes{i}, mu)
            tf = true;
            return
        end
    end
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function U = safe_union_add(U, centre, F, FT, note)
%SAFE_UNION_ADD Add the polytope about a safe centre with fidelity F.
%   U = qrobustness.multiparam.safe_union_add(U, centre, F, FT, note)
%
%   Returns the union with qrobustness.multiparam.safe_polytope(centre,
%   U.L, F, FT) and the note (default '') appended.
%
%   Peer of python/src/qrobustness/multiparam.py:SafeUnion.add.

    if nargin < 5 || isempty(note); note = ''; end
    U.polytopes{end + 1} = qrobustness.multiparam.safe_polytope(centre, U.L, F, FT);
    U.provenance{end + 1} = note;
end

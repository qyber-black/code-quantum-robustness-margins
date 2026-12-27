% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function U = safe_union(L)
%SAFE_UNION Empty union of certified safe polytopes sharing the constants L.
%   U = qrobustness.multiparam.safe_union(L)
%
%   Python SafeUnion fields: L (constants L_j), polytopes (safe_polytope
%   structs), provenance (one note per polytope). Add with
%   safe_union_add; test with safe_union_contains.
%
%   Peer of python/src/qrobustness/multiparam.py:SafeUnion.

    U = struct('L', double(L(:)), 'polytopes', {{}}, 'provenance', {{}});
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function ok = choi_roundtrip_exact(S)
%CHOI_ROUNDTRIP_EXACT True if superop_from_choi(choi_matrix(S)) equals S bit for bit.
%   ok = qrobustness.lindblad.choi_roundtrip_exact(S)
%
%   Peer of python/src/qrobustness/lindblad.py:choi_roundtrip_exact.

    N = round(sqrt(size(S, 1)));
    back = qrobustness.lindblad.superop_from_choi(qrobustness.lindblad.choi_matrix(S), N);
    ok = isequal(size(S), size(back)) && all(S(:) == back(:));
end

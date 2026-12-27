% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function out = traceless_part(op)
%TRACELESS_PART Hbar = H - Tr(H) I/N: drop the identity string.
%
%   Peer of python/src/qrobustness/paulisum.py:traceless_part.

    keep = ~cellfun(@(s) all(s == 'I'), op.labels);
    out = struct('labels', {op.labels(keep)}, 'coeffs', op.coeffs(keep));
end

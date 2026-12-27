% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function out = scaled(op, c)
%SCALED c times a Pauli sum (the empty sum when c == 0).
%
%   Peer of python/src/qrobustness/paulisum.py:scaled.

    if ~isfinite(c)
        error('qrobustness:paulisum:Coefficient', 'the scale must be finite.');
    end
    v = c * op.coeffs;
    keep = v ~= 0;
    out = struct('labels', {op.labels(keep)}, 'coeffs', v(keep));
end

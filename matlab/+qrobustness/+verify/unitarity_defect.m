% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function d = unitarity_defect(U)
%UNITARITY_DEFECT Spectral norm ||U' U - I||_2 of a computed propagator.
%   U - N-by-N matrix
%
%   Peer of python/src/qrobustness/verify.py:unitarity_defect.

    d = norm(U' * U - eye(size(U, 1)), 2);
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function R = restrict_to_sector(A, basis)
%RESTRICT_TO_SECTOR Restriction W' A W of a Hermitian matrix to an invariant subspace.
%   A     - Hermitian matrix
%   basis - orthonormal W of an A-invariant subspace (e.g. symmetry_sector)
%   R     - W' A W, Hermitian. Errors when ||A W - W (W' A W)||_F exceeds
%           1e-9 max(1, ||A||_F)
%
%   Peer of python/src/qrobustness/states.py:restrict_to_sector.

    R = basis' * A * basis;
    if norm(A * basis - basis * R, 'fro') > 1e-9 * max(1, norm(A, 'fro'))
        error('qrobustness:states:invariant', 'The operator does not leave the sector invariant');
    end
    R = (R + R') / 2;
end

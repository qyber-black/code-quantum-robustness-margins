% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function c = spectral_centre(A)
%SPECTRAL_CENTRE Centre (lambda_max + lambda_min)/2 of the Hermitian part of A.
%   c = qrobustness.kosut.spectral_centre(A)
%
%   A centre within four ulps of the largest |eigenvalue| is returned
%   as 0, so a symmetric spectrum (Pauli control) is left unchanged.
%   Any real centre gives a valid centred bound; this one minimises
%   ||A - c I||_2.
%
%   Peer of python/src/qrobustness/kosut.py:spectral_centre.

    lam = real(eig((A + A') / 2));
    c = 0.5 * (max(lam) + min(lam));
    if abs(c) <= 4 * eps * max(abs(lam))
        c = 0;
    end
end

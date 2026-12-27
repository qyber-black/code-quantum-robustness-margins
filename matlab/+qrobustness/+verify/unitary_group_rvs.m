% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [U, g] = unitary_group_rvs(g, N)
%UNITARY_GROUP_RVS Haar-random N-by-N unitary, as scipy.stats.unitary_group.rvs(N, random_state=rng).
%   g - generator from qrobustness.nprandom.default_rng
%   N - dimension
%   U - unitary; g - the advanced generator
%
%   z = (A + 1i B)/sqrt(2), A, B standard normal (NumPy C order); z = QR;
%   each column of Q times the phase of the matching diagonal of R.
%   Normalised factor unique, so agrees with SciPy to rounding.
%
%   Peer of scipy.stats.unitary_group.rvs.

    [a, g] = qrobustness.nprandom.standard_normal(g, N * N);
    [b, g] = qrobustness.nprandom.standard_normal(g, N * N);
    z = 1 / sqrt(2) * (reshape(a, N, N).' + 1i * reshape(b, N, N).');
    [q, r] = qr(z);
    d = diag(r).';
    U = q .* (d ./ abs(d));
end

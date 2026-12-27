% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function v = choi_speed(op)
%CHOI_SPEED Choi speed ||Hbar||_F/sqrt(N) = sqrt(sum over non-identity labels of c_a^2).
%
%   Peer of python/src/qrobustness/paulisum.py:choi_speed.

    bar = qrobustness.paulisum.traceless_part(op);
    if isempty(bar.coeffs)
        v = 0;
    else
        v = norm(bar.coeffs);
    end
end

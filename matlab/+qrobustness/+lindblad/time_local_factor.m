% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function a = time_local_factor(Gamma)
%TIME_LOCAL_FACTOR Amplification exp(2 Gamma) of the time-local certificate for signed rates.
%   Gamma - uniform bound on the integrated negativity
%
%   Multiplies a static, trajectory or separable diamond gauge, or the
%   input-specific gauge using the perturbed generator's negativity.
%
%   Peer of python/src/qrobustness/lindblad.py:time_local_factor.

    if ~(isfinite(Gamma) && Gamma >= 0)
        error('qrobustness:lindblad:Gamma', 'Gamma must be finite and nonnegative.');
    end
    a = exp(2 * Gamma);
    if ~isfinite(a)
        error('qrobustness:lindblad:Gamma', 'Time-local amplification is not representable.');
    end
end

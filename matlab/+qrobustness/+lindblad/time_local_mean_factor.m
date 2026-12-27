% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function a = time_local_mean_factor(Gamma0, Gamma_delta)
%TIME_LOCAL_MEAN_FACTOR Logarithmic-mean amplification of the time-local certificate.
%   Gamma0, Gamma_delta - integrated negativities of the nominal and
%                         perturbed generators
%   a                   - (exp(2 Gamma_delta) - exp(2 Gamma0)) /
%                         (2 (Gamma_delta - Gamma0)), or exp(2 Gamma0)
%                         when equal. At most exp(2 max(Gamma0, Gamma_delta))
%
%   Peer of python/src/qrobustness/lindblad.py:time_local_mean_factor.

    if ~(isfinite(Gamma0) && isfinite(Gamma_delta) && Gamma0 >= 0 && Gamma_delta >= 0)
        error('qrobustness:lindblad:Gamma', ...
              'Gamma0 and Gamma_delta must be finite and nonnegative.');
    end
    d = Gamma_delta - Gamma0;
    if d == 0
        a = exp(2 * Gamma0);
    else
        a = exp(2 * Gamma0) * expm1(2 * d) / (2 * d);
    end
end

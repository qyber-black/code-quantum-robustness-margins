% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [gamma_z, gamma_minus] = rates_from_times(T1, T2)
%RATES_FROM_TIMES Rates (gamma_z, gamma_-) from T_1, T_2; inverts coherence_time.
%   [gamma_z, gamma_minus] = qrobustness.lindblad.rates_from_times(T1, T2)
%
%   gamma_z = 1/(2 T_2) - 1/(4 T_1), gamma_- = 1/T_1, for T_2 <= 2 T_1.
%   Infinite times give zero rates. A budget on both rates is a joint
%   constraint.
%
%   T1, T2 - positive times (may be Inf)
%
%   Peer of python/src/qrobustness/lindblad.py:rates_from_times.

    t1 = double(T1);
    t2 = double(T2);
    if t1 <= 0 || t2 <= 0
        error('qrobustness:lindblad:Times', 'T1 and T2 must be positive');
    end
    if t2 > 2 * t1 * (1 + 1e-12)
        error('qrobustness:lindblad:Times', 'unphysical pair: require T2 <= 2 T1');
    end
    if isinf(t1)
        gamma_minus = 0;
    else
        gamma_minus = 1 / t1;
    end
    if isinf(t2)
        gz = 0;
    else
        gz = 0.5 / t2;
    end
    gamma_z = max(gz - 0.25 * gamma_minus, 0);
end

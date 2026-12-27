% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function value = circuit_angle(comm, spread, form)
%CIRCUIT_ANGLE The quantity a certificate form compares with its budget.
%   value = qrobustness.berberich.circuit_angle(C, s, form)
%
%   'trace' (default): X = C + s, certified when X <= sin(beta).
%   'spectral': s + 2 asin(C/2) (Inf for C > 2), certified when it is at
%   most beta.
%
%   Peer of python/src/qrobustness/berberich.py:circuit_angle.

    if nargin < 3 || isempty(form); form = 'trace'; end
    switch form
        case 'trace'
            value = comm + spread;
        case 'spectral'
            if comm <= 2
                value = spread + 2 * asin(comm / 2);
            else
                value = Inf;
            end
        otherwise
            error('qrobustness:berberich:form', 'Unknown form=%s.', form);
    end
end

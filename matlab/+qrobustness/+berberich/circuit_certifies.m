% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function ok = circuit_certifies(comm, spread, budget, form)
%CIRCUIT_CERTIFIES Whether (C, s) certifies the angle budget (0 < beta <= pi/2).
%   ok = qrobustness.berberich.circuit_certifies(C, s, budget, form)
%
%   Peer of python/src/qrobustness/berberich.py:circuit_certifies.

    if ~(budget > 0 && budget <= pi / 2)
        ok = false;
        return
    end
    value = qrobustness.berberich.circuit_angle(comm, spread, form);
    if strcmp(form, 'trace')
        ok = value <= sin(budget);
    else
        ok = value <= budget;
    end
end

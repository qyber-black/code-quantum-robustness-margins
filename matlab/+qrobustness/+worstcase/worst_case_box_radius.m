% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = worst_case_box_radius(box, budget)
%WORST_CASE_BOX_RADIUS Largest certified factor r for the scaled box r m.
%   box    - struct from qrobustness.worstcase.worst_case_box
%   budget - worst-case angle budget arccos F_T - arccos F_wc(U_0)
%
%   Peer of python/src/qrobustness/worstcase.py:WorstCaseBox.radius.

    if budget <= 0
        r = 0;
        return
    end
    r = qrobustness.lengthspace.margin_from(budget, box.path);
    if isfinite(box.B)
        r = max(r, qrobustness.lengthspace.quadratic_radius(box.A, box.B, budget));
    end
end

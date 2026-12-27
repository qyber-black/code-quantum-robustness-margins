% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function theta = chord_box_bound(box)
%CHORD_BOX_BOUND Upper bound min(path, A + B) on the Choi angle over the box.
%   box - struct from qrobustness.timevarying.chord_box
%
%   Peer of python/src/qrobustness/timevarying.py:ChordBox.bound.

    theta = min(box.path, box.A + box.B);
end

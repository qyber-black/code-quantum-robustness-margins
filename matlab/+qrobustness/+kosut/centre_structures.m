% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function out = centre_structures(dH_list)
%CENTRE_STRUCTURES Centred structures Hhat^(k) - c_k I.
%   out = qrobustness.kosut.centre_structures(dH_list)
%
%   c_k from spectral_centre. A scalar interval shift is a global phase,
%   so the time-bandwidth and circuit bounds apply to the centred
%   structures.
%
%   Peer of python/src/qrobustness/kosut.py:centre_structures.

    out = dH_list;
    for k = 1:numel(dH_list)
        c = qrobustness.kosut.spectral_centre(dH_list{k});
        if c ~= 0
            out{k} = dH_list{k} - c * eye(size(dH_list{k}, 1));
        end
    end
end

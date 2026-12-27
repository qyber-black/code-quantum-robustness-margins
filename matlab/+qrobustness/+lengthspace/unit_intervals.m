% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [H_list, Hhat_lists] = unit_intervals(H_list, Hhat_lists, dt, widths)
%UNIT_INTERVALS Use each interval's fractional time as integration variable.
%   Scales each H^(k) and structure by duration dt_k, and structures by
%   optional box widths. Checks that no entry overflows or underflows.
%
%   Peer of python/src/qrobustness/lengthspace.py:_unit_intervals.

    tau = numel(H_list);
    if tau == 0 || isempty(Hhat_lists) || any(cellfun(@numel, Hhat_lists) ~= tau)
        error('qrobustness:chord:Structures', 'Require structures on every nominal interval.');
    end
    if ~(isscalar(dt) || numel(dt) == tau) || ~isreal(dt) || any(~isfinite(dt(:)) | dt(:) < 0)
        error('qrobustness:chord:Durations', 'Supply finite nonnegative interval durations.');
    end
    dts = dt(:).' .* ones(1, tau);
    if nargin < 4
        widths = ones(1, numel(Hhat_lists));
    end
    for k = 1:tau
        H_list{k} = scaled(dts(k), H_list{k});
        for j = 1:numel(Hhat_lists)
            Hhat_lists{j}{k} = scaled(widths(j), scaled(dts(k), Hhat_lists{j}{k}));
        end
    end
end

function step = scaled(h, H)
    step = h * H;
    if any(~isfinite(step(:))) || (h > 0 && any(step(:) == 0 & H(:) ~= 0))
        error('qrobustness:chord:Scale', 'Scaled Hamiltonian is not representable.');
    end
end

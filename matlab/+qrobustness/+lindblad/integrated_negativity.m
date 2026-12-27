% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function Gamma = integrated_negativity(rates, dt, jump_norms)
%INTEGRATED_NEGATIVITY Integrated negativity Gamma = sum_l int (-gamma_l(t))_+ dt.
%   rates - L x tau signed rates of the fixed D[V_l] on each interval
%   dt    - interval length, scalar or one per interval
%   jump_norms - spectral-norm upper bounds, one per fixed jump; if
%                omitted, every jump needs spectral norm at most 1.
%   Gamma - weighted by squared jump norms for exp(2 Gamma)
%           (qrobustness.lindblad.time_local_factor)
%
%   Peer of python/src/qrobustness/lindblad.py:integrated_negativity.

    if isvector(rates) && size(rates, 1) ~= 1 && numel(dt) == numel(rates)
        rates = rates(:).';
    end
    dts = dt(:)' .* ones(1, size(rates, 2));
    if any(~isfinite(rates(:))) || any(~isfinite(dts) | dts < 0)
        error('qrobustness:lindblad:Rates', ...
              'Rates and durations must be finite, durations nonnegative.');
    end
    if nargin < 3
        jump_norms = ones(size(rates, 1), 1);
    end
    jump_norms = jump_norms(:);
    if numel(jump_norms) ~= size(rates, 1) || ~isreal(jump_norms) || ...
            any(~isfinite(jump_norms) | jump_norms < 0)
        error('qrobustness:lindblad:Rates', 'Give one finite nonnegative spectral-norm upper bound per jump.');
    end
    weighted = (sqrt(max(0, -rates)) .* sqrt(dts)) .* jump_norms;
    Gamma = sum(sum(weighted.^2));
    if ~isfinite(Gamma)
        error('qrobustness:lindblad:Gamma', 'Integrated negativity is not representable.');
    end
end

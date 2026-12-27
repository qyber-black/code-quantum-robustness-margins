% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [fn, lower_fn] = worst_case_channel_radius_fn(build_S, U0, Uf, L, FT, dnorm)
%WORST_CASE_CHANNEL_RADIUS_FN Worst-case channel radius along a scalar parameter, recomputed at each centre.
%   build_S  - handle s -> superoperator of the channel at s
%   U0       - unitary nominal (N x N)
%   Uf       - unitary target (N x N)
%   L        - Lipschitz constant, (1/2) t_f ||D||_dia per unit rate
%   FT       - amplitude threshold; the channel threshold is FT^2
%   dnorm    - passed to worst_case_channel_lower (default solver-free)
%   fn       - handle (F, s) -> (min(F, lower(s)) - FT^2)/L, clipped at 0,
%              for iterative_margin's 'safe_radius_at_fn'
%   lower_fn - handle s -> worst_case_channel_lower(build_S(s), U0, Uf,
%              dnorm), cached; the natural fidelity_fn
%
%   Run qrobustness.iterative_margin(lower_fn, L, FT^2, 'omega', ...,
%   'safe_radius_at_fn', fn). omega keeps every channel CPTP (for
%   a rate, [0, Inf]).
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_channel_radius_fn
%   (callable carries lower_fn as attribute 'lower').

    if nargin < 6
        dnorm = [];
    end
    if ~(FT > 0 && FT <= 1)
        error('qrobustness:worstcase:Threshold', 'FT must satisfy 0 < FT <= 1.');
    end
    if ~(L > 0)
        error('qrobustness:worstcase:Lipschitz', 'L must be positive.');
    end
    cache = containers.Map('KeyType', 'double', 'ValueType', 'double');
    lower_fn = @(s) lower_at(s, cache, build_S, U0, Uf, dnorm);
    fn = @(F, s) max(0, (min(F, lower_fn(s)) - FT^2) / L);
end

function v = lower_at(s, cache, build_S, U0, Uf, dnorm)
    if isKey(cache, s)
        v = cache(s);
        return
    end
    v = qrobustness.worstcase.worst_case_channel_lower(build_S(s), U0, Uf, dnorm);
    cache(s) = v; %#ok<NASGU>
end

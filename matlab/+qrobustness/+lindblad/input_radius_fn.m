% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function fn = input_radius_fn(build_G_list, Ghat_lists, dt, mu0, d, FT, varargin)
%INPUT_RADIUS_FN Safe radius on the ray mu0 + s d from the input-specific gauge at each centre.
%   build_G_list - handle mu -> cell of nominal generators
%   Ghat_lists   - cell{p}{tau} of structure generators
%   dt           - interval length(s)
%   mu0, d       - ray origin and direction
%   FT           - threshold on the fidelity used (process fidelity for the
%                  Choi input, <chi|rho|chi> with 'rho0')
%   fn           - handle (F, s) -> (F - F_T) / gauge for iterative_margin's
%                  'safe_radius_at_fn'. The gauge is even in d
%
%   Options 'rho0', 'q', 'amplification', 'dnorm',
%   'nominal_amplification' pass to input_gauge. The admissible ray
%   keeps perturbed propagators CPTP, or 'amplification' bounds them.
%
%   Peer of python/src/qrobustness/lindblad.py:input_radius_fn.

    mu0 = mu0(:);
    d = d(:);
    opts = varargin;
    fn = @(F, s) radius(F, s, build_G_list, Ghat_lists, dt, mu0, d, FT, opts);
end

function r = radius(F, s, build_G_list, Ghat_lists, dt, mu0, d, FT, opts)
    if ~(F > FT)
        r = 0;
        return
    end
    g = qrobustness.lindblad.input_gauge(build_G_list(mu0 + s * d), Ghat_lists, dt, ...
                                         'x', d, opts{:});
    r = qrobustness.lengthspace.margin_from(F - FT, g.value);
end

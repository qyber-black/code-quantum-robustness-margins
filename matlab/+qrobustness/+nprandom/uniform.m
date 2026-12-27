% SPDX-FileCopyrightText: (C) 2005-2017 NumPy Developers
% SPDX-FileCopyrightText: (C) 2019 Kevin Sheppard
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
function [x, g] = uniform(g, low, high, n)
%UNIFORM Uniform draws on [low, high), as numpy Generator.uniform.
%   g         - generator from qrobustness.nprandom.default_rng
%   low, high - interval ends (scalars)
%   n         - number of draws (default 1)
%   x         - 1-by-n row low + (high - low) u, u from
%               qrobustness.nprandom.random; g - the advanced generator
%
%   Peer of numpy.random.Generator.uniform.

    if nargin < 4; n = 1; end
    [u, g] = qrobustness.nprandom.random(g, n);
    x = low + (high - low) * u;
end

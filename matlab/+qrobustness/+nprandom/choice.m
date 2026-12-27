% SPDX-FileCopyrightText: (C) 2019 Kevin Sheppard
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
function [x, g] = choice(g, a, n, replace)
%CHOICE Random sample, as numpy Generator.choice(a, n, replace) without p.
%   g       - generator from qrobustness.nprandom.default_rng
%   a       - population: a positive integer (sample 0..a-1, as NumPy) or
%             a vector (sample its elements)
%   n       - sample size
%   replace - with replacement (default true)
%   x       - 1-by-n row; g - the advanced generator
%
%   With replacement: Generator.integers(0, a, n). Without: Floyd's
%   algorithm then Fisher-Yates of the sample, populations up to 10000.
%   Larger populations are unsupported.
%
%   Peer of numpy.random.Generator.choice.

    if nargin < 4; replace = true; end
    if isscalar(a)
        pop = a;
        values = [];
    else
        pop = numel(a);
        values = a(:).';
    end
    if replace
        [idx, g] = qrobustness.nprandom.integers(g, 0, pop, n);
    else
        if n > pop
            error('qrobustness:nprandom:choice', 'sample larger than population');
        end
        if pop > 10000
            error('qrobustness:nprandom:choice', 'populations above 10000 are not supported');
        end
        idx = zeros(1, n);
        taken = false(1, pop);
        for j = (pop - n):(pop - 1)
            [v, g] = qrobustness.nprandom.bounded_uint32(g, j);
            if taken(v + 1)
                v = j;
            end
            taken(v + 1) = true;
            idx(j - pop + n + 1) = v;
        end
        for i = (n - 1):-1:1
            [j, g] = qrobustness.nprandom.bounded_uint32(g, i);
            t = idx(j + 1);
            idx(j + 1) = idx(i + 1);
            idx(i + 1) = t;
        end
    end
    if isempty(values)
        x = idx;
    else
        x = values(idx + 1);
    end
end

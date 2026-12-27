% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function d = sphere_directions(p, n, seed)
%SPHERE_DIRECTIONS n random Euclidean unit directions (normalised Gaussians), n-by-p.
%   p    - dimension
%   n    - number of directions
%   seed - seed of NumPy's default_rng stream (default 0; qrobustness.nprandom)
%   d    - n-by-p, each row a standard-normal draw divided by its 2-norm
%
%   Draws fill (n, p) in C order as rng.normal(size=(n, p)), so a seed
%   matches Python. Python seed None draws fresh entropy; a peer needs
%   a seed, hence 0.
%
%   Peer of python/src/qrobustness/multiparam.py:sphere_directions.

    if nargin < 3 || isempty(seed); seed = 0; end
    g = qrobustness.nprandom.default_rng(seed);
    z = qrobustness.nprandom.standard_normal(g, n * p);
    d = reshape(z, p, n).';
    d = d ./ sqrt(sum(d.^2, 2));
end

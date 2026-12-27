% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [path, a, b] = static_chord_coefficients(generators, durations)
%STATIC_CHORD_COEFFICIENTS Chord bound for constant relative generators.
% generators: Hermitian interaction-picture matrices, one per duration,
% constant on its interval (idle, or nominal H commuting with the
% structure). Intra-interval commutators of a varying generator are not
% counted. Floating point. Peer of
% qrobustness.lengthspace.static_chord_coefficients.
if ~iscell(generators) || isempty(generators) || numel(generators) ~= numel(durations)
    error('Supply one duration per generator.');
end
if ~isreal(durations) || any(~isfinite(durations(:)) | durations(:) < 0)
    error('Require finite nonnegative durations.');
end
n = size(generators{1}, 1);
scale = sqrt(n);
primitive = zeros(n);
path = 0;
b = 0;
for k = 1:numel(generators)
    G = generators{k};
    if n == 0 || ~isequal(size(G), [n, n]) || any(~isfinite(G(:))) || ~isequal(G, G')
        error('Require finite Hermitian matrices of the same size.');
    end
    step = durations(k) * (G - trace(G) / n * eye(n));
    path = path + norm(step, 'fro') / scale;
    b = b + norm(primitive * step - step * primitive, 'fro');
    primitive = primitive + step;
end
a = norm(primitive, 'fro') / scale;
b = b / (2 * scale);
end

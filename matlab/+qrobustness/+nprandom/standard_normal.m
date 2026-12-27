% SPDX-FileCopyrightText: (C) 2005-2017 NumPy Developers
% SPDX-FileCopyrightText: (C) 2009-2019 Jeff Bezanson, Stefan Karpinski, Viral B. Shah, and other contributors (Julia)
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause AND MIT
function [x, g] = standard_normal(g, n)
%STANDARD_NORMAL Standard normal draws by NumPy's ziggurat, as Generator.standard_normal.
%   g - generator from qrobustness.nprandom.default_rng
%   n - number of draws (default 1)
%   x - 1-by-n row; g - the advanced generator
%
%   NumPy fills arrays in C order, so an (r, c) draw is
%   reshape(x, c, r).' of an r*c row. Generator.normal(0, 1) matches.
%
%   Peer of numpy.random.Generator.standard_normal (random_standard_normal).

    if nargin < 2; n = 1; end
    [ki, wi, fi] = qrobustness.nprandom.ziggurat_tables();
    nor_r = 3.6541528853610087963519472518;
    nor_inv_r = 0.27366123732975827203338247596;
    % Raw draws from a block. Rejections consume further draws in
    % stream order; state rewound to the last draw used.
    stream = struct('g', g, 'raw', zeros(1, 0, 'uint64'), 'states', zeros(0, 8), 'pos', 0);
    x = zeros(1, n);
    for i = 1:n
        while true
            [r, stream] = take(stream, n - i + 8);
            idx = double(bitand(r, uint64(255)));
            r = bitshift(r, -8);
            negative = bitand(r, uint64(1)) == 1;
            rabs = double(bitand(bitshift(r, -1), uint64(4503599627370495)));
            xi = rabs * wi(idx + 1);
            if negative; xi = -xi; end
            if rabs < ki(idx + 1)
                break
            end
            if idx == 0
                % Tail beyond nor_r, Marsaglia exponential rejection.
                while true
                    [r1, stream] = take(stream, 8);
                    [r2, stream] = take(stream, 8);
                    xx = -nor_inv_r * log1p(-double(bitshift(r1, -11)) * 2^-53);
                    yy = -log1p(-double(bitshift(r2, -11)) * 2^-53);
                    if yy + yy > xx * xx
                        break
                    end
                end
                if bitand(floor(rabs / 256), 1)
                    xi = -(nor_r + xx);
                else
                    xi = nor_r + xx;
                end
                break
            end
            [r1, stream] = take(stream, 8);
            u = double(bitshift(r1, -11)) * 2^-53;
            if (fi(idx) - fi(idx + 1)) * u + fi(idx + 1) < exp(-0.5 * xi * xi)
                break
            end
        end
        x(i) = xi;
    end
    g = stream.g;
    if stream.pos > 0
        g.state = stream.states(stream.pos, :);
    end
end

function [r, stream] = take(stream, block)
    % Next raw draw; new block when the current one is used up.
    if stream.pos == numel(stream.raw)
        if stream.pos > 0
            stream.g.state = stream.states(stream.pos, :);
        end
        [stream.raw, stream.g, stream.states] = qrobustness.nprandom.next_uint64_batch(stream.g, block);
        stream.pos = 0;
    end
    stream.pos = stream.pos + 1;
    r = stream.raw(stream.pos);
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
% +NPRANDOM  NumPy's default random generator, bit for bit.
%   numpy.random.default_rng(seed) (PCG64 via SeedSequence) and the
%   distributions the Python drivers draw. A peer seeded as its Python
%   driver draws the same numbers. State is a struct every function
%   takes and returns.
%
%   Functions
%     default_rng     - generator seeded as numpy.random.default_rng(seed)
%     random          - doubles in [0, 1)
%     uniform         - doubles in [low, high)
%     standard_normal - standard normals (ziggurat)
%     integers        - integers in [low, high), ranges up to 2^32
%     choice          - sample with or without replacement
%     next_uint64     - one raw 64-bit draw
%     next_uint64_batch - n consecutive raw draws
%     next_uint32     - one 32-bit draw (buffered half of 64-bit)
%     bounded_uint32  - one integer in [0, span] (Lemire rejection)
%     pcg_step        - one 128-bit LCG step
%     ziggurat_tables - NumPy's ziggurat tables
%
%   Peer of numpy.random.Generator with the PCG64 bit generator.
%
%   pcg_step, next_uint64, next_uint64_batch, next_uint32 and default_rng
%   translate NumPy's PCG64 (Melissa O'Neill, MIT). default_rng also
%   translates SeedSequence (Kevin Sheppard, NCSA or BSD-3-Clause, used
%   under BSD-3-Clause). random, uniform, integers and bounded_uint32
%   translate NumPy's distributions library (NumPy Developers,
%   BSD-3-Clause). random, uniform, integers and choice also translate
%   numpy.random Generator methods (Kevin Sheppard, BSD-3-Clause).
%   random also translates the PCG64 double conversion (Melissa O'Neill,
%   MIT). standard_normal and ziggurat_tables follow NumPy's ziggurat
%   (NumPy Developers, BSD-3-Clause), from Julia's (MIT). Each file's
%   SPDX header carries the notices.

# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""NumPy default_rng stream against the MATLAB/Octave peer values.

``matlab/+qrobustness/+nprandom`` reimplements numpy.random.default_rng
(PCG64 seeded through SeedSequence, the ziggurat normal, Lemire's bounded
integers and choice) so that a peer driver seeded like Python draws the same
numbers. ``matlab/tests/test_nprandom.m`` asserts the same reference
values. A failure means NumPy changed its stream; the peer and committed
results seeded through it need a look."""

from __future__ import annotations

import struct

import numpy as np


def _hex(x) -> str:
    """IEEE 754 bits of a double, as MATLAB's num2hex writes them."""
    return struct.pack(">d", float(x)).hex()


#: seed -> draws in this order: random_raw(3), random(3), standard_normal(3),
#: uniform(-2, 2, 3), integers(0, 2, 8), integers(3), integers(2**31),
#: choice([-1, 1], 6), choice(32, 8, replace=False), random().
REFERENCE = {
    0: {
        "raw": [11749869230777074271, 4976686463289251617, 755828109848996024],
        "random": ["3f90ec9ed84d0bc0", "3fea064f4f059bca", "3fed354b2f34c803"],
        "normal": ["3ff4dd2f26bd103c", "3fee4e7cbc69bca3", "bfe684ffc1daaf28"],
        "uniform": ["3ffbd83a01e3d5ae", "3ff436f1d351c00c", "bfffd321e5d5105c"],
        "int2": [0, 1, 1, 0, 1, 1, 1, 0],
        "int3": 0,
        "int31": 1853662621,
        "choice": [-1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
        "norep": [10, 3, 31, 20, 0, 16, 28, 26],
        "after": "3fe5eff5be6c250e",
    },
    20260801: {
        "raw": [7850863605856063888, 4284639571502882761, 16020588964769590123],
        "random": ["3febb2b56780e027", "3fe7a82467cfaf55", "3fee1e2dce4f28ae"],
        "normal": ["bff6146418ec5fe4", "bfd6e2828513c982", "bfbac41a8085249d"],
        "uniform": ["3fe22133702f081c", "bfe8dec9db185278", "bfd901bcc83b0518"],
        "int2": [1, 1, 1, 1, 1, 1, 0, 0],
        "int3": 0,
        "int31": 623434605,
        "choice": [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0],
        "norep": [24, 30, 19, 17, 7, 1, 8, 21],
        "after": "3fe5e50e3424c737",
    },
}

#: Seed 0: the 304th standard normal takes the ziggurat tail branch; the
#: 400th and the next random() follow it.
TAIL = {
    "n304": "c00e2d9e98d87bc6",
    "n400": "3fdc6a5ae74c0370",
    "next": "3fc6289670bf4c3c",
}


def test_default_rng_stream_matches_reference():
    """Every distribution the peer reimplements draws the recorded values."""
    for seed, ref in REFERENCE.items():
        r = np.random.default_rng(seed)
        assert [int(v) for v in r.bit_generator.random_raw(3)] == ref["raw"]
        assert [_hex(v) for v in r.random(3)] == ref["random"]
        assert [_hex(v) for v in r.standard_normal(3)] == ref["normal"]
        assert [_hex(v) for v in r.uniform(-2.0, 2.0, 3)] == ref["uniform"]
        assert [int(v) for v in r.integers(0, 2, 8)] == ref["int2"]
        assert int(r.integers(3)) == ref["int3"]
        assert int(r.integers(2**31)) == ref["int31"]
        assert [float(v) for v in r.choice([-1.0, 1.0], 6)] == ref["choice"]
        assert [int(v) for v in r.choice(32, 8, replace=False)] == ref["norep"]
        assert _hex(r.random()) == ref["after"]


def test_ziggurat_tail_matches_reference():
    """The tail branch of the normal sampler, which the peer implements
    separately.
    """
    r = np.random.default_rng(0)
    x = r.standard_normal(400)
    assert _hex(x[303]) == TAIL["n304"]
    assert _hex(x[399]) == TAIL["n400"]
    assert _hex(r.random()) == TAIL["next"]

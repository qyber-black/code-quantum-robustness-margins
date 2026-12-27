# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""SciPy L-BFGS-B against the values its MATLAB/Octave port is held to.

``matlab/+qrobustness/lbfgsb.m`` follows L-BFGS-B 3.0 as SciPy runs it, so
peer GRAPE synthesis and adversarial searches reach the same points from
the same NumPy-seeded starts. ``matlab/tests/test_lbfgsb.m`` asserts the
same iteration and evaluation counts and values below, on Rosenbrock from
``default_rng`` starts, unconstrained and with mixed one-sided bounds. A
failure means SciPy changed its optimiser and the peer searches need review."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, rosen, rosen_der

#: name -> (seed and size of the default_rng(seed).uniform(-2, 2, n) start,
#: bounds, fun, nit, nfev, x[:3]).
REFERENCE = {
    "free": (
        1,
        5,
        None,
        8.294762725527192e-13,
        45,
        55,
        [1.000000011832508, 1.0000000724007054, 1.000000096740835],
    ),
    "mixed": (
        4,
        7,
        "mixed",
        3.0314997526883736,
        26,
        33,
        [0.8, 0.6658654148117685, 0.46029010067705634],
    ),
}


def test_lbfgsb_reference_runs():
    """Iterations, evaluations and the minimiser are the recorded ones."""
    for seed, n, kind, fun, nit, nfev, x3 in REFERENCE.values():
        x0 = np.random.default_rng(seed).uniform(-2, 2, n)
        bounds = None
        if kind == "mixed":
            bounds = [(-1.0, None) if i % 2 else (None, 0.8) for i in range(n)]
        r = minimize(
            lambda x: (rosen(x), rosen_der(x)),
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
        )
        assert (r.nit, r.nfev) == (nit, nfev)
        assert abs(r.fun - fun) <= 1e-15 + 1e-9 * abs(fun)
        assert np.allclose(r.x[:3], x3, rtol=0, atol=1e-9)

function [H0, X1, X2, CNOT] = cnot_model()
%CNOT_MODEL Two-qubit CNOT model of the CNOT drivers.
%   [H0, X1, X2, CNOT] = cnot_model()
%
%   H0   - pi Z1 Z2 + 0.1 pi (Z1 - Z2): ZZ-coupled drift, local-Z detuning
%   X1   - X on qubit 1
%   X2   - X on qubit 2 (controls)
%   CNOT - target gate
%
%   Peer of scripts/_drivers.py:cnot_model.

    Z = [1, 0; 0, -1];
    X = [0, 1; 1, 0];
    I2 = eye(2);
    H0 = 2 * pi * 0.5 * kron(Z, Z) + pi * 0.1 * (kron(Z, I2) - kron(I2, Z));
    X1 = kron(X, I2);
    X2 = kron(I2, X);
    CNOT = [1, 0, 0, 0; 0, 1, 0, 0; 0, 0, 0, 1; 0, 0, 1, 0];
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later

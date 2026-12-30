"""Shared design parameters in the fresh eight-panel comparison."""

import numpy as np

BASE = 4.0e-5
AXIS = 0.002
C = np.array([1.0, -1.0, 0.5, -0.5])
U = np.array([[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]]) / 2


def weights(z):
    return (1 + U @ z) / 4


def rates(i):
    change = [1.4, 0.6, 1.25, 0.75, 0.5, 1.5, 1.0, 0.8]
    return BASE * (np.ones(24) if i < 8 else np.array(change * 3))

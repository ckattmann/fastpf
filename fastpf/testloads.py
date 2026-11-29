"""Generators for load arrays `S` that match a grid dict.

Every generator returns a complex128 array of shape
(number_of_scenarios, number_of_nodes) in VA. Positive real parts are
consumption. Slack nodes get zero load.
"""

import numpy as np


def _load_mask(grid):
    mask = np.ones(len(grid["nodes"]), dtype=bool)
    for node in grid["nodes"]:
        if node.get("is_slack"):
            mask[node["id"]] = False
    return mask


def fixed(grid, load_W, number_of_scenarios=1):
    """Return the same load at every non-slack node in every scenario.

    `load_W` may be complex (P + jQ) to include reactive power.
    """
    S = np.zeros((number_of_scenarios, len(grid["nodes"])), dtype=np.complex128)
    S[:, _load_mask(grid)] = load_W
    return S


def random_uniform(grid, max_load_W, number_of_scenarios=1, seed=None):
    """Return loads drawn uniformly from [0, max_load_W) per node and scenario.

    `max_load_W` may be complex; real and imaginary parts are then scaled by
    the same random factor. Pass `seed` for reproducible loads.
    """
    rng = np.random.default_rng(seed)
    number_of_nodes = len(grid["nodes"])
    S = rng.random((number_of_scenarios, number_of_nodes)) * complex(max_load_W)
    S[:, ~_load_mask(grid)] = 0
    return S

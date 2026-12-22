import numpy as np
import pytest

import fastpf
from fastpf.process_grid import calc_Y


def _slack_not_at_node_0():
    grid = fastpf.testgrids.radial(15, seed=3)
    grid["nodes"][0] = {"id": 0, "is_slack": False}
    grid["nodes"][7] = {
        "id": 7,
        "is_slack": True,
        "slack_voltage": 400.0,
        "slack_angle": 0.0,
    }
    return grid


def _three_different_slacks():
    grid = fastpf.testgrids.feeder(10, number_of_slacks=3)
    grid["nodes"][9]["slack_voltage"] = 405.0
    grid["nodes"][9]["slack_angle"] = 1.0
    return grid


GRIDS = {
    "feeder_10": lambda: fastpf.testgrids.feeder(10),
    "radial_30": lambda: fastpf.testgrids.radial(30),
    "meshed_30": lambda: fastpf.testgrids.meshed(30),
    "feeder_10_two_slacks": lambda: fastpf.testgrids.feeder(10, number_of_slacks=2),
    "three_different_slacks": _three_different_slacks,
    "slack_not_at_node_0": _slack_not_at_node_0,
}


@pytest.fixture(params=list(GRIDS))
def grid(request):
    return GRIDS[request.param]()


@pytest.fixture(params=list(fastpf.METHODS))
def pf_func(request):
    return fastpf.METHODS[request.param]


@pytest.fixture
def max_power_mismatch_VA():
    """Largest deviation between given and computed load at any load node."""

    def compute(grid, S, U):
        is_load = np.array([not node.get("is_slack") for node in grid["nodes"]])
        S_computed = U * np.conj(U @ calc_Y(grid).T)
        return np.max(np.abs(S_computed - S)[:, is_load])

    return compute

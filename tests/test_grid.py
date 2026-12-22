import json

import numpy as np
import pytest

import fastpf
from fastpf.validation import determine_gridshape


def test_generated_grids_are_valid(grid):
    assert fastpf.validate_grid(grid) == []
    json.dumps(grid)


def test_generators_are_deterministic():
    assert fastpf.testgrids.meshed(20) == fastpf.testgrids.meshed(20)
    assert fastpf.testgrids.radial(20, seed=1) != fastpf.testgrids.radial(20, seed=2)


def test_grid_shapes():
    assert determine_gridshape(fastpf.testgrids.feeder(10)) == (True, True)
    assert determine_gridshape(fastpf.testgrids.radial(30)) == (False, True)
    assert determine_gridshape(fastpf.testgrids.meshed(30)) == (False, False)


def test_feeder_slack_positions():
    def slack_ids(grid):
        return [node["id"] for node in grid["nodes"] if node["is_slack"]]

    assert slack_ids(fastpf.testgrids.feeder(10)) == [0]
    assert slack_ids(fastpf.testgrids.feeder(10, number_of_slacks=2)) == [0, 9]
    assert slack_ids(fastpf.testgrids.feeder(9, number_of_slacks=3)) == [0, 4, 8]


def test_testloads():
    grid = fastpf.testgrids.feeder(5, number_of_slacks=2)
    S = fastpf.testloads.fixed(grid, 1000 + 200j, number_of_scenarios=3)
    assert S.shape == (3, 5)
    assert S.dtype == np.complex128
    assert np.all(S[:, [0, 4]] == 0)
    assert np.all(S[:, 1:4] == 1000 + 200j)

    S = fastpf.testloads.random_uniform(grid, 1000, number_of_scenarios=50, seed=0)
    assert np.all(S[:, [0, 4]] == 0)
    assert np.all((S.real >= 0) & (S.real < 1000))
    np.testing.assert_array_equal(
        S, fastpf.testloads.random_uniform(grid, 1000, number_of_scenarios=50, seed=0)
    )


def _valid_grid():
    return fastpf.testgrids.feeder(4)


def _no_slack(grid):
    grid["nodes"][0] = {"id": 0, "is_slack": False}


def _missing_slack_voltage(grid):
    del grid["nodes"][0]["slack_voltage"]


def _bad_node_ids(grid):
    grid["nodes"][2]["id"] = 7


def _line_to_unknown_node(grid):
    grid["lines"][0]["to"] = 99


def _missing_reactance(grid):
    del grid["lines"][1]["X"]


def _zero_impedance(grid):
    grid["lines"][1].update(R=0, X=0)


def _self_loop(grid):
    grid["lines"].append({"id": 3, "from": 2, "to": 2, "R": 1, "X": 0})


def _island(grid):
    del grid["lines"][2]


def _no_lines_key(grid):
    del grid["lines"]


@pytest.mark.parametrize(
    "break_grid, expected_message",
    [
        (_no_slack, "no slack node"),
        (_missing_slack_voltage, "slack_voltage"),
        (_bad_node_ids, "node ids must be the integers 0..3"),
        (_line_to_unknown_node, "not a node id"),
        (_missing_reactance, "missing ['X']"),
        (_zero_impedance, "zero impedance"),
        (_self_loop, "to itself"),
        (_island, "nodes [3] are not connected to any slack node"),
        (_no_lines_key, 'grid["lines"] must be a list'),
    ],
)
def test_invalid_grids_are_rejected(break_grid, expected_message):
    grid = _valid_grid()
    break_grid(grid)
    errors = fastpf.validate_grid(grid)
    assert any(expected_message in error for error in errors), errors
    with pytest.raises(fastpf.GridValidationError) as excinfo:
        fastpf.zbusjacobi(grid, np.zeros((1, 4)))
    assert expected_message in str(excinfo.value)
    assert excinfo.value.errors == errors


@pytest.mark.parametrize(
    "S, expected_message",
    [
        (np.zeros((2, 5)), "S has 5 columns but the grid has 4 nodes"),
        (np.zeros((2, 2, 4)), "S must have shape"),
        ([[0, 1, 1, 1]], "S must be a numpy.ndarray"),
        (np.array([[0, np.nan, 1, 1]]), "NaN"),
    ],
)
def test_invalid_loads_are_rejected(S, expected_message):
    with pytest.raises(fastpf.GridValidationError, match=expected_message):
        fastpf.zbusjacobi(_valid_grid(), S)


def test_all_problems_are_reported_at_once():
    grid = _valid_grid()
    _zero_impedance(grid)
    _missing_slack_voltage(grid)
    assert len(fastpf.validate_grid(grid, np.zeros((1, 9)))) == 3


def test_process_grid_uses_P_and_Q_from_nodes():
    grid = _valid_grid()
    grid["nodes"][2].update(P=1500, Q=300)
    parameters = fastpf.process_grid(grid)
    np.testing.assert_array_equal(parameters["S"], [[0, 0, 1500 + 300j, 0]])


def test_process_grid_node_order_puts_slacks_first():
    grid = fastpf.testgrids.feeder(6, number_of_slacks=2)
    parameters = fastpf.process_grid(grid, main_slack_id=5)
    assert parameters["node_order"].tolist() == [5, 0, 1, 2, 3, 4]
    assert parameters["numslacks"] == 2
    with pytest.raises(fastpf.GridValidationError, match="main_slack_id"):
        fastpf.process_grid(grid, main_slack_id=3)


def test_fastpf_is_silent_until_a_loglevel_is_set(capsys):
    grid = _valid_grid()
    S = fastpf.testloads.fixed(grid, 1000)
    fastpf.zbusjacobi(grid, S)
    assert capsys.readouterr().out == ""

    fastpf.set_loglevel("info")
    try:
        fastpf.zbusjacobi(grid, S)
        assert "zbusjacobi" in capsys.readouterr().out
    finally:
        fastpf.set_loglevel("off")
    fastpf.zbusjacobi(grid, S)
    assert capsys.readouterr().out == ""

    with pytest.raises(ValueError):
        fastpf.set_loglevel("loud")


def test_importing_fastpf_does_not_change_numpy_error_state():
    assert np.geterr()["divide"] == "warn"


def test_plot_grid_writes_a_file(tmp_path):
    pytest.importorskip("matplotlib").use("Agg")
    pytest.importorskip("networkx")
    grid = fastpf.testgrids.meshed(12)
    filename = tmp_path / "grid.png"
    fastpf.plot_grid(grid, filename=filename, S=fastpf.testloads.fixed(grid, 1000))
    assert filename.stat().st_size > 0

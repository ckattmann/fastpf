import numpy as np
import pytest

import fastpf


def test_solution_satisfies_power_balance(pf_func, grid, max_power_mismatch_VA):
    S = fastpf.testloads.random_uniform(grid, 4000 + 800j, 20, seed=1)
    result = pf_func(grid, S, eps_s_VA=1e-3)
    assert result.all_converged
    assert result.U.shape == S.shape
    assert max_power_mismatch_VA(grid, S, result.U) < 2e-3


def test_all_methods_agree(grid):
    S = fastpf.testloads.random_uniform(grid, 4000 + 800j, 20, seed=2)
    results = fastpf.compare_methods(grid, S, eps_s_VA=1e-4)
    U_reference = results["ybusnewton"].U
    for name, result in results.items():
        assert result.all_converged, name
        np.testing.assert_allclose(result.U, U_reference, atol=1e-5, err_msg=name)


def test_slack_nodes_keep_their_voltage(pf_func, grid):
    S = fastpf.testloads.fixed(grid, 3000)
    U = pf_func(grid, S).U
    for node in grid["nodes"]:
        if node.get("is_slack"):
            expected = node["slack_voltage"] * np.exp(
                1j * np.deg2rad(node["slack_angle"])
            )
            assert U[0, node["id"]] == pytest.approx(expected, abs=1e-3)


def test_zero_load_gives_slack_voltage(pf_func):
    grid = fastpf.testgrids.meshed(10)
    U = pf_func(grid, fastpf.testloads.fixed(grid, 0)).U
    np.testing.assert_allclose(U, 400, atol=1e-9)


def test_consumption_lowers_and_feed_in_raises_voltage(pf_func):
    grid = fastpf.testgrids.feeder(5)
    U_load = pf_func(grid, fastpf.testloads.fixed(grid, 5000)).U
    U_feed_in = pf_func(grid, fastpf.testloads.fixed(grid, -5000)).U
    assert np.all(np.diff(np.abs(U_load[0])) < 0)
    assert np.all(np.diff(np.abs(U_feed_in[0])) > 0)


def test_two_node_grid_matches_analytic_solution(pf_func):
    grid = fastpf.testgrids.feeder(2, line_resistance_ohm=1.0, line_reactance_ohm=0.0)
    load_W = 1000.0
    U = pf_func(grid, np.array([0, load_W]), eps_s_VA=1e-6).U
    expected_V = 200 + np.sqrt(200**2 - load_W * 1.0)
    assert U[0, 1] == pytest.approx(expected_V, abs=1e-6)


def test_result_unpacks_like_a_tuple(pf_func):
    grid = fastpf.testgrids.feeder(4)
    S = fastpf.testloads.fixed(grid, 1000, number_of_scenarios=3)
    U, all_converged, iters, runtime_s = pf_func(grid, S)
    assert U.shape == (3, 4)
    assert all_converged is True
    assert iters.shape == (3,)
    assert runtime_s > 0


def test_one_dimensional_S_is_a_single_scenario(pf_func):
    grid = fastpf.testgrids.feeder(4)
    S = fastpf.testloads.fixed(grid, 1000)
    np.testing.assert_array_equal(pf_func(grid, S[0]).U, pf_func(grid, S).U)


def test_inputs_are_not_modified(pf_func, grid):
    S = fastpf.testloads.random_uniform(grid, 4000, 5, seed=3)
    S[:, 0] = 123
    S_before = S.copy()
    nodes_before = [dict(node) for node in grid["nodes"]]
    pf_func(grid, S)
    np.testing.assert_array_equal(S, S_before)
    assert grid["nodes"] == nodes_before


def test_non_converged_scenarios_are_nan(pf_func, max_power_mismatch_VA):
    grid = fastpf.testgrids.feeder(10)
    S = fastpf.testloads.fixed(grid, 5e6, number_of_scenarios=3)
    S[1, 1:] = 1000
    slow = pf_func in (fastpf.ybusjacobi, fastpf.ybusgaussseidel)
    result = pf_func(grid, S, max_iters=5000 if slow else 50)
    assert not result.all_converged
    assert result.converged.tolist() == [False, True, False]
    assert np.isnan(result.U[[0, 2]]).all()
    assert max_power_mismatch_VA(grid, S[1:2], result.U[1:2]) < 2


@pytest.mark.parametrize("num_workers", [2, 3, 8])
def test_parallel_matches_serial(pf_func, num_workers):
    grid = fastpf.testgrids.meshed(12)
    S = fastpf.testloads.random_uniform(grid, 3000, 40, seed=4)
    serial = pf_func(grid, S, eps_s_VA=1e-4)
    parallel = pf_func(grid, S, eps_s_VA=1e-4, num_workers=num_workers)
    assert parallel.all_converged
    np.testing.assert_allclose(parallel.U, serial.U, atol=1e-5)


def test_more_workers_than_scenarios(pf_func):
    grid = fastpf.testgrids.feeder(4)
    S = fastpf.testloads.fixed(grid, 1000, number_of_scenarios=2)
    assert pf_func(grid, S, num_workers=8).U.shape == (2, 4)


def test_invalid_num_workers_is_rejected():
    grid = fastpf.testgrids.feeder(4)
    with pytest.raises(ValueError, match="num_workers"):
        fastpf.zbusjacobi(grid, fastpf.testloads.fixed(grid, 1000), num_workers=0)


def test_slack_powers_cover_loads_and_losses(grid):
    S = fastpf.testloads.random_uniform(grid, 4000 + 800j, 10, seed=5)
    U = fastpf.zbusjacobi(grid, S, eps_s_VA=1e-6).U
    I = fastpf.line_currents(grid, U)
    line_resistances_ohm = np.array([line["R"] for line in grid["lines"]])
    losses_W = np.sum(np.abs(I) ** 2 * line_resistances_ohm, axis=1)
    slack_power_W = fastpf.slack_powers(grid, U).real.sum(axis=1)
    np.testing.assert_allclose(slack_power_W, S.real.sum(axis=1) + losses_W, atol=1e-4)


def test_compare_methods_rejects_unknown_method():
    grid = fastpf.testgrids.feeder(4)
    with pytest.raises(ValueError, match="Unknown methods"):
        fastpf.compare_methods(grid, fastpf.testloads.fixed(grid, 1), methods=["bfs"])

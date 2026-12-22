import numpy as np

from . import validation
from .log import logger


def slack_voltage_phasor(node):
    """Return the complex slack voltage in V of a slack node dict."""
    return node["slack_voltage"] * np.exp(1j * np.deg2rad(node.get("slack_angle", 0)))


def extract_S(grid):
    """Build a one-scenario load array from optional "P" and "Q" node keys.

    "P" is the active power in W and "Q" the reactive power in var; missing
    keys count as zero.
    """
    S = np.zeros((1, len(grid["nodes"])), dtype=np.complex128)
    for node in grid["nodes"]:
        S[0, node["id"]] = float(node.get("P", 0)) + 1j * float(node.get("Q", 0))
    return S


def prepare_S(S):
    """Return `S` as a fresh 2-D complex128 array; 1-D input is one scenario."""
    S = np.array(S, dtype=np.complex128, order="C")
    if S.ndim == 1:
        S = S.reshape(1, -1)
    return S


def calc_Y(grid):
    """Return the dense nodal admittance matrix in S, indexed by node id.

    fastpf uses the load sign convention: off-diagonal elements are the
    positive line admittances and the diagonal is the negative row sum, so
    that `U * conj(Y @ U)` is the power consumed at every node.
    """
    number_of_nodes = len(grid["nodes"])
    Y = np.zeros((number_of_nodes, number_of_nodes), dtype=np.complex128)
    for line in grid["lines"]:
        line_admittance_S = 1 / (line["R"] + 1j * line["X"])
        Y[line["from"], line["to"]] += line_admittance_S
        Y[line["to"], line["from"]] += line_admittance_S
    Y[np.diag_indices(number_of_nodes)] = -np.sum(Y, axis=1)
    return Y


def process_grid(grid, S=None, main_slack_id=None):
    """Validate a grid dict and turn it into the matrices the solvers need.

    ### Grid format

    A grid is a plain dict (JSON-compatible) describing a single-phase
    equivalent network:

    ```python
    grid = {
        "nodes": [
            {"id": 0, "is_slack": True, "slack_voltage": 400.0, "slack_angle": 0.0},
            {"id": 1, "is_slack": False},
        ],
        "lines": [
            {"id": 0, "from": 0, "to": 1, "R": 0.0103, "X": 0.004},
        ],
    }
    ```

    - Node ids are the integers 0..n-1; column `i` of `S` and `U` is node `i`.
    - `slack_voltage` is in V, `slack_angle` in degrees (default 0).
    - `R` and `X` are the series resistance and reactance of a line in ohm.
    - At least one node must be a slack; every node must be connected to one.
    - Extra keys are ignored.

    ### Parameters

    `grid`: *dict*, **required**

    `S`: *numpy array*, optional
    > Loads in VA, shape (number_of_scenarios, number_of_nodes). If omitted,
    > one scenario is built from the optional node keys "P" (W) and "Q" (var).

    `main_slack_id`: *int*, optional
    > Slack node used as voltage reference. Defaults to the slack with the
    > lowest id.

    ### Returns

    A dict. All matrices are in *internal* node order (main slack first, then
    the other slacks, then all remaining nodes), given by `node_order`:

    - `Y`: admittance matrix in S (see `calc_Y` for the sign convention)
    - `Yred`: `Y` without row and column of the main slack
    - `Y_ident`: `Y` with identity rows for all slack nodes
    - `u0`: start voltages in V, slack voltages in place
    - `S`: copy of the loads in VA, slack columns set to zero
    - `node_order`: `node_order[k]` is the node id at internal position `k`
    - `numslacks`: number of slack nodes
    - `main_slack_voltage`: complex voltage of the main slack in V
    - `additional_slack_voltages`: complex voltages of the other slacks in V

    Raises `fastpf.GridValidationError` if the grid or `S` is inconsistent.
    """
    logger.debug("Processing grid...")

    if S is None and not validation.validate_grid(grid):
        S = extract_S(grid)
    validation.validate_grid(grid, S, raise_on_error=True)
    S = prepare_S(S)

    nodes = sorted(grid["nodes"], key=lambda node: node["id"])
    number_of_nodes = len(nodes)
    slack_ids = [node["id"] for node in nodes if node.get("is_slack")]

    if main_slack_id is None:
        main_slack_id = slack_ids[0]
    elif main_slack_id not in slack_ids:
        raise validation.GridValidationError(
            [f"main_slack_id {main_slack_id} is not a slack node (slacks: {slack_ids})"]
        )

    additional_slack_ids = [i for i in slack_ids if i != main_slack_id]
    slack_order = [main_slack_id] + additional_slack_ids
    node_order = np.array(
        slack_order + [i for i in range(number_of_nodes) if i not in set(slack_ids)],
        dtype=np.int64,
    )
    numslacks = len(slack_ids)

    logger.debug(
        f"{number_of_nodes} nodes, {len(grid['lines'])} lines, {numslacks} slack(s)"
    )

    Y = np.ascontiguousarray(calc_Y(grid)[np.ix_(node_order, node_order)])
    Yred = np.ascontiguousarray(Y[1:, 1:])

    Y_ident = Y.copy()
    Y_ident[:numslacks, :] = 0
    Y_ident[np.arange(numslacks), np.arange(numslacks)] = 1

    slack_voltages = np.array(
        [slack_voltage_phasor(nodes[i]) for i in slack_order], dtype=np.complex128
    )
    u0 = np.full(number_of_nodes, slack_voltages[0], dtype=np.complex128)
    u0[:numslacks] = slack_voltages

    S = np.ascontiguousarray(S[:, node_order])
    S[:, :numslacks] = 0

    return {
        "Y": Y,
        "Yred": Yred,
        "Y_ident": Y_ident,
        "u0": u0,
        "S": S,
        "node_order": node_order,
        "numslacks": numslacks,
        "main_slack_voltage": slack_voltages[0],
        "additional_slack_voltages": slack_voltages[1:].copy(),
    }

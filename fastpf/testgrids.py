"""Generators for small synthetic low-voltage grids.

Every generator returns a grid dict in the format described in
`fastpf.process_grid`. Defaults model 50 m segments of a 150 mm2 aluminium
cable in a 400 V grid.
"""

import numpy as np

DEFAULT_SLACK_VOLTAGE_V = 400.0
DEFAULT_LINE_RESISTANCE_OHM = 0.0103
DEFAULT_LINE_REACTANCE_OHM = 0.004


def _make_nodes(number_of_nodes, slack_ids, slack_voltage_V):
    if number_of_nodes < 2:
        raise ValueError(f"number_of_nodes must be >= 2, not {number_of_nodes}")
    nodes = []
    for node_id in range(number_of_nodes):
        if node_id in slack_ids:
            nodes.append(
                {
                    "id": node_id,
                    "is_slack": True,
                    "slack_voltage": float(slack_voltage_V),
                    "slack_angle": 0.0,
                }
            )
        else:
            nodes.append({"id": node_id, "is_slack": False})
    return nodes


def _make_line(line_id, from_id, to_id, line_resistance_ohm, line_reactance_ohm):
    return {
        "id": line_id,
        "from": int(from_id),
        "to": int(to_id),
        "R": float(line_resistance_ohm),
        "X": float(line_reactance_ohm),
    }


def feeder(
    number_of_nodes,
    number_of_slacks=1,
    slack_voltage_V=DEFAULT_SLACK_VOLTAGE_V,
    line_resistance_ohm=DEFAULT_LINE_RESISTANCE_OHM,
    line_reactance_ohm=DEFAULT_LINE_REACTANCE_OHM,
):
    """Return a single line of nodes 0 - 1 - ... - (n-1).

    Node 0 is always a slack. With `number_of_slacks=2` the last node is a
    slack as well (a feeder supplied from both ends); more slacks are spread
    evenly along the feeder.
    """
    if not 1 <= number_of_slacks <= number_of_nodes:
        raise ValueError(
            f"number_of_slacks must be between 1 and number_of_nodes, not {number_of_slacks}"
        )
    if number_of_slacks == 1:
        slack_ids = {0}
    else:
        slack_ids = {
            int(round(i))
            for i in np.linspace(0, number_of_nodes - 1, number_of_slacks)
        }
    nodes = _make_nodes(number_of_nodes, slack_ids, slack_voltage_V)
    lines = [
        _make_line(i, i, i + 1, line_resistance_ohm, line_reactance_ohm)
        for i in range(number_of_nodes - 1)
    ]
    return {"name": f"feeder_{number_of_nodes}", "nodes": nodes, "lines": lines}


def radial(
    number_of_nodes,
    seed=0,
    slack_voltage_V=DEFAULT_SLACK_VOLTAGE_V,
    line_resistance_ohm=DEFAULT_LINE_RESISTANCE_OHM,
    line_reactance_ohm=DEFAULT_LINE_REACTANCE_OHM,
):
    """Return a random tree with the slack at node 0.

    Each node is attached to a random node with a lower id. The same `seed`
    always gives the same grid.
    """
    rng = np.random.default_rng(seed)
    nodes = _make_nodes(number_of_nodes, {0}, slack_voltage_V)
    lines = [
        _make_line(
            i - 1, rng.integers(0, i), i, line_resistance_ohm, line_reactance_ohm
        )
        for i in range(1, number_of_nodes)
    ]
    return {"name": f"radial_{number_of_nodes}", "nodes": nodes, "lines": lines}


def meshed(
    number_of_nodes,
    number_of_extra_lines=None,
    seed=0,
    slack_voltage_V=DEFAULT_SLACK_VOLTAGE_V,
    line_resistance_ohm=DEFAULT_LINE_RESISTANCE_OHM,
    line_reactance_ohm=DEFAULT_LINE_REACTANCE_OHM,
):
    """Return a random tree plus extra lines that close loops.

    `number_of_extra_lines` defaults to a quarter of the node count (at least
    one). The same `seed` always gives the same grid.
    """
    grid = radial(
        number_of_nodes,
        seed=seed,
        slack_voltage_V=slack_voltage_V,
        line_resistance_ohm=line_resistance_ohm,
        line_reactance_ohm=line_reactance_ohm,
    )
    if number_of_nodes < 3:
        raise ValueError("A meshed grid needs at least 3 nodes")

    existing = {frozenset((line["from"], line["to"])) for line in grid["lines"]}
    max_extra_lines = number_of_nodes * (number_of_nodes - 1) // 2 - len(existing)
    if number_of_extra_lines is None:
        number_of_extra_lines = max(1, number_of_nodes // 4)
    number_of_extra_lines = min(number_of_extra_lines, max_extra_lines)

    rng = np.random.default_rng(seed + 1)
    while number_of_extra_lines > 0:
        from_id, to_id = (int(i) for i in rng.choice(number_of_nodes, 2, replace=False))
        if frozenset((from_id, to_id)) in existing:
            continue
        existing.add(frozenset((from_id, to_id)))
        grid["lines"].append(
            _make_line(
                len(grid["lines"]),
                min(from_id, to_id),
                max(from_id, to_id),
                line_resistance_ohm,
                line_reactance_ohm,
            )
        )
        number_of_extra_lines -= 1

    grid["name"] = f"meshed_{number_of_nodes}"
    return grid

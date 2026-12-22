import numpy as np

from .log import logger


class GridValidationError(ValueError):
    """Raised when a grid dict or load array is inconsistent.

    `errors` holds every problem that was found, one message per entry.
    """

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__(
            f"{len(self.errors)} problem(s) found in grid:\n- "
            + "\n- ".join(self.errors)
        )


def _is_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    )


def validate_grid(grid, S=None, raise_on_error=False):
    """Check a grid dict (and optionally a load array `S`) for consistency.

    Returns a list of human-readable error messages, which is empty for a
    valid grid. With `raise_on_error=True` a `GridValidationError` listing all
    messages is raised instead.
    """
    errors = _collect_errors(grid, S)
    for message in errors:
        logger.debug(f"Validation: {message}")
    if errors and raise_on_error:
        raise GridValidationError(errors)
    return errors


def _collect_errors(grid, S):
    if not isinstance(grid, dict):
        return [f"grid must be a dict, not {type(grid).__name__}"]

    errors = []
    for key in ("nodes", "lines"):
        if not isinstance(grid.get(key), list):
            errors.append(f'grid["{key}"] must be a list')
    if errors:
        return errors

    nodes = grid["nodes"]
    lines = grid["lines"]
    number_of_nodes = len(nodes)

    if number_of_nodes < 2:
        errors.append("grid needs at least 2 nodes")

    for index, node in enumerate(nodes):
        if not isinstance(node, dict) or "id" not in node:
            errors.append(f'grid["nodes"][{index}] must be a dict with an "id"')
    if errors:
        return errors

    node_ids = [node["id"] for node in nodes]
    if sorted(node_ids, key=str) != sorted(range(number_of_nodes), key=str):
        errors.append(
            f"node ids must be the integers 0..{number_of_nodes - 1}, each exactly once"
        )
        return errors

    slack_ids = []
    for node in nodes:
        if not node.get("is_slack"):
            continue
        slack_ids.append(node["id"])
        if not _is_number(node.get("slack_voltage")) or node["slack_voltage"] <= 0:
            errors.append(
                f'slack node {node["id"]} needs a positive "slack_voltage" in V'
            )
        if "slack_angle" in node and not _is_number(node["slack_angle"]):
            errors.append(
                f'"slack_angle" of slack node {node["id"]} must be a number in degrees'
            )
    if not slack_ids:
        errors.append('no slack node: at least one node needs "is_slack": True')

    neighbours = {node_id: [] for node_id in node_ids}
    for index, line in enumerate(lines):
        if not isinstance(line, dict):
            errors.append(f'grid["lines"][{index}] must be a dict')
            continue
        label = line.get("id", index)
        missing = [key for key in ("from", "to", "R", "X") if key not in line]
        if missing:
            errors.append(f"line {label} is missing {missing}")
            continue
        endpoints_ok = True
        for key in ("from", "to"):
            if line[key] not in neighbours:
                errors.append(
                    f'line {label} has "{key}": {line[key]!r}, which is not a node id'
                )
                endpoints_ok = False
        if not (_is_number(line["R"]) and _is_number(line["X"])):
            errors.append(f'"R" and "X" of line {label} must be numbers in ohm')
        elif line["R"] == 0 and line["X"] == 0:
            errors.append(f"line {label} has zero impedance (R = X = 0)")
        if not endpoints_ok:
            continue
        if line["from"] == line["to"]:
            errors.append(f'line {label} connects node {line["from"]} to itself')
            continue
        neighbours[line["from"]].append(line["to"])
        neighbours[line["to"]].append(line["from"])

    if slack_ids:
        reached = set(slack_ids)
        stack = list(slack_ids)
        while stack:
            for neighbour in neighbours[stack.pop()]:
                if neighbour not in reached:
                    reached.add(neighbour)
                    stack.append(neighbour)
        unreachable = sorted(set(node_ids) - reached)
        if unreachable:
            errors.append(
                f"nodes {unreachable} are not connected to any slack node"
            )

    if S is not None:
        if not isinstance(S, np.ndarray):
            errors.append(f"S must be a numpy.ndarray, not {type(S).__name__}")
        elif S.ndim not in (1, 2):
            errors.append(
                f"S must have shape (number_of_scenarios, number_of_nodes), not {S.shape}"
            )
        elif S.shape[-1] != number_of_nodes:
            errors.append(
                f"S has {S.shape[-1]} columns but the grid has {number_of_nodes} nodes"
            )
        elif not np.all(np.isfinite(S)):
            errors.append("S contains NaN or infinite values")

    return errors


def determine_gridshape(grid):
    """Return (is_feeder, is_radial) for a grid dict.

    A radial grid has no loops; a feeder is a radial grid without junctions.
    """
    number_of_nodes = len(grid["nodes"])
    if len(grid["lines"]) != number_of_nodes - 1:
        return False, False

    degrees = np.zeros(number_of_nodes, dtype=int)
    for line in grid["lines"]:
        degrees[line["from"]] += 1
        degrees[line["to"]] += 1

    is_feeder = bool(np.all(degrees <= 2))
    return is_feeder, True


def is_radial(grid):
    """Return True if the grid has no loops."""
    return determine_gridshape(grid)[1]

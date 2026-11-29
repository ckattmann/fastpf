import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from . import powerflow_methods as pf
from .log import logger, seconds_to_string
from .process_grid import prepare_S, process_grid

_COMMON_DOC = """

    ### Parameters

    `grid`: *dict*, **required**
    > The grid dict, see `fastpf.process_grid` for the format.

    `S`: *numpy array*, **required**
    > Loads in VA, shape (number_of_scenarios, number_of_nodes). Column `i`
    > belongs to node id `i`. Positive real part = consumed active power,
    > negative = feed-in. A 1-D array is treated as a single scenario. Values
    > in slack columns are ignored. `S` is never modified.

    `eps_s_VA`: *float*, *Default: 1.0*
    > Convergence threshold: largest allowed power mismatch at any node in VA.

    `max_iters`: *int*
    > Iteration limit per scenario.

    `num_workers`: *int*, *Default: 1*
    > Number of threads. If >1, the scenarios are split into equal chunks
    > that are solved in parallel. Worth it from a few thousand scenarios.

    ### Returns

    A `fastpf.PowerFlowResult` with the fields

    - `U`: complex128 array, shape (number_of_scenarios, number_of_nodes),
      node voltages in V. Rows of non-converged scenarios are NaN.
    - `all_converged`: bool
    - `iters`: int64 array, iterations per scenario
    - `runtime_s`: float, wall time in seconds including grid processing
    - `converged`: bool array, one entry per scenario

    It also unpacks like the tuple `(U, all_converged, iters, runtime_s)`.

    Raises `fastpf.GridValidationError` if `grid` or `S` is inconsistent.
    """


def _with_common_doc(func):
    func.__doc__ = func.__doc__.rstrip() + _COMMON_DOC
    return func


@dataclass(frozen=True)
class PowerFlowResult:
    """Result of a power flow computation.

    Unpacks like the tuple `(U, all_converged, iters, runtime_s)`.
    """

    U: np.ndarray
    all_converged: bool
    iters: np.ndarray
    runtime_s: float
    converged: np.ndarray
    method: str

    def __iter__(self):
        return iter((self.U, self.all_converged, self.iters, self.runtime_s))

    def __repr__(self):
        number_of_scenarios, number_of_nodes = self.U.shape
        return (
            f"PowerFlowResult(method={self.method!r}, "
            f"scenarios={number_of_scenarios}, nodes={number_of_nodes}, "
            f"converged={int(self.converged.sum())}/{number_of_scenarios}, "
            f"mean_iters={self.iters.mean():.1f}, runtime_s={self.runtime_s:.4f})"
        )


def _parallelize(func, S, num_workers):
    if not isinstance(num_workers, (int, np.integer)) or num_workers < 1:
        raise ValueError(f"num_workers must be an integer >= 1, not {num_workers!r}")

    num_workers = min(num_workers, S.shape[0])
    if num_workers <= 1:
        return func(S)

    borders = np.linspace(0, S.shape[0], num_workers + 1, dtype=int)
    S_chunks = [S[borders[i] : borders[i + 1]] for i in range(num_workers)]

    with threadpool_limits(limits=1, user_api="blas"):
        with ThreadPoolExecutor(num_workers) as pool:
            results = list(pool.map(func, S_chunks))

    U = np.vstack([result[0] for result in results])
    iters = np.hstack([result[1] for result in results])
    return U, iters


def _finish(method, grid_parameters, U_internal, iters, max_iters, starttime):
    converged = iters <= max_iters

    U = np.empty_like(U_internal)
    U[:, grid_parameters["node_order"]] = U_internal
    U[~converged, :] = np.nan

    all_converged = bool(converged.all())
    runtime_s = time.perf_counter() - starttime

    min_voltage_V = np.min(np.abs(U[converged])) if converged.any() else np.nan
    message = (
        f"{method:16s} | {seconds_to_string(runtime_s):>10} | "
        f"{np.mean(iters):6.1f} iters | min |U| = {min_voltage_V:.3f} V"
    )
    if all_converged:
        logger.info(message)
    else:
        logger.warning(
            f"{message} | {int((~converged).sum())} of {converged.size} scenarios did not converge"
        )

    return PowerFlowResult(U, all_converged, iters, runtime_s, converged, method)


@_with_common_doc
def zbusjacobi(grid, S, eps_s_VA=1.0, max_iters=100, num_workers=1):
    """Solve the power flow with the ZBus Jacobi method (recommended default).

    Inverts the reduced admittance matrix once and then needs only one
    matrix-vector product per iteration. Converges in a handful of iterations
    for typical distribution grids and is the fastest method in almost all
    cases. Setup cost and memory grow with number_of_nodes squared (dense
    matrices). Supports any number of slack nodes.
    """
    starttime = time.perf_counter()

    grid_parameters = process_grid(grid, S)
    Zred = np.linalg.inv(grid_parameters["Yred"])
    slack_voltage = grid_parameters["main_slack_voltage"]
    S_red = np.ascontiguousarray(grid_parameters["S"][:, 1:])

    if grid_parameters["numslacks"] == 1:
        func = lambda S_chunk: pf.zbusjacobi(
            Zred, S_chunk, slack_voltage, float(eps_s_VA), max_iters
        )
    else:
        U_additional_slacks = grid_parameters["additional_slack_voltages"]
        eps_u_slack_V = 0.001
        func = lambda S_chunk: pf.zbusjacobi_mslacks(
            Zred,
            S_chunk,
            slack_voltage,
            U_additional_slacks,
            float(eps_s_VA),
            eps_u_slack_V,
            max_iters,
        )

    U, iters = _parallelize(func, S_red, num_workers)
    return _finish("zbusjacobi", grid_parameters, U, iters, max_iters, starttime)


@_with_common_doc
def ybusnewton(grid, S, eps_s_VA=1.0, max_iters=100, num_workers=1):
    """Solve the power flow with the YBus Newton-Raphson method.

    Needs very few iterations (typically 2-4) and is the most robust method
    close to voltage collapse, but every iteration solves a dense linear
    system of size 2 * number_of_nodes. Supports any number of slack nodes.
    """
    starttime = time.perf_counter()

    grid_parameters = process_grid(grid, S)
    Y = grid_parameters["Y"]
    U0 = grid_parameters["u0"]
    m = grid_parameters["numslacks"] - 1

    func = lambda S_chunk: pf.ybusnewton(
        Y, S_chunk, U0, m, float(eps_s_VA), max_iters
    )
    U, iters = _parallelize(func, grid_parameters["S"], num_workers)
    return _finish("ybusnewton", grid_parameters, U, iters, max_iters, starttime)


@_with_common_doc
def ybusjacobi(grid, S, eps_s_VA=1.0, max_iters=20000, num_workers=1):
    """Solve the power flow with the YBus Jacobi method.

    No matrix inversion and very cheap iterations, but usually needs
    thousands of iterations, growing with grid size. Mainly useful as a
    reference. Supports any number of slack nodes.
    """
    starttime = time.perf_counter()

    grid_parameters = process_grid(grid, S)
    Y = grid_parameters["Y_ident"]
    U0 = grid_parameters["u0"]
    numslacks = grid_parameters["numslacks"]

    func = lambda S_chunk: pf.ybusjacobi(
        Y, U0, S_chunk, numslacks, float(eps_s_VA), max_iters
    )
    U, iters = _parallelize(func, grid_parameters["S"], num_workers)
    return _finish("ybusjacobi", grid_parameters, U, iters, max_iters, starttime)


@_with_common_doc
def ybusgaussseidel(
    grid, S, eps_s_VA=1.0, max_iters=10000, acc_factor=1.6, num_workers=1
):
    """Solve the power flow with the YBus Gauss-Seidel method.

    Like YBus Jacobi, but uses updated voltages immediately and
    over-relaxes each update by `acc_factor` (1.0 = plain Gauss-Seidel,
    values up to about 1.9 converge faster on most grids). Needs fewer
    iterations than YBus Jacobi but each one is slower. Supports any number
    of slack nodes.
    """
    starttime = time.perf_counter()

    grid_parameters = process_grid(grid, S)
    Y = grid_parameters["Y_ident"]
    U0 = grid_parameters["u0"]
    numslacks = grid_parameters["numslacks"]

    func = lambda S_chunk: pf.ybusgaussseidel(
        Y, U0, S_chunk, numslacks, float(acc_factor), float(eps_s_VA), max_iters
    )
    U, iters = _parallelize(func, grid_parameters["S"], num_workers)
    return _finish("ybusgaussseidel", grid_parameters, U, iters, max_iters, starttime)


METHODS = {
    "zbusjacobi": zbusjacobi,
    "ybusnewton": ybusnewton,
    "ybusgaussseidel": ybusgaussseidel,
    "ybusjacobi": ybusjacobi,
}


def compare_methods(grid, S, methods=None, **solver_args):
    """Run several methods on the same problem and return their results.

    `methods` is a list of names from `fastpf.METHODS` (default: all four).
    Returns a dict that maps each method name to its `PowerFlowResult`.
    Extra keyword arguments are passed to every solver.
    """
    names = list(METHODS) if methods is None else list(methods)
    unknown = [name for name in names if name not in METHODS]
    if unknown:
        raise ValueError(f"Unknown methods {unknown}, choose from {list(METHODS)}")
    return {name: METHODS[name](grid, S, **solver_args) for name in names}


def line_currents(grid, U):
    """Return the complex line currents in A for solved voltages `U`.

    `U` has shape (number_of_scenarios, number_of_nodes). The result has
    shape (number_of_scenarios, number_of_lines), with columns in the order
    of `grid["lines"]`. Positive direction is from "from" to "to".

    If the grid is modelled with line-to-line voltages and three-phase
    powers, divide the result by sqrt(3) to get conductor currents.
    """
    U = np.atleast_2d(U)
    from_ids = [line["from"] for line in grid["lines"]]
    to_ids = [line["to"] for line in grid["lines"]]
    line_impedances_ohm = np.array(
        [line["R"] + 1j * line["X"] for line in grid["lines"]], dtype=np.complex128
    )
    return (U[:, from_ids] - U[:, to_ids]) / line_impedances_ohm


def slack_powers(grid, U):
    """Return the complex power in VA fed into the grid at every slack node.

    The result has shape (number_of_scenarios, number_of_slacks), with
    columns ordered by slack node id. Summed over the slacks, the real part
    is the total consumption plus the line losses.
    """
    U = np.atleast_2d(U)
    I = line_currents(grid, U)
    slack_ids = sorted(node["id"] for node in grid["nodes"] if node.get("is_slack"))
    S_slack = np.zeros((U.shape[0], len(slack_ids)), dtype=np.complex128)
    for k, slack_id in enumerate(slack_ids):
        for line_index, line in enumerate(grid["lines"]):
            if line["from"] == slack_id:
                S_slack[:, k] += U[:, slack_id] * np.conj(I[:, line_index])
            if line["to"] == slack_id:
                S_slack[:, k] -= U[:, slack_id] * np.conj(I[:, line_index])
    return S_slack

<p align="center">
<img src="https://raw.githubusercontent.com/ckattmann/fastpf/main/docs/fastpf_logo.svg" width="256" alt="fastpf logo"/>
</p>

# fastpf

**Fast AC power flow (load flow) for very many load scenarios on one grid.**

fastpf solves the steady-state power flow of a distribution grid for
thousands to millions of load scenarios in one call: time series, Monte Carlo
studies, hosting-capacity scans. On a 100-node grid a laptop solves about
150,000 scenarios per second on one core.

It is a small Python library (numpy, scipy, numba) that came out of a PhD project
on large-scale power flow computations for distribution grid planning.

```bash
pip install fastpf
```

```python
import fastpf

grid = fastpf.testgrids.feeder(10)
S = fastpf.testloads.random_uniform(grid, max_load_W=5000, number_of_scenarios=10_000)

result = fastpf.zbusjacobi(grid, S)

result.U              # complex node voltages in V, shape (10000, 10)
result.all_converged  # True
```

## When to use it

Use fastpf when **one grid** has to be solved for **many load cases** and the
grid can be described by nodes, lines and one or more fixed-voltage (slack)
nodes.

Use a general tool such as pandapower, PyPSA or OpenDSS instead if you need
any of the following, which fastpf does not model:

- transformers, tap changers, switches, shunts or line capacitance
- voltage-controlled (PV) generator buses; all non-slack nodes are PQ nodes
- unbalanced three-phase computation; fastpf solves a single-phase equivalent
- voltage-dependent loads; all loads are constant power
- optimal power flow, short-circuit or dynamic simulation
- grids with many thousands of nodes; fastpf uses dense matrices, so memory
  grows with the square of the node count

## Input: grid and loads

A grid is a plain, JSON-compatible dict:

```python
grid = {
    "nodes": [
        {"id": 0, "is_slack": True, "slack_voltage": 400.0, "slack_angle": 0.0},
        {"id": 1, "is_slack": False},
        {"id": 2, "is_slack": False},
    ],
    "lines": [
        {"id": 0, "from": 0, "to": 1, "R": 0.0103, "X": 0.004},
        {"id": 1, "from": 1, "to": 2, "R": 0.0103, "X": 0.004},
    ],
}
```

| Key | Meaning | Unit |
| --- | --- | --- |
| `nodes[].id` | Node id. Ids must be exactly `0..n-1`. | |
| `nodes[].is_slack` | `True` for a node with fixed voltage. At least one is required; several are allowed. | |
| `nodes[].slack_voltage` | Voltage magnitude of a slack node | V |
| `nodes[].slack_angle` | Voltage angle of a slack node (optional, default 0) | degrees |
| `lines[].from`, `lines[].to` | Ids of the two nodes the line connects | |
| `lines[].R`, `lines[].X` | Series resistance and reactance of the line | ohm |

Extra keys are ignored, so you can keep names, coordinates or anything else
in the same dict.

Loads are a complex numpy array `S` in **VA** with one row per scenario and
one column per node, `S[scenario, node_id] = P + 1j * Q`:

- positive `P` is consumption, negative `P` is feed-in (e.g. PV)
- columns of slack nodes are ignored
- a 1-D array is treated as a single scenario

To model a balanced three-phase grid, either use line-to-line voltages
(400 V) with three-phase powers, or phase voltages (230 V) with per-phase
powers. Voltages are correct in both cases. With line-to-line voltages,
divide the result of `fastpf.line_currents` by √3 to get conductor currents.

`fastpf.validate_grid(grid, S)` returns a list of all problems in plain
English (empty if the grid is fine). The solvers run the same checks and
raise `fastpf.GridValidationError` (a `ValueError`) listing every problem.

## Output

Every solver returns a `PowerFlowResult`:

| Field | Meaning |
| --- | --- |
| `U` | complex128 array `(number_of_scenarios, number_of_nodes)`, node voltages in V. Column `i` is node id `i`. Rows of scenarios that did not converge are NaN. |
| `all_converged` | `True` if every scenario converged |
| `converged` | bool array, one entry per scenario |
| `iters` | int array, iterations per scenario |
| `runtime_s` | wall time of the call in seconds |

It also unpacks as `U, all_converged, iters, runtime_s = fastpf.zbusjacobi(grid, S)`.

A scenario that does not converge usually has no solution: the load is
beyond what the grid can deliver (voltage collapse).

Helpers for derived quantities:

```python
import numpy as np

voltage_pu = np.abs(result.U) / 400
I = fastpf.line_currents(grid, result.U)        # A, shape (scenarios, lines)
S_slack = fastpf.slack_powers(grid, result.U)   # VA, shape (scenarios, slacks)
losses_W = S_slack.real.sum(axis=1) - S.real.sum(axis=1)
```

## Which method?

All four methods solve the same equations and return the same voltages
within the tolerance. **Use `zbusjacobi` unless you have a reason not to.**

| Function | Method | Typical iterations | Notes |
| --- | --- | --- | --- |
| `fastpf.zbusjacobi` | ZBus Jacobi (fixed-point iteration with the inverted admittance matrix) | 2–6 | Fastest in almost all cases. |
| `fastpf.ybusnewton` | YBus Newton-Raphson | 2–4 | Most robust near voltage collapse. Each iteration solves a dense linear system. |
| `fastpf.ybusgaussseidel` | YBus Gauss-Seidel with acceleration factor | 30–1000 | Reference implementation. |
| `fastpf.ybusjacobi` | YBus Jacobi | 200–10000 | Reference implementation. |

Common parameters:

- `eps_s_VA` (default `1.0`): convergence threshold, the largest allowed
  power mismatch at any node in VA
- `max_iters`: iteration limit per scenario
- `num_workers` (default `1`): number of threads; scenarios are split into
  chunks and solved in parallel

`fastpf.compare_methods(grid, S)` runs all four and returns a dict of results.

## Performance

Measured with `zbusjacobi` on an Apple-silicon laptop, random radial grids,
100,000 scenarios, `eps_s_VA=1`:

| Nodes | 1 thread | 8 threads |
| --- | --- | --- |
| 20 | 0.09 s | 0.06 s |
| 100 | 0.65 s | 0.27 s |
| 300 | 2.4 s | 1.4 s |

The first call of each method in a fresh environment compiles it with numba,
which takes a few seconds. The compiled code is cached on disk, so later
runs start immediately.

Why it is fast:

- The grid is processed once per call, not once per scenario. For ZBus
  Jacobi the admittance matrix is inverted once and each iteration is a
  single matrix-vector product.
- Each scenario starts from the previous solution, which saves iterations
  for time series.
- The iteration loops are compiled with numba and release the GIL, so
  scenarios run in parallel threads.

## More examples

- [`examples/quickstart.py`](examples/quickstart.py): the snippet above as a script
- [`examples/custom_grid.py`](examples/custom_grid.py): hand-built meshed grid, daily load and PV
  profile, voltage band, line currents and losses
- [`examples/compare_methods.py`](examples/compare_methods.py): runtime and iteration count of all methods

Test grids and loads for experiments:

```python
fastpf.testgrids.feeder(10)                       # line of 10 nodes, slack at node 0
fastpf.testgrids.feeder(10, number_of_slacks=2)   # fed from both ends
fastpf.testgrids.radial(50, seed=1)               # random tree
fastpf.testgrids.meshed(50, seed=1)               # random tree plus loops

fastpf.testloads.fixed(grid, load_W=1000 + 200j, number_of_scenarios=5)
fastpf.testloads.random_uniform(grid, max_load_W=5000, number_of_scenarios=1000, seed=0)
```

`fastpf.plot_grid(grid, filename="grid.png")` draws a grid; it needs
`pip install "fastpf[plot]"`.

## For AI agents and tools

- [`llms.txt`](llms.txt) is a compact, complete API reference meant to be
  loaded into a model's context.
- [`AGENTS.md`](AGENTS.md) describes how to work on this repository.
- Every public function has a docstring with units and shapes:
  `help(fastpf.zbusjacobi)`, `help(fastpf.process_grid)`.

## Citing

If you use fastpf in academic work, please cite it. Citation metadata is in
[`CITATION.cff`](CITATION.cff); on GitHub, use "Cite this repository".

## Development

```bash
git clone https://github.com/ckattmann/fastpf
cd fastpf
pip install -e ".[test,plot]"
pytest
```

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).

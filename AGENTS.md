# Working on fastpf

fastpf solves AC power flow for many load scenarios on one grid. To *use*
the library, read `llms.txt` (API reference) and `README.md`. This file is
for changing the code.

## Setup and checks

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test,plot]"
pytest                                      # about 10 s after the first run
for f in examples/*.py; do python "$f"; done
```

The first test run compiles the numba kernels and takes longer.

## Layout

| Path | Contents |
| --- | --- |
| `fastpf/powerflow.py` | Public solver functions, `PowerFlowResult`, threading, `line_currents`, `slack_powers` |
| `fastpf/powerflow_methods.py` | numba kernels, one per method. The only performance-critical code. |
| `fastpf/process_grid.py` | Grid dict -> admittance matrices, node reordering, grid format documentation |
| `fastpf/validation.py` | `validate_grid`, `GridValidationError` |
| `fastpf/testgrids.py`, `fastpf/testloads.py` | Synthetic grids and loads |
| `fastpf/plotting/` | Optional `plot_grid` (matplotlib, networkx) |
| `fastpf/grid_reduction/` | Legacy thesis code for an older grid format (`edges`/`source`/`target`). Not imported, not tested, not shipped. |
| `tests/` | pytest suite; `conftest.py` defines the grids and methods every test is run against |
| `examples/` | Runnable scripts, executed in CI |

## Invariants

- **Sign convention:** `Y` has positive off-diagonal line admittances and the
  negative row sum on the diagonal, so `U * conj(Y @ U)` is the power
  *consumed* at a node. Positive `S` is consumption.
- **Node order:** kernels work in internal order (main slack, other slacks,
  load nodes). `process_grid` returns `node_order`; `_finish` in
  `powerflow.py` maps results back to node ids. Users only ever see node-id
  order.
- **Convergence:** a scenario is non-converged iff `iters > max_iters`.
  Kernels must reset their start voltage after a non-converged scenario.
  `_finish` sets those rows of `U` to NaN.
- **No side effects:** solvers never modify `grid` or `S`; importing fastpf
  prints nothing and changes no global state.
- **Kernels** take C-contiguous complex128 arrays, are decorated with
  `numba.njit(cache=True, nogil=True)`, and must not write to their inputs,
  because chunks run in parallel threads.

## Conventions

- Scalars that are physical quantities carry their unit in the name
  (`eps_s_VA`, `load_W`, `runtime_s`, `line_resistance_ohm`). Arrays use the
  usual symbols (`U` in V, `S` in VA, `Y` in S, `I` in A) with the unit in
  the docstring. Grid dict keys (`R`, `X`, `slack_voltage`, `slack_angle`)
  are a data format and stay as they are.
- Comments are rare and short. Docstrings state shapes and units.
- A change to a solver needs a test that runs against every method and grid
  fixture; all methods must agree with each other and satisfy the power
  balance (`tests/test_powerflow.py`).
- User-visible changes go into `CHANGELOG.md`; keep `README.md` and
  `llms.txt` in sync with the API.

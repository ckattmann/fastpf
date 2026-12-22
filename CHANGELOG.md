# Changelog

## 0.1.0 (unreleased)

First release that installs and imports on current Python. Versions up to
0.0.8 on PyPI were missing the `testgrids` and `testloads` modules and failed
on `import fastpf`.

### Changed
- Requires Python >= 3.10, works with current numpy and numba. Dependencies
  are now numpy, scipy, numba and threadpoolctl.
- The kernels are compiled just-in-time on first use and cached on disk,
  instead of ahead-of-time at import.
- Solvers return a `PowerFlowResult` with named fields. It still unpacks as
  `(U, all_converged, iters, runtime_s)`.
- Rows of `U` for non-converged scenarios are NaN for every method.
- `eps_s` is now `eps_s_VA`; `num_processes` is now `num_workers` and uses
  threads.
- fastpf is silent by default and no longer changes numpy's error state.
  Use `fastpf.set_loglevel("INFO")` to get one log line per call.
- Invalid grids raise `GridValidationError` (a `ValueError`) that lists every
  problem, including disconnected nodes and zero-impedance lines.
- `process_grid` returns matrices in an internal node order given by
  `node_order` instead of `node_swaps`.
- `plot_grid` needs the optional `plot` extra and can save to a file.

### Added
- `fastpf.testgrids` (`feeder`, `radial`, `meshed`) and `fastpf.testloads`
  (`fixed`, `random_uniform`), reproducible via `seed`.
- `fastpf.line_currents`, `fastpf.slack_powers`, `fastpf.METHODS`.
- 1-D load arrays are accepted as a single scenario.

### Fixed
- YBus Jacobi and Gauss-Seidel gave wrong voltages when the slack was not
  node 0 or when slacks had different voltages.
- YBus Newton ignored the voltage angle of additional slack nodes.
- The solvers modified the caller's load array.

### Removed
- `sparse=True`, the backward/forward sweep and relaxation kernels (they
  were not reachable without errors), and the thesis-specific plotting
  helpers. `fastpf.grid_reduction` remains in the repository but uses an
  older grid format and is not part of the package API.

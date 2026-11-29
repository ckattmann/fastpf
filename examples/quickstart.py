"""Solve 10,000 random load scenarios on a 10-node feeder."""

import numpy as np

import fastpf

grid = fastpf.testgrids.feeder(10)
S = fastpf.testloads.random_uniform(
    grid, max_load_W=5000, number_of_scenarios=10_000, seed=0
)

result = fastpf.zbusjacobi(grid, S)

print(result)
print(f"all converged:    {result.all_converged}")
print(f"voltage array:    {result.U.shape} {result.U.dtype}")
print(f"lowest voltage:   {np.abs(result.U).min():.2f} V")

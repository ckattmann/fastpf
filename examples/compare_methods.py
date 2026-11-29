"""Run all four power flow methods on the same problem and compare them."""

import numpy as np

import fastpf

grid = fastpf.testgrids.radial(100)
S = fastpf.testloads.random_uniform(
    grid, max_load_W=2000, number_of_scenarios=1000, seed=0
)

# Warm-up: the first call of each method compiles it (cached on disk afterwards).
fastpf.compare_methods(grid, S[:2])

results = fastpf.compare_methods(grid, S)

U_reference = results["ybusnewton"].U
print(f"{'method':16s} {'runtime':>10s} {'mean iters':>11s} {'max |dU| vs newton':>20s}")
for name, result in results.items():
    deviation_V = np.abs(result.U - U_reference).max()
    print(
        f"{name:16s} {result.runtime_s:9.3f}s {result.iters.mean():11.1f} {deviation_V:18.2e} V"
    )

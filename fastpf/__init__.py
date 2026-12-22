"""Fast power flow for many load scenarios on small to medium grids.

Solves the steady-state AC power flow of a single-phase equivalent network
for thousands to millions of load scenarios at once, with numba-compiled
kernels.

```python
import fastpf

grid = fastpf.testgrids.feeder(10)
S = fastpf.testloads.random_uniform(grid, max_load_W=5000, number_of_scenarios=1000)
result = fastpf.zbusjacobi(grid, S)
result.U  # complex voltages in V, shape (1000, 10)
```

See `fastpf.process_grid` for the grid format and `fastpf.zbusjacobi` for
the solver parameters and the result.
"""

__version__ = "0.1.0"

from . import testgrids
from . import testloads
from .log import logger
from .log import set_loglevel
from .powerflow import METHODS
from .powerflow import PowerFlowResult
from .powerflow import compare_methods
from .powerflow import line_currents
from .powerflow import slack_powers
from .powerflow import ybusgaussseidel
from .powerflow import ybusjacobi
from .powerflow import ybusnewton
from .powerflow import zbusjacobi
from .process_grid import process_grid
from .validation import GridValidationError
from .validation import validate_grid

__all__ = [
    "METHODS",
    "GridValidationError",
    "PowerFlowResult",
    "compare_methods",
    "line_currents",
    "plot_grid",
    "process_grid",
    "set_loglevel",
    "slack_powers",
    "testgrids",
    "testloads",
    "validate_grid",
    "ybusgaussseidel",
    "ybusjacobi",
    "ybusnewton",
    "zbusjacobi",
]


def plot_grid(*args, **kwargs):
    """Plot a grid dict. Needs `pip install fastpf[plot]`. See `fastpf.plotting.plot_grid`."""
    from .plotting import plot_grid as _plot_grid

    return _plot_grid(*args, **kwargs)

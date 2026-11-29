"""Build a grid by hand, solve a daily load profile, check voltage and current limits."""

import numpy as np

import fastpf

# Balanced three-phase 400 V grid: transformer busbar (slack) feeding three
# houses and a PV system on a ring that is closed by line 4. Voltages are
# line-to-line, powers are three-phase totals.
grid = {
    "nodes": [
        {"id": 0, "is_slack": True, "slack_voltage": 400.0, "slack_angle": 0.0},
        {"id": 1, "is_slack": False},
        {"id": 2, "is_slack": False},
        {"id": 3, "is_slack": False},
        {"id": 4, "is_slack": False},
    ],
    "lines": [
        {"id": 0, "from": 0, "to": 1, "R": 0.020, "X": 0.008},
        {"id": 1, "from": 1, "to": 2, "R": 0.031, "X": 0.012},
        {"id": 2, "from": 2, "to": 3, "R": 0.031, "X": 0.012},
        {"id": 3, "from": 3, "to": 4, "R": 0.041, "X": 0.016},
        {"id": 4, "from": 4, "to": 0, "R": 0.062, "X": 0.024},
    ],
}

errors = fastpf.validate_grid(grid)
assert not errors, errors

# One scenario per 15 minutes of a day. Columns are node ids.
# Positive = consumption, negative = feed-in, in VA.
hours = np.arange(96) / 4
household_load_W = 2000 + 6000 * np.exp(-((hours - 19) ** 2) / 4)
pv_feed_in_W = 30_000 * np.clip(np.sin((hours - 6) / 12 * np.pi), 0, None)

S = np.zeros((96, 5), dtype=complex)
S[:, 1] = household_load_W * (1 + 0.2j)
S[:, 2] = household_load_W * (1 + 0.2j)
S[:, 3] = household_load_W * (1 + 0.2j)
S[:, 4] = -pv_feed_in_W

result = fastpf.zbusjacobi(grid, S)
assert result.all_converged

voltage_pu = np.abs(result.U) / 400
line_current_A = np.abs(fastpf.line_currents(grid, result.U)) / np.sqrt(3)
slack_power_W = fastpf.slack_powers(grid, result.U).real[:, 0]
losses_W = slack_power_W - S.real.sum(axis=1)

print(f"voltage range:        {voltage_pu.min():.4f} .. {voltage_pu.max():.4f} pu")
print(f"highest line current: {line_current_A.max():.1f} A in line {line_current_A.max(axis=0).argmax()}")
print(f"peak export to MV:    {-slack_power_W.min() / 1000:.1f} kW at {hours[slack_power_W.argmin()]:.2f} h")
print(f"energy lost in lines: {losses_W.sum() * 0.25 / 1000:.2f} kWh per day")
print(f"scenarios outside +-3 % voltage band: {np.any(np.abs(voltage_pu - 1) > 0.03, axis=1).sum()}")

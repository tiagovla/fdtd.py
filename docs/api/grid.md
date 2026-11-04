# Grid

`Grid` is the simulation domain. It stores the electric and magnetic fields,
sets the time step, and holds the objects, sources, detectors, circuit elements,
and boundaries used by a simulation.

## Create a grid

```python
from fdtd import Grid

grid = Grid(shape=(100, 100, 1), spacing=1e-3)
```

This creates a two-dimensional grid in the *xy* plane. `shape` always has
three entries; use `1` for an inactive axis.

| Argument | Meaning |
| --- | --- |
| `shape` | Cell counts `(Nx, Ny, Nz)`. Each count is a positive integer, and at least one must exceed `1`. |
| `spacing` | Cell width in meters, as one value for all axes or a tuple `(dx, dy, dz)`. |
| `courant_factor` | Fraction of the CFL time-step limit, between `0` and `1`. Defaults to `0.9`. |
| `average_materials` | Average material values at Yee field locations. Defaults to `True`. |

The grid calculates its time step, `dt`, from its spacing, dimensions, and
Courant factor.

## Grid state

| Attribute | Meaning |
| --- | --- |
| `shape` | Number of cells on each axis. |
| `spacing` | Cell widths `(dx, dy, dz)` in meters. |
| `dt` | Duration of one time step, in seconds. |
| `E`, `H` | Electric and magnetic field arrays with shape `(Nx, Ny, Nz, 3)`. The last axis stores `x`, `y`, and `z` components. |
| `current_time_step` | Number of completed steps. |
| `time_passed` | Elapsed simulation time, `current_time_step * dt`. |

## Add components

Add each simulation component with `grid.add(component)`. Supported groups are
[objects](objects.md), [materials](materials.md), [sources](sources.md),
[waveforms](waveforms.md), [detectors](detectors.md), [circuit elements](circuits.md),
and [boundaries](boundaries.md). Components must fit inside the grid. Add them
before advancing the simulation.

Use `grid.remove(component)` to remove a component. After the simulation has
advanced, call `grid.reset()` before adding or removing components.

## Run the simulation

```python
grid.run(n_steps=5000)
```

`run()` advances the fields and updates attached detectors. Set `total_time` in
seconds instead of `n_steps` to choose the duration. By default, another call
continues from the current fields; pass `restart=True` to start from zero.

Use `grid.step()` to advance one step manually. For simulations with detectors,
use `run()` so detector storage is prepared for the requested number of steps.

## Reset and visualize

`grid.reset()` clears the fields, time counters, and recorded detector data while
keeping the configured components. Use `grid.plot_geometry()` to inspect the
objects and components placed in the domain. Plotting requires the optional
`plot` extra (`pip install fdtd.py[plot]`).

## Method reference

The detailed signatures and docstrings are available below. Undocumented
implementation fields are omitted from this list.

::: fdtd.Grid
    options:
      members:
        - add
        - remove
        - run
        - step
        - reset
        - plot_geometry
      show_if_no_docstring: false
      show_root_heading: false

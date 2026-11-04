# Detectors

Detectors record a field or voltage over a selected region. Add them to the
grid before calling `grid.run()`; the run length determines their storage size.

| Detector | Records |
| --- | --- |
| `EFieldDetector` | Electric-field component. |
| `HFieldDetector` | Magnetic-field component. |
| `VoltageDetector` | Voltage across the selected region. |

Common options:

| Option | Meaning |
| --- | --- |
| Bounds | Minimum and maximum `x`, `y`, and `z` coordinates in meters. |
| `direction` | Component or integration direction. |
| `sample_interval` | Record every Nth time step; defaults to `1`. |
| `reduction` | Keep the full region (`None`), or reduce it with `mean` or `sum`. |
| `interpolate` | Interpolate field samples to grid nodes; defaults to `False`. |

Read recorded values from `detector.captured` and their sample times from
`detector.time`. Use `detector.plot()` to plot a trace; plotting requires the
optional `plot` extra (`pip install fdtd.py[plot]`).

## Electric field

::: fdtd.EFieldDetector
    options:
      members: false
      show_if_no_docstring: false
      show_root_heading: false

## Magnetic field

::: fdtd.HFieldDetector
    options:
      members: false
      show_if_no_docstring: false
      show_root_heading: false

## Voltage

Voltage detectors integrate the electric field along the selected direction.

::: fdtd.VoltageDetector
    options:
      members: false
      show_if_no_docstring: false
      show_root_heading: false

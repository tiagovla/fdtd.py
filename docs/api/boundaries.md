# Boundaries

Boundaries set how fields behave at the edge of the grid. Use periodic
boundaries to repeat a structure or CPML to absorb outgoing waves.

## Periodic

Set one or more axis flags to `True` to connect opposite faces. A periodic
boundary cannot share an axis with CPML.

::: fdtd.PeriodicBoundary
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

## Bloch-periodic

Bloch-periodic boundaries add a phase shift when fields cross a repeated cell.
`b_vec` is the wave vector, in radians per meter.

::: fdtd.PeriodicBlochBoundary
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

## CPML

CPML absorbs waves in selected outer slabs. `thickness` is measured in cells;
by default, both faces of each active axis are selected.

::: fdtd.CPMLBoundary
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

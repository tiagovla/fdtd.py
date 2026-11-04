# Objects

Objects define where materials occupy the grid. Their coordinates are in
meters; add each object to the grid with `grid.add(object)`. Materials are
documented separately on the [Materials](materials.md) page.

## Brick

A brick fills the rectangular region between its minimum and maximum coordinates.

::: fdtd.Brick
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

## Sphere

A sphere is defined by its center and radius.

::: fdtd.Sphere
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

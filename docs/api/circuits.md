# Circuit elements

Circuit elements connect lumped electrical models to electric-field edges.
Define their bounds in meters and add them to the grid. The update equations
and coupling coefficients are developed in the [theory note](../theory/index.md).

## Resistor

`resistance` is measured in ohms.

::: fdtd.Resistor
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

## Capacitor

`capacitance` is measured in farads.

::: fdtd.Capacitor
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

## Inductor

`inductance` is measured in henries; `resistance` is its series resistance in
ohms.

::: fdtd.Inductor
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

## Diode

The diode uses a Shockley junction model with optional series resistance.
`saturation_current` is in amperes, `temperature` in kelvin, and `polarity` is
`1` or `-1`.

::: fdtd.Diode
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

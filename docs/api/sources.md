# Sources

Sources drive fields, currents, voltages, or incident plane waves. Add each
source to the grid before running the simulation. Built-in time functions are
listed separately on the [Waveforms](waveforms.md) page.

## Box sources

Box sources use six bounds in meters and a callable `waveform`.

| Source | What it drives |
| --- | --- |
| `EFieldSource` | Electric field in the selected region. |
| `ImpressedElectricCurrentSource` | Impressed electric current. |
| `ImpressedMagneticCurrentSource` | Impressed magnetic current. |
| `VoltageSource` | Voltage across a region, with an internal resistance. |

The `direction` argument selects the field component; it defaults to `z`.
`VoltageSource.resistance` sets its internal resistance and defaults to 50 Ω.

### Electric field

::: fdtd.EFieldSource
    options:
      members: false
      show_if_no_docstring: false
      show_docstring_parameters: false
      show_root_heading: false

### Impressed electric current

::: fdtd.ImpressedElectricCurrentSource
    options:
      members: false
      show_if_no_docstring: false
      show_docstring_parameters: false
      show_root_heading: false

### Impressed magnetic current

::: fdtd.ImpressedMagneticCurrentSource
    options:
      members: false
      show_if_no_docstring: false
      show_docstring_parameters: false
      show_root_heading: false

### Voltage

::: fdtd.VoltageSource
    options:
      members: false
      show_if_no_docstring: false
      show_docstring_parameters: false
      show_root_heading: false

## Plane waves

Plane-wave sources define incident fields for scattering and total-field
simulations. Their detailed options appear with each class.

### Plane wave

::: fdtd.PlaneWave
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

### Scattered field

::: fdtd.ScatteredFieldSource
    options:
      members: false
      show_if_no_docstring: false
      show_root_heading: false

### Total-field/scattered-field

::: fdtd.TFSFSource
    options:
      members: false
      show_if_no_docstring: false
      show_root_heading: false

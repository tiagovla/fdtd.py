# Materials

Materials describe the electromagnetic properties assigned to grid cells by
[objects](objects.md). Relative permittivity and permeability are dimensionless.
Electric conductivity uses S/m; magnetic conductivity uses Ω/m.

```python
from fdtd import Material

glass = Material(name="glass", eps_r=4.5)
```

Material names must be unique. Retrieve a registered material with
`Material["glass"]` or `Material.from_name("glass")`.

## Material parameters

::: fdtd.Material
    options:
      members:
        - __init__
        - from_name
        - load
      show_if_no_docstring: false
      show_root_heading: false

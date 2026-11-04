# Waveforms

A waveform is a callable time function passed to a source's `waveform`
argument. It returns the source amplitude at the requested time; it is not
added to the grid separately.

```python
from fdtd import SineWaveform

waveform = SineWaveform(frequency=1e9)
amplitude = waveform(0.25e-9)
```

## Gaussian pulse

The Gaussian waveform is centered at `t_0`, with width `tau` and the requested
amplitude.

::: fdtd.GaussianWaveform
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

## Sine wave

The sine waveform uses frequency in hertz, with optional phase offset and amplitude.

::: fdtd.SineWaveform
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

## Step

The step waveform changes from zero to its amplitude at `t_0`.

::: fdtd.StepWaveform
    options:
      members:
        - __init__
      show_if_no_docstring: false
      show_root_heading: false

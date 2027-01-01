"""Pure functions holding the math of diffusion processes and objectives.

The functions are grouped by process family, each in its own module with its
own ``__all__``:

- :mod:`dlmkit.functional.masked`: masked (absorbing-state) diffusion only.
- :mod:`dlmkit.functional.interpolating`: the discrete family of masked
  and uniform diffusion.
- :mod:`dlmkit.functional.uniform`: uniform diffusion only.
- :mod:`dlmkit.functional.gaussian`: Gaussian diffusion.
- :mod:`dlmkit.functional.remasking`: the steps of the published generation
  routines of LLaDA and Dream (masked diffusion).
- :mod:`dlmkit.functional.block`: the attention structures and the two-stream
  input of block diffusion.
- :mod:`dlmkit.functional.policy`: the advantages and losses of group-based
  policy optimization, whatever the process.

This package itself exports only what belongs to no family: categorical
sampling, the end-of-sequence rule of variable-length output (``eos_end``),
the entropy-bounded acceptance of a denoising step
(``entropy_bound_accept``) and the Newton-Schulz iteration of the Muon
update.
"""

from dlmkit.functional._categorical import (
    sample_categorical,
    sample_exponential_race,
)
from dlmkit.functional._entropy_bound import entropy_bound_accept
from dlmkit.functional._newton_schulz import newton_schulz
from dlmkit.functional._stopping import eos_end

__all__ = [
    "entropy_bound_accept",
    "eos_end",
    "newton_schulz",
    "sample_categorical",
    "sample_exponential_race",
]

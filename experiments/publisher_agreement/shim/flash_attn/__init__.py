"""A CPU stand-in for the parts of flash-attn that the publishers' networks
import (put ``shim/`` first on ``PYTHONPATH``). Nothing here is flash-attn's
CUDA code.

- ``flash_attn.layers.rotary`` is flash-attn's own file at v2.7.4.post1,
  read from the user's copy (``layers/rotary.py`` says how) and run
  unedited; only its import of the Triton kernel resolves to the stub
  below. Its pure-PyTorch ``apply_rotary_emb_torch`` is what Duo's
  non-causal block calls.
- ``flash_attn.ops.triton.rotary.apply_rotary`` raises: the Triton kernel
  is not available on the CPU, so any call that needs it fails loudly.
- ``flash_attn.flash_attn_interface.flash_attn_varlen_qkvpacked_func``
  raises unless ``kernels.py`` (imported after this package) installs the
  SDPA-based replacement described there.
"""

from . import flash_attn_interface, layers  # noqa: F401

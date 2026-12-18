"""flash-attn's own ``flash_attn/layers/rotary.py``, loaded from the user's
copy of flash-attn at v2.7.4.post1 (not included here).

``FLASH_ATTN_ROTARY`` names that file (for example
``<flash-attention clone>/flash_attn/layers/rotary.py`` at tag
``v2.7.4.post1``). It is executed as this module, unedited; its import of
the Triton kernel resolves to the stub in ``flash_attn.ops.triton.rotary``.
"""

import os
from pathlib import Path

_SOURCE = Path(os.environ["FLASH_ATTN_ROTARY"])
exec(compile(_SOURCE.read_text(), str(_SOURCE), "exec"))

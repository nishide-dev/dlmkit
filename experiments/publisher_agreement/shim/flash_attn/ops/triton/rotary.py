def apply_rotary(*args, **kwargs):
    raise NotImplementedError(
        "flash-attn's Triton rotary kernel is not available on the CPU"
    )

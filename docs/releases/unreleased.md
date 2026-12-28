Changes on `main` since DLMKit 0.4.0 that no release contains yet. At the next release this file becomes the note of that version.

## Changed

- **Breaking: three private modules are folded into the files of their models.** `dlmkit.models.dream._network_call`, `dlmkit.models.flung._network_call` and `dlmkit.models.llada._rotary` no longer exist; what they held is in `modeling_dream.py`, `modeling_flung.py` and `modeling_llada.py` of the same packages, with the code unchanged. The public names, the parameter names and the outputs do not change. Importing the old modules fails; there is no alias. A whole `FlungModel` pickled with 0.4.0 (`torch.save(model)`) no longer loads (`ModuleNotFoundError`), because the pickle records the old module of the model's layers; a small `DreamModel`, and a small `LLaDAModelLM` with `exact_attention_kernel=False`, pickled with 0.4.0 still load (with the default `exact_attention_kernel=True`, 0.4.0 cannot pickle a `LLaDAModelLM`). Whole-model pickles are not meant to be read by another version: use `save_pretrained`, whose directories are unaffected.

## Fixed

- **`ELF` refuses to read its referenced encoder into offloaded weights.** With a `device_map` that puts weights of the `encoder` on the disk, `ELF.from_pretrained` returned a model that counted its encoder as loaded, and `encode` failed with `KeyError`. With the encoder's weights offloaded to CPU memory before the reading (simulated on the CPU, not run on a GPU), `encode` returned wrong values without an error. Both now raise `IncompatibleComponentsError` when the encoder is read, also for a model that would only sample. Keep `encoder` on the device the model runs on. An encoder saved with the model (no `encoder_source`) is not affected.

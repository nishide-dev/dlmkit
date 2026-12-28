Changes on `main` since DLMKit 0.4.0 that no release contains yet. At the next release this file becomes the note of that version.

## Changed

- **Breaking: three private modules are folded into the files of their models.** `dlmkit.models.dream._network_call`, `dlmkit.models.flung._network_call` and `dlmkit.models.llada._rotary` no longer exist; what they held is in `modeling_dream.py`, `modeling_flung.py` and `modeling_llada.py` of the same packages, with the code unchanged. The public names, the parameter names and the outputs do not change. Importing the old modules fails; there is no alias. A whole `FlungModel` pickled with 0.4.0 (`torch.save(model)`) no longer loads (`ModuleNotFoundError`), because the pickle records the old module of the model's layers; a small `DreamModel`, and a small `LLaDAModelLM` with `exact_attention_kernel=False`, pickled with 0.4.0 still load (with the default `exact_attention_kernel=True`, 0.4.0 cannot pickle a `LLaDAModelLM`). Whole-model pickles are not meant to be read by another version: use `save_pretrained`, whose directories are unaffected.

## Fixed

- **`EmbeddingDiffusionModel` accepts an explicit `attn_implementation="sdpa"`.** Building it, loading it with `from_pretrained` and `set_attn_implementation` raised `ValueError` for `"sdpa"`, the implementation it uses by default, because its embedding table did not declare it. The outputs are those of the default, and other implementations are still refused.

Changes on `main` since DLMKit 0.1.0 that no release contains yet. At the next release this file becomes the note of that version.

## Added

- `load_published` reads four more published models into the existing ports: `llada-1.5` (`GSAI-ML/LLaDA-1.5`, LLaDA's network) and `diffucoder-7b-base`, `diffucoder-7b-instruct`, `diffucoder-7b-cpgrpo` (`apple/DiffuCoder-7B-*`, Dream's network), each pinned to a full commit of its repository. Their network code is the same file as that of the port's sibling and their `config.json` differs from the sibling's only in fields the converter ignores.
- The preset `diffucoder_config()`: the model of `dream_config()` with the default sampler `DreamSampler(eps=1e-12)`. DiffuCoder's copy of Dream's routine `diffusion_generate` ends its time grid at `1e-12` whatever `eps` it is given; this is the only change of behaviour from Dream's routine.

## Validation

- The Base weights `GSAI-ML/LLaDA-8B-Base` and `Dream-org/Dream-v0-Base-7B`, configured in 0.1.0 but not checked, and the new `GSAI-ML/LLaDA-1.5` and `apple/DiffuCoder-7B-cpGRPO`, were downloaded and checked against the publishers' networks and routines run with their pinned transformers versions: see `docs/validation.md` for the inputs, environments and results. `diffucoder-7b-base` and `diffucoder-7b-instruct` were compared by files only (same network code, configuration differing in ignored fields); their weights were not downloaded.
- The opt-in real-weight tests (marker `published_ports`) now cover six models; with `DLMKIT_PORT_WEIGHTS` set, each of them must be present.

## Known limitations

- DiffuCoder's weights are under the Apple Machine Learning Research Model License (non-commercial research only). DLMKit does not distribute weights; users of these weights follow that licence.

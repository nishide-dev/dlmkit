"""Builds the publisher's MDLM sampler from its public script with the
settings of ReMDM's Table 1 and the substitutions listed below
(kuleshov-group/remdm at f830d65, scripts/mdlm.sh), for g2_step.py and
g3_sample.py. Nothing here asserts how the paper's numbers were produced.
Shared so that both use one construction.

What is the publisher's, unchanged: the Hydra configuration (configs/ of the
clone, composed with the overrides of scripts/mdlm.sh), the tokenizer
(``dataloader.get_tokenizer``), the ``Diffusion`` class with its DiT
backbone, ``forward``, ``_subs_parameterization``, ``_ddpm_caching_update``,
``_sample``, ``restore_model_and_sample`` and ``_sample_categorical``.

What differs from running ``python -m main`` with scripts/mdlm.sh, and why:
- ``sampling.steps=128`` (Table 1's column T = 128; the file in the
  repository says 1024).
- main.py is not imported: it imports ``mauve`` and, in ``sample_eval``,
  loads the OpenWebText validation split for MAUVE after sampling. Its four
  OmegaConf resolvers are registered here as main.py registers them.
- ``models.dimamba`` is replaced by an empty module before ``models`` is
  imported: it imports ``mamba_ssm`` and ``causal_conv1d`` (CUDA packages
  not installed), and the DiT backbone does not use it.
- Weights (``weights="hf"``, the default): the published Hugging Face
  checkpoint ``kuleshov-group/mdlm-owt`` at d0958fa (the one DLMKit's
  registered run used), loaded into the ``dit`` backbone by key (every key
  of the file is ``backbone.<name>`` of this class), with the moving average
  switched off (``eval.disable_ema``), because the file holds one set of
  weights. scripts/mdlm.sh instead loads ``mdlm.ckpt`` from the MDLM
  authors' Google Drive with ``Diffusion.load_from_checkpoint`` and samples
  with its moving-average weights; whether those equal the Hugging Face
  weights is not established here. ``weights=<path to mdlm.ckpt>`` does
  exactly what main.py does with that file.
- The model is moved to ``cuda`` explicitly.

Nothing here reaches the network: Hugging Face is used offline from its
cache (``HF_HUB_OFFLINE``), and the files are found by repository and
revision.
"""

import hashlib
import os
import pathlib
import sys
import types

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

# The user's clone of kuleshov-group/remdm at f830d65 (not included here).
REMDM = pathlib.Path(os.environ["REMDM_CODE"])

WEIGHTS_REPOSITORY = "kuleshov-group/mdlm-owt"
WEIGHTS_REVISION = "d0958fa851335ece6c15260ce0025f030673c0fb"
WEIGHTS_SHA256 = "47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4"

# scripts/mdlm.sh, with sampling.steps for Table 1's T = 128.
MDLM_SH_OVERRIDES = [
    "mode=sample_eval",
    "loader.batch_size=1",
    "loader.eval_batch_size=1",
    "eval.perplexity_batch_size=1",
    "data=openwebtext-split",
    "model=small",
    "parameterization=subs",
    "backbone=dit",
    "model.length=1024",
    "time_conditioning=false",
    "T=0",
    "sampling.steps=128",
    "seed=1",
    "sampling.num_sample_batches=5000",
    "sampling.nucleus_p=0.9",
    "sampling.sampler=mdlm",
]


def _import_publisher():
    if str(REMDM) not in sys.path:
        sys.path.insert(0, str(REMDM))
    sys.modules.setdefault("models.dimamba", types.ModuleType("models.dimamba"))
    import omegaconf

    # main.py's resolvers.
    for name, function in (
        ("cwd", os.getcwd),
        ("device_count", torch.cuda.device_count),
        ("eval", eval),
        ("div_up", lambda x, y: (x + y - 1) // y),
    ):
        if not omegaconf.OmegaConf.has_resolver(name):
            omegaconf.OmegaConf.register_new_resolver(name, function)
    import dataloader
    import diffusion

    return dataloader, diffusion


def compose_config(extra_overrides=()):
    import hydra

    with hydra.initialize_config_dir(
        config_dir=str(REMDM / "configs"), version_base=None
    ):
        return hydra.compose(
            config_name="config", overrides=MDLM_SH_OVERRIDES + list(extra_overrides)
        )


def _hf_weights() -> dict:
    import huggingface_hub
    import safetensors.torch

    path = huggingface_hub.hf_hub_download(
        WEIGHTS_REPOSITORY,
        "model.safetensors",
        revision=WEIGHTS_REVISION,
        local_files_only=True,
    )
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHTS_SHA256:
        raise ValueError("the cached mdlm-owt weights are not the pinned file")
    return safetensors.torch.load_file(path)


def build(device: torch.device, weights: str = "hf", extra_overrides=()):
    """The publisher's model, tokenizer and modules on ``device``."""
    dataloader, diffusion = _import_publisher()
    if weights == "hf":
        config = compose_config([*list(extra_overrides), "eval.disable_ema=true"])
        tokenizer = dataloader.get_tokenizer(config)
        model = diffusion.Diffusion(config, tokenizer=tokenizer)
        state = _hf_weights()
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or any(key.startswith("backbone.") for key in missing):
            raise ValueError(
                f"weights do not fit: missing {missing}, unexpected {unexpected}"
            )
    else:
        config = compose_config(
            [*list(extra_overrides), f"eval.checkpoint_path={weights}"]
        )
        tokenizer = dataloader.get_tokenizer(config)
        model = diffusion.Diffusion.load_from_checkpoint(
            config.eval.checkpoint_path, tokenizer=tokenizer, config=config
        )
    model.gen_ppl_metric.reset()
    # The moving average is switched off when the configuration asks for it,
    # as main.generate_samples does before sampling.
    if config.eval.disable_ema:
        model.ema = None
    model = model.to(device)
    return model, tokenizer, config, diffusion


def environment(device: torch.device) -> dict:
    """Versions and the GPU model (no host, path or device index)."""
    import importlib.metadata

    versions = {}
    for name in ("torch", "transformers", "lightning", "flash-attn", "triton"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    record = {"versions": versions, "device_type": device.type}
    if device.type == "cuda":
        record["gpu"] = torch.cuda.get_device_name(device)
        record["cuda"] = torch.version.cuda
    return record

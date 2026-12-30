# Security policy

## Supported versions

DLMKit is before 1.0. Only the latest release gets security fixes, in a new
release; fixes are not backported to earlier ones.

## Reporting a vulnerability

Report it privately through GitHub: on the
[Security tab](https://github.com/nishide-dev/dlmkit/security) of the
repository, choose "Report a vulnerability". Please do not open a public issue
or pull request for it. Say which version is affected, how to reproduce the
problem and what an attacker gains. There is no guaranteed response time.

## What DLMKit does and does not protect against

DLMKit is a library that runs with your privileges. It reads checkpoints with
transformers, safetensors and torch, and adds no sandbox, scan or restriction
of its own to what they do.

- **Published models.** No publisher's code runs when DLMKit's own classes read a
  supported checkpoint. Once `dlmkit.models` is imported, `AutoModel` uses these
  classes, with exceptions: for DiffusionGemma it uses transformers' class, and
  DLMKit's is loaded by its own `from_pretrained`; `sedd-small` and ELF-B are
  read by `convert_checkpoint`. DLMKit never sets `trust_remote_code` for you.
- **Custom code.** For any other checkpoint, and for tokenizers, transformers'
  mechanism applies unchanged: if you pass `trust_remote_code=True`, or approve
  its prompt, code from the checkpoint runs with your privileges. Read it
  first.
- **Pickle files.** `convert_checkpoint` reads the two published checkpoints
  that are pickles with `torch.load(weights_only=True)`, and relies on torch for
  that restriction. Which other files are read, and how, is decided by
  transformers, or by Lightning when a run is resumed. Prefer safetensors, and
  load checkpoints only from sources you trust.
- **Datasets and evaluation tasks.** Trust these inputs too. DLMKit passes your
  options on to `datasets.load_dataset`, which reads the files; the releases
  checked, 5.1.0 and 5.2.0, refuse dataset loading scripts. A task of
  lm-evaluation-harness can hold Python code, which the harness (0.4.13) runs
  when it loads or scores the task; it asks for confirmation only for tasks
  marked as unsafe.
- **The response cache of lm-evaluation-harness.** The optional extra `lm-eval`
  (alias `eval`) installs `sqlitedict`, which the harness (0.4.13) uses for its
  response cache (`use_cache`). sqlitedict up to 2.1.0 unpickles the entries it
  reads, so a cache file written by an attacker can run code (CVE-2024-35515).
  DLMKit does not turn this cache on, and `HarnessLM` refuses it with an error
  before any stored response is read. If you use the cache with another model of
  the harness, point it only at cache files that you created and that nobody you
  do not trust can write to (the file and its directory).
- **Where files come from.** `from_pretrained` does not check that the files are
  the ones you expect. Pass `revision=` with a commit to pin them.

## Scope

In scope are flaws in this repository's own code, for example:

- code from a checkpoint or a dataset that runs through DLMKit although you did
  not allow remote code;
- a Hub token or other secret that DLMKit exposes;
- a flaw in the repository's workflows that lets others change a release or the
  documentation site.

Not in scope:

- what code does after you allowed it to run, as above;
- flaws in transformers, torch, safetensors, huggingface_hub or another
  dependency: report them to that project, and here too if DLMKit's use of it is
  what exposes the flaw;
- a file that only makes loading fail or use too much memory or time;
- what a model generates, and the content of published weights and datasets.

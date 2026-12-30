Changes on `main` since DLMKit 0.5.1 that no release contains yet. At the next release this file becomes the note of that version.

## Fixed

- The numerical checks in the appendix of [The mathematics of discrete diffusion](https://github.com/nishide-dev/dlmkit/blob/main/docs/discrete-diffusion.md#appendix-a-numerical-checks) could fail with the CPU build of torch and several threads, because the first multi-threaded `exp` or `log` of a process can lose accuracy in Intel MKL. The script now makes a one-element call first, and the text says why. The library's code is unchanged.
- `to_config`, `from_config` and `register` work for a component whose constructor takes no arguments (such as `SoftmaxParameterization`) after a module compiled with `torch.compile` has run in the process. torch then replaces `nn.Module.__init__`, and the registry took the replacement for a constructor with `*args`: `to_config` raised `ComponentConfigError`, and the record of an evaluation held that error's name in place of the component's configuration. The metrics were not affected.

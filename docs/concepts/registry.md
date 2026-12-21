# Registry

Components can be rebuilt from a registered name and JSON-valued arguments (`dlmkit.registry`). The composed model holds its weightless components in this form in its configuration (`config.json`). The registry does not use transformers and deals in plain dicts, so it can be nested inside a `PreTrainedConfig`.

A process written to its configuration and rebuilt from it, then used to corrupt a sequence:

```python
import torch
from dlmkit import processes, registry, schedules

process = processes.MaskedDiffusion(
    schedules.LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id=3
)

# Every component is written to a configuration by its registered name and
# arguments, and rebuilt from it. Names are unique within a kind of component
# (the objective "elf" and the sampler "elf" are two components), so the
# configuration is read with its kind.
config = process.to_config()
assert config["type"] == "masked" and config["schedule"]["type"] == "log_linear"
rebuilt = registry.from_config(config, kind=processes.GenerativeProcess)
assert rebuilt.to_config() == config
assert processes.GenerativeProcess.from_config(config).to_config() == config

# Random functions take an explicit generator; t = 0 is data, t = 1 is noise.
x0 = torch.tensor([[0, 1, 2, 1]])
noisy = process.corrupt(
    x0, torch.tensor([0.5]), generator=torch.Generator().manual_seed(0)
)
print(noisy.state.x)
```

- Names exist per kind of component: the objective `elf` and the sampler `elf` are different names. The kind is determined by the base class of the registered class that directly inherits `dlmkit.registry.Component` (`GenerativeProcess`, `InterpolatingSchedule`, `GaussianSchedule`, `TimeSampler`, `TimeGrid`, `Parameterization`, `Objective`, `Sampler`; a user class that directly inherits `Component` is itself a new kind). Subclasses at any depth belong to the kind of their base. A class that does not derive from `Component`, and a class that belongs to two kinds (one with two bases that directly inherit `Component`), raise `TypeError` at registration.
- `@register("name")` registers a class under its kind. If the name is already registered to another class within the same kind, registration raises `ValueError`, unless the new class is a redefinition of the registered one (see the next item). The same class cannot be registered under another name either.
- Built-in names are reserved within their kind from the start: the registry holds, without importing them, a table of the kinds, the names and the subpackages that register them (a kind is written as the full name of its base class). Registering a class from outside the built-in subpackages under a built-in name of the same kind raises `ValueError`, whether before or after the built-in one is imported. In another kind, a built-in name can be registered.
- A redefinition replaces the registration: the name builds the new class from then on, and the old class is no longer registered. A redefinition is another class with the same `__module__` and `__qualname__` as the class registered under the name, which is what re-running a notebook cell, reloading a module with `importlib.reload`, or calling again a function that defines the class produces. Matching by module and qualified name, rather than refusing, lets a researcher edit a component in a notebook and register it again.
  - The two classes cannot be told apart by name, so a class defined in `__main__` and a local class (`make.<locals>.Local`) defined twice by the same function are also redefinitions; so is a second class of the same name in one module or one function, which rebinds that name.
  - Components of the old class are not written: `to_config` raises a `ComponentConfigError` that says the class was redefined (also when such a component is nested in an argument), because a configuration written from one would be read back as the new class, which may take other arguments or compute something else.
  - So a model that still holds a component of the old class refuses `save_pretrained` (nothing is written) and `swap` with another component of the old class (nothing changes). The error says what to do: build the component again from the current class and pass it to `model.swap(...)`, after which the model saves and `from_pretrained` builds the new class. A function that defines and registers a class makes a redefinition at every call, so a model holding an instance from an earlier call is refused in the same way.
  - A configuration recorded before the redefinition (a model's `config.sampler`, say) holds only a name and arguments, and builds the new class. `OldClass.from_config(...)` raises a `ComponentConfigError` that says the class was redefined.
  - Other code that holds the old class (an `isinstance` check against it in a user's component) keeps it; the registry does not track it.
- The contract for registered classes: every constructor argument is held in an attribute of the same name, as a value from which the constructor rebuilds the same behaviour (the value as passed, or a normalised value the constructor accepts with the same meaning: an `int` for an integer-like value, the default component filled in for `None`). Every constructor argument must be passable by keyword. A class with positional-only arguments, `*args`, `**kwargs` or an argument named `type` raises `TypeError` at registration.
- `to_config(component)` returns `{"type": "name", **arguments}`, reading the arguments from the attributes with the names of the constructor arguments. So defaults filled in at construction (such as the time distribution of `MDLMObjective()`) are also written with their values, and the meaning of a saved component does not change even if the library's defaults change later. One exception (since 0.2.5) keeps configurations written before an argument existed unchanged: a class may list, in a class attribute `_config_omitted_defaults` (a tuple of names, read from the class itself and not from its bases; checked at registration), arguments added later whose default keeps the earlier behaviour. Such an argument is not written while it has its default (the same value of the same type; the default must be `None`, a `bool`, an `int` or a `str`), and a configuration without it is read with that default, so that default must never change: every configuration that omits the argument, written before or after it was added, would silently change meaning. Tests pin the defaults of the listed arguments and the reading of a configuration without them. `UniformTimeSampler` and `ClippedUniformTimeSampler` list `permute_strata` (default `False`). `MDLMObjective` lists `cart_p` (default `None`). `LLaDASampler` lists `confidence_eos_token_id` (default `None`).
- The format is recursive and unambiguous.
  - A mapping with a `"type"` key is always a component configuration, at any depth. So a plain-mapping argument with a `"type"` key raises `ComponentConfigError` when the configuration is written (a class whose default contains one raises `TypeError` at registration).
  - Components can be arguments themselves, or sit at any depth inside lists, tuples and plain mappings of arguments; they are written and rebuilt as nested configurations.
  - Other values are JSON values only (`None`, `bool`, `int`, finite `float`, `str`, lists, mappings with string keys); anything else (tensors, infinities or NaN, bytes) raises `ComponentConfigError` both on writing and on reading. Lists and tuples are written as lists and rebuilt as lists.
- `from_config(config, kind=None)` builds a component. The JSON form of a configuration (`{"type": name, ...}`) does not state the kind, because the kind is determined by the configuration's position.
  - Given `kind` (the kind's base class or a subclass of it), the name is looked up within that kind. The composed model looks up `process`, `parameterization` and `objective` in their own kinds, and `default_sampler` in the sampler kind.
  - Without `kind`, all kinds are searched: a name held by only one kind builds that component, and a name held by several kinds raises `ComponentConfigError` (which points to building from the kind, as in `Sampler.from_config(...)`, or to passing `kind=`).
  - A nested configuration is looked up within the kind that the type annotation of that constructor argument indicates, when it indicates a component kind (a component class or a union of them, `None` excluded) (`time_sampler` of `MDLMObjective` is `TimeSampler`). A name of another kind is rejected with a `ComponentConfigError` that names the expected kind, even if only one kind holds it, and a name held by several of the indicated kinds is rejected as ambiguous. Only that argument's annotation is evaluated (it can be used even when the annotations of other arguments cannot be resolved).
  - When the annotation is missing, cannot be resolved or does not indicate a component kind (`Any`, `object`, a type that is not a component), the kind is unknown, so all kinds are searched: a name held by only one kind is built and left to the constructor, and a name held by several kinds is rejected. The built-in names held by several kinds are `elf` and `block_diffusion` (objective and sampler) and `uniform` (process and time distribution). So an argument of a user component that takes a time distribution is annotated `TimeSampler` (or `TimeSampler | None`); without the annotation, reading a saved `{"type": "uniform"}` raises this exception.
  - An unknown name, an unknown argument, a missing argument and a value the constructor rejected raise a `ComponentConfigError` that names the component and the argument (with the constructor's exception as its cause).
  - Built-in names can be looked up even if their subpackage has not been imported (it is imported on the first lookup). User components can be looked up after the module that registers them has been imported.
- The old names of renamed built-in components (the samplers `elf_sampler`, `llada_sampler`, `dream_sampler`, and the time distributions `uniform_time`, `logit_normal_time`, `discrete_time`) are not accepted: they raise a `ComponentConfigError` that gives the new name. The old names are reserved within their kind, and user classes cannot be registered under them either (`ValueError`). A saved configuration with an old name (such as `sampler` in `config.json`) stops with this exception rather than silently building another class.
- `registered()` returns a dict from each kind's base class to the dict of that kind's names and classes (`registered()[Sampler]["elf"]`).
- Registration and name resolution are guarded by a reentrant lock. The import of a built-in subpackage happens outside the lock (registrations inside that import take the lock), and the lookup takes the lock afterwards. The lock protects the registry's tables, not a check followed by a save, so components must not be registered while another thread saves a model.
- The components' base classes (`GenerativeProcess`, the schedules, `TimeSampler`, `TimeGrid`, `Parameterization`, `Objective`, `Sampler`) also have `to_config()` and `from_config()` as methods. `GenerativeProcess.from_config(...)` looks the name up within the process kind, and a concrete class, as in `MaskedDiffusion.from_config(...)`, rejects a result that is not of that class.

Built-in names:

- Processes: `masked`, `uniform`, `gaussian`.
- Schedules: `log_linear`, `cosine_gaussian`, `linear_gaussian`.
- Time distributions: `uniform`, `clipped_uniform`, `logit_normal`, `logit_normal_mixture`, `discrete`.
- Time grids: `linear_time_grid`.
- Parameterizations: `subs`, `softmax`, `log_score`, `x0`, `velocity`.
- Objectives: `mdlm`, `d3pm`, `score_entropy`, `gaussian_x0`, `gaussian_cross_entropy`, `elf`, `block_diffusion`.
- Samplers: `masked_ancestral`, `confidence_unmasking`, `block_diffusion`, `interpolating_ancestral`, `analytic_score`, `gaussian_ancestral`, `gaussian_ode`, `elf`, `flung`, `llada`, `dream`, `nemotron_diffusion`, `diffusion_gemma`, `remdm` ([Samplers](samplers.md)).

## Registration contract (components and tasks)

For authors of extensions, the two registries (components' `dlmkit.registry.register` and evaluation tasks' `dlmkit.evaluation.register_task`) share one contract.

- One name per class. Registering the same class under the same name again does nothing. A redefinition of the registered class (another class with the same `__module__` and `__qualname__`, as re-running a notebook cell produces) replaces it, and the old class is no longer registered. A name held by any other class, and a class already registered under another name, are rejected with `ValueError` (aliases cannot be made). A subclass is a different class, so it is registered under its own name (a component's `to_config` writes only the registered class itself, and does not write a subclass under its parent's name).
- A name is a non-empty string; otherwise `TypeError`. Built-in names are reserved, and registering a class from outside the built-in modules under one of them raises `ValueError` (component names are per kind, so the reservation is per kind too).
- Looking up an unknown name raises `ValueError` (for components' `from_config`, its subclass `ComponentConfigError`; for tasks' `task_class` and `make_task`, `ValueError`). Names can be looked up after the registering module has been imported.
- Registration and name resolution are guarded by a reentrant lock.

# CustomFunction does not subclass torch.autograd.Function

`tad_mctc.autograd._function.CustomFunction` is a plain Python base class that synthesizes paired `_full` and `_reverse` `torch.autograd.Function` classes in `__init_subclass__` rather than subclassing `torch.autograd.Function` itself. We chose this shape because TorchDynamo's `AutogradFunctionVariable.call_method` intercepts `.apply()` directly on `torch.autograd.Function` subclasses and bypasses any Python override, making it impossible to route compiled calls to a reverse-only twin (working around the `"Unsupported custom jvp"` limitation of PyTorch, up to 2.16) or apply compiled forward-mode guards and input `.view_as(...)` aliases in one place.

## Considered Options

- **Subclass `torch.autograd.Function` and override `apply`**: rejected because Dynamo bypasses the Python override and still fails on custom `jvp` methods while gradients are recorded.
- **Standalone wrapper object (`adapt_function` → `AdaptedFunction`)**: rejected because it introduces a second abstraction and an extra `UserDefinedObjectVariable.__call__` indirection for Dynamo to trace on older PyTorch versions without improving caller readability over a single plain base class.

## Consequences

- `isinstance(cls, type) and issubclass(cls, torch.autograd.Function)` is `False` for `CustomFunction` subclasses; PyTorch autograd interacts exclusively with the synthesized `cls._full` and `cls._reverse` classes.
- `NodeFunction` can compose directly with `CustomFunction` by synthesizing a `CustomFunction` subclass in `_flat_function`, sharing all compile and `nested_jvp` behavior without duplicating workarounds.

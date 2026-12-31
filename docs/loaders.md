# Data loaders

Extensible loaders for gravitational-wave injection campaigns and GWTC posterior
samples.

`kokab_core.data` reads the two datasets a population analysis starts from, the
parameter-estimation samples of a catalogue of events and the injections of a
sensitivity campaign, into plain [NumPy](https://numpy.org) arrays. A loader is a
validated [Pydantic](https://docs.pydantic.dev) configuration, which can be written
to JSON and read back, and a `load()` that does the reading. Priors are handled when
the configuration says so and never otherwise.

```python
from kokab_core import data

injections = data.LVKInjectionLoader(
    file="injections.hdf5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
).load()

catalog = data.GWTCLoader(
    files=["GW150914.h5"],
    parameters=["mass_1_source", "mass_ratio", "redshift"],
).load()

print(injections.samples.shape, catalog["GW150914"].samples.shape)
```

## Where to go next

- [Getting started](getting_started.md): loading an injection campaign and a
  catalogue, and what comes back.
- [Configuration](configuration.md): the Pydantic models, JSON files, and what each
  setting does.
- [Priors](priors.md): what a configured prior is, exactly, and what is done with it.
- [Extending the loaders](extending.md): the architecture, a custom injection loader,
  a custom catalogue loader, and registering them.
- [Design notes](design.md): why the loaders are laid out as they are.

## The pieces

| Piece | What it is |
|---|---|
| [Loaders and the registry](api/loaders.md) | `Loader`, `LoaderConfig`, and the registry that names loaders. |
| [Injections](api/injections.md) | `LVKInjectionLoader` and the base every injection loader shares; `InjectionSet`, what they return. |
| [GWTC catalogues](api/gwtc.md) | `GWTCLoader` and the base every catalogue loader shares; `EventPosterior` and `Catalog`. |
| [Priors](api/priors.md) | `PriorConfig`, and the densities moved between coordinates. |
| [Tables](api/tables.md) | Named columns, however a file stores them. |
| [Errors](api/errors.md) | What is raised, and when. |

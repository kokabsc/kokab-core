# Kokab-Core

```{image} assets/kokab-core-logo-on-light.svg
:alt: Kokab-Core
:class: kokab-core-logo
```

The generic functionality shared across the packages of the Kokab Scientific
Collaboration, in [JAX](https://docs.jax.dev) and
[Equinox](https://docs.kidger.site/equinox/).

A package of the collaboration takes from here what is not its own to write: the
constraints, bijections and distributions its models are built from, a cosmology, the
names of a compact binary's parameters, the loaders of the released data, the HDF5
serialization and the log of a run.

```python
import jax

from kokab_core.bijections import Exp
from kokab_core.distributions import Normal, TransformedDistribution

# A log-normal, written as a normal carried through the exponential.
log_normal = TransformedDistribution(Normal(0.0, 1.0), Exp())

draws = log_normal.sample(jax.random.key(0), (1000,))
print(draws.shape, log_normal.log_prob(draws).shape, log_normal.support)
```

## Where to start

- [Installation](installation.md): from the repository or from a checkout.
- [Data loaders](loaders.md): reading injection campaigns and GWTC posterior samples.
- [Development](development.md): the tests, the benchmarks and this site.
- The API Reference, the last group of the navigation: one page a module, the
  docstrings as they are written.

## The modules

| Module | What it holds |
| --- | --- |
| [`kokab_core.constraints`](api/constraints.md) | Predicates with an `event_dim`, the one number every batch and event split is read off |
| [`kokab_core.bijections`](api/bijections.md) | Maps whose `forward` and `inverse` return a value and a log-determinant |
| [`kokab_core.distributions`](api/distributions.md) | Densities over arrays with a draw, and their wrappers |
| [`kokab_core.cosmology`](api/cosmology.md) | A flat cosmology and the Planck parameter sets |
| [`kokab_core.data`](loaders.md) | Loaders for injection campaigns and GWTC posterior samples |
| [`kokab_core.parameters`](api/parameters.md) | The names of the parameters of a compact binary |
| [`kokab_core.coordinates`](api/coordinates.md) | Changes between mass and spin coordinates |
| [`kokab_core.constants`](api/constants.md) | Physical constants |
| [`kokab_core.serialization`](api/serialization.md) | `Serializable`, and the HDF5 helpers |
| [`kokab_core.log`](api/log.md) | `run_log`, the log file and the terminal lines of a run |
| [`kokab_core.utils`](api/utils.md) | Format-free helpers |

```{toctree}
:hidden:

installation
development
```

```{toctree}
:hidden:
:caption: Data loaders

loaders
getting_started
configuration
priors
extending
design
```

```{toctree}
:hidden:
:caption: API Reference

api/constraints
api/bijections
api/distributions
api/cosmology
api/parameters
api/coordinates
api/constants
api/serialization
api/log
api/utils
```

```{toctree}
:hidden:
:caption: API Reference: data

api/loaders
api/injections
api/gwtc
api/priors
api/tables
api/errors
```

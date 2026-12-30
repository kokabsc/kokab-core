# kokab_core

The generic functionality shared across the packages of the Kokab Scientific
Collaboration, in [JAX](https://docs.jax.dev) and
[Equinox](https://docs.kidger.site/equinox/).

| Module | What it holds |
| --- | --- |
| `kokab_core.constraints` | Predicates with an `event_dim`, the one number every batch and event split is read off |
| `kokab_core.bijections` | Maps whose `forward` and `inverse` return a value and a log-determinant |
| `kokab_core.distributions` | Densities over arrays with a draw, and their wrappers |
| `kokab_core.cosmology` | A flat cosmology and the Planck parameter sets |
| `kokab_core.data` | Loaders for injection campaigns and GWTC posterior samples |
| `kokab_core.parameters` | The names of the parameters of a compact binary |
| `kokab_core.coordinates` | Changes between mass and spin coordinates |
| `kokab_core.constants` | Physical constants |
| `kokab_core.serialization` | `Serializable`, and every HDF5 helper |
| `kokab_core.log` | `run_log`, the log file and the terminal lines of a run |
| `kokab_core.utils` | Format-free helpers |

The docstrings are the documentation.

## Install

From a checkout, with [uv](https://docs.astral.sh/uv/), on Python 3.12 or later. The extra picks
the JAX accelerator: `cpu`, `cuda12`, `cuda13` or `tpu`.

```bash
git clone git@github.com:kokabsc/kokab_core.git
cd kokab_core
uv sync --extra cpu
```

## A package built on this one

Logs through this package's sinks once it has asked to, where it is imported:

```python
from kokab_core import log

log.admit("mypackage", __version__)
```

The log is configured by the environment: `KOKAB_CORE_LOG_LEVEL`, `KOKAB_CORE_LOG_DIR`,
`KOKAB_CORE_LOG_FILE` and `KOKAB_CORE_DEBUG`. `KOKAB_CORE_DEFAULT_COSMOLOGY` names the
default cosmology.

## Development

```bash
uv sync --extra cpu --group dev --group test
uv run pytest tests
prek run --all-files
```

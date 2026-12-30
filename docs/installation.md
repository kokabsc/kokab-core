# Installation

kokab_core.data is a module of [kokab_core][repo], `kokab_core.data`, and is installed with it. It
is no longer a package of its own on PyPI. kokab_core supports **Python 3.14**; what
the loaders themselves need of it is `numpy`, `h5py` and `pydantic`.

## From the repository

```bash
pip install git+https://github.com/kokabsc/kokab_core.git
```

## From a checkout

With [uv][uv]. The extra picks the JAX accelerator: `cpu`, `cuda12`, `cuda13` or `tpu`.

```bash
git clone https://github.com/kokabsc/kokab_core.git
cd kokab_core
uv sync --extra cpu --group test
```

To check what was installed:

```bash
uv run python -c "from kokab_core import data; print(data.__version__)"
```

The tests, the benchmarks and the build of this site are on the
[Development](development.md) page.

[repo]: https://github.com/kokabsc/kokab_core
[uv]: https://docs.astral.sh/uv/

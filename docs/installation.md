# Installation

Kokab-Core is installed from its [repository][repo]; it is not on PyPI. It supports
**Python 3.12** and later.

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
uv run python -c "import kokab_core; print(kokab_core.__version__)"
```

The tests, the benchmarks and the build of this site are on the
[Development](development.md) page.

[repo]: https://github.com/kokabsc/kokab_core
[uv]: https://docs.astral.sh/uv/

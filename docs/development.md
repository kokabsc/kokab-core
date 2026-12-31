# Development

How to work on kokab_core.data itself: the tests, the benchmarks and this site. kokab_core.data is the
module `kokab_core.data`, and everything here is run from a checkout of
[kokab_core][repo], set up as on the [Installation](installation.md) page. The hooks,
the continuous integration and the releases are kokab_core's.

## Tests

```bash
uv run pytest tests/data
uv run pytest tests/data/test_priors.py -k chi_eff
```

The suite writes its own small synthetic files with `tests/data/synthetic.py`, into pytest's
temporary directories, and touches no network: no released file is downloaded. The
fixtures that write them are in `tests/data/conftest.py`. pytest is configured in
`pyproject.toml`, where a warning raised during a test is an error.

The tests are under `tests/data/`, one module for each part of the package:

| Module | What it tests |
|---|---|
| `test_config.py` | Pydantic validation and JSON configuration. |
| `test_injections.py` | The injection loaders, on small synthetic campaigns. |
| `test_gwtc.py` | The GWTC loaders, on small synthetic event files. |
| `test_priors.py` | Prior evaluation: closed forms, Jacobians, and Monte Carlo checks. |
| `test_tables.py` | Tables of named columns, and reading them from HDF5. |
| `test_extensibility.py` | That a new loader is a subclass and a decorator, and nothing else is edited. |
| `test_docs.py` | That the examples of this site run. |

### The examples of the documentation

`tests/data/test_docs.py` executes every block of a page of `docs/` that is fenced as
`python`: in order, in one namespace per page, and in an empty working directory. The
files a page's examples read are written first by the test, from the `_FILES` table
at its head, so a page that reads a new file needs a line there. A block that is illustration and
not meant to run is written as a `{code-block} python` directive, which is
highlighted the same and is not executed.

```bash
uv run pytest tests/data/test_docs.py
```

## Benchmarks

The benchmarks are under `benchmarks/` and use
[pytest-benchmark](https://pytest-benchmark.readthedocs.io). They time what a user
waits for, on synthetic files written once a session and never timed:

| Module | What it times |
|---|---|
| `test_bench_injections.py` | Loading an injection campaign of 200,000 injections: alone, with the draw density, with a spin marginalised, and in the mixture layout. |
| `test_bench_gwtc.py` | Loading a catalogue of 8 events of 20,000 samples: alone, thinned, with the prior attached, with the prior resampled; and stacking it. |
| `test_bench_priors.py` | The prior densities and the cosmology, away from any file. |

```bash
uv sync --inexact --group bench
mkdir -p .benchmarks
benchmarks/run.sh .venv/bin/python .benchmarks/local.json
```

`benchmarks/run.sh` takes the Python to time and the file to write. The script is there to make two
runs comparable on a noisy machine: it pins the run to one CPU where `taskset`
exists, holds the numerical libraries to one thread, puts the files the loaders read
in memory where `/dev/shm` exists, turns the garbage collector off, warms each
benchmark up, and runs at least 15 rounds of each.

## Building the documentation

The site is [Sphinx](https://www.sphinx-doc.org), with the pages written in Markdown
and read by [MyST](https://myst-parser.readthedocs.io). Its configuration is
`docs/conf.py`.

```bash
uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html
```

builds it into `docs/_build/html`; open `docs/_build/html/index.html`.

`-W` makes a warning an error, and the configuration is nit-picky: a reference or a
link that names nothing fails the build. `--keep-going` reports every warning before
it does.

To serve the site locally and have it rebuilt whenever a page changes:

```bash
uv run --group docs sphinx-autobuild docs docs/_build/html
```

The pages of the API Reference, under `docs/api/`, are written by hand and short:
each names the modules and classes of one part of the package in `automodule` and
`autoclass` directives, and autodoc fills them in from the docstrings, which are
numpydoc. The build imports the package to read them, so it needs the package's own
dependencies beside the `docs` group. A new public class is added to the page of its
part; a new module of functions gets a page, and a line in the toctree of
`docs/index.md`. The extensions under `docs/_ext/` are this repository's own.

[repo]: https://github.com/kokabsc/kokab_core

"""The documentation's examples run.

Every block fenced as ```` ```python ```` in a page is executed, in order, in one
namespace per page and in an empty working directory. A block that is illustration and
not meant to run is written as a ```` ```{code-block} python ```` directive.
"""

import re
from pathlib import Path

import pytest

from kokab_core.data.loader import _LOADERS
from tests.data.synthetic import write_gwtc_event, write_lvk_injections


DOCS = Path(__file__).parents[2] / "docs"
PAGES = sorted(
    path
    for path in DOCS.glob("*.md")
    if re.search(r"^```python$", path.read_text(), re.M)
)


def _getting_started() -> None:
    write_lvk_injections("injections.hdf5", n=5000, seed=0)
    for i, event in enumerate(["GW150914", "GW190521_074359", "GW200115_042309"]):
        write_gwtc_event(
            f"IGWN-GWTC3p0-v1-{event}_PEDataRelease.h5", n=800 + 200 * i, seed=i
        )


def _configuration() -> None:
    write_lvk_injections("injections.hdf5", n=5000, seed=0)
    write_gwtc_event("GW150914.h5", n=800, seed=0)
    write_gwtc_event("GW190521_074359.h5", n=900, seed=1)


def _priors() -> None:
    write_lvk_injections("injections.hdf5", n=20000, seed=0)
    write_gwtc_event("GW150914.h5", n=20000, seed=0)


def _index() -> None:
    write_lvk_injections("injections.hdf5")
    write_gwtc_event("GW150914.h5")


#: The files a page's examples read, written into the working directory before them.
_FILES = {
    "loaders.md": _index,
    "getting_started.md": _getting_started,
    "configuration.md": _configuration,
    "priors.md": _priors,
}
_BLOCK = re.compile(r"^```python\n(.*?)^```$", re.M | re.S)


def test_the_pages_with_examples_are_found():
    assert {
        "index.md",
        "loaders.md",
        "getting_started.md",
        "configuration.md",
        "extending.md",
    } <= {page.name for page in PAGES}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_examples_run(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _FILES.get(page.name, lambda: None)()
    registered = dict(_LOADERS)
    namespace: dict = {"__name__": f"docs_{page.stem}"}
    try:
        for number, block in enumerate(_BLOCK.findall(page.read_text()), start=1):
            try:
                exec(compile(block, f"{page.name}[block {number}]", "exec"), namespace)
            except Exception as error:
                raise AssertionError(
                    f"block {number} of {page.name} failed: {error!r}\n{block}"
                ) from error
    finally:
        _LOADERS.clear()
        _LOADERS.update(registered)

ENV_VARS        := RAYON_NUM_THREADS=2 UV_CONCURRENT_INSTALLS=2 UV_CONCURRENT_DOWNLOADS=4
PIP             := pip
UV              := uv
TARGET          := kokab_core
PIP_FLAGS       ?=
EXTRA           ?=
GROUP           ?=

comma := ,
empty :=
space := $(empty) $(empty)

EXTRA_FLAGS     := $(if $(EXTRA),$(addprefix --extra ,$(subst $(comma),$(space),$(EXTRA))))
GROUP_FLAGS     := $(if $(GROUP),$(addprefix --group ,$(subst $(comma),$(space),$(GROUP))))
PIP_FLAGS_LIST  := $(subst $(comma),$(space),$(PIP_FLAGS))

.DEFAULT_GOAL   := help
.PHONY: all install uninstall cache_clean help test docs docs-serve check-uv

install: uninstall check-uv
	KOKAB_CORE_DEV_BUILD=1 $(ENV_VARS) $(UV) $(PIP) install . \
		$(PIP_FLAGS_LIST) -r pyproject.toml \
		$(EXTRA_FLAGS) $(GROUP_FLAGS)

uninstall: check-uv
	@$(UV) $(PIP) uninstall $(TARGET) 2>/dev/null || true

cache_clean: check-uv
	$(UV) cache clean

test: check-uv
	$(UV) run --no-sync pytest tests

# autodoc imports the package to read its docstrings, so the build needs the
# package's own dependencies beside the `docs` group; `-W` makes a warning -- a
# reference that names nothing -- an error.
docs: check-uv
	$(UV) run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html

docs-serve: check-uv
	$(UV) run --group docs sphinx-autobuild docs docs/_build/html

check-uv:
	@command -v $(UV) >/dev/null 2>&1 || { echo >&2 "Error: $(UV) is not installed."; exit 1; }

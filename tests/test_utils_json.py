# Copyright 2023 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the JSON helpers every CLI uses to read its four configuration files.

The two file helpers exist to funnel every failure mode into a single ``ValueError``, so
the interesting assertions here are about what they *convert*, not what they let
through.
"""

import json

import pytest

from kokab_core.utils import write_json


def test_write_json_round_trips(tmp_path):
    path = str(tmp_path / "cfg.json")
    content = {"a": 1, "b": [1.0, 2.0], "c": {"d": "e"}, "f": None, "g": True}

    write_json(path, content)

    with open(path) as f:
        assert json.load(f) == content


def test_write_json_is_indented(tmp_path):
    """The dumps are meant to be edited by hand, so they are pretty-printed."""
    path = tmp_path / "cfg.json"

    write_json(str(path), {"a": {"b": 1}})

    assert path.read_text().splitlines()[1].startswith("    ")


def test_write_json_unserializable_raises_value_error(tmp_path):
    with pytest.raises(ValueError, match="Error writing configuration"):
        write_json(str(tmp_path / "cfg.json"), {"a": object()})


def test_write_json_missing_directory_raises_value_error(tmp_path):
    with pytest.raises(ValueError, match="Error writing configuration"):
        write_json(str(tmp_path / "absent" / "cfg.json"), {"a": 1})

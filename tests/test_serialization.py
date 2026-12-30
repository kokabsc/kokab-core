# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import h5py
import numpy as np
import pytest

from kokab_core.distributions import Distribution, Normal
from kokab_core.serialization import (
    append_to_dataset,
    append_to_sequence,
    open_sequence,
    read_attrs,
    read_dataset,
    read_integers_attr,
    read_sequence,
    sequence_group,
    sequence_length,
    write_dataset,
    write_integers_attr,
    write_sequence,
)


def group(tmp_path, name: str = "file.h5") -> h5py.Group:
    """One open file to write into, closed by the test that opened it."""
    return h5py.File(str(tmp_path / name), "w").require_group("/thing")


def write_model(model, parent, name) -> None:
    model.serialize(parent, name)


def test_a_dataset_arrived_at_a_piece_at_a_time_is_the_whole_of_it(tmp_path) -> None:
    """Three appends and one write leave the same dataset behind."""
    g = group(tmp_path)
    whole = np.arange(9, dtype=np.float32).reshape(3, 3)

    for start in range(3):
        append_to_dataset(g, "pieces", whole[start : start + 1], start=start)
    write_dataset(g, "whole", whole)

    np.testing.assert_array_equal(read_dataset(g, "pieces"), whole)
    np.testing.assert_array_equal(read_dataset(g, "pieces"), read_dataset(g, "whole"))
    assert g["pieces"].dtype == whole.dtype


def test_an_appended_dataset_grows_rather_than_being_replaced(tmp_path) -> None:
    """The point of appending: the dataset is unbounded and is written in place, so a
    trace extended a thousand times leaves one dataset rather than a thousand.
    """
    g = group(tmp_path)

    append_to_dataset(g, "losses", np.zeros(4, dtype=np.float32), start=0)
    first = g["losses"].id.get_offset()
    for start in range(4, 40, 4):
        append_to_dataset(g, "losses", np.full(4, start, dtype=np.float32), start=start)

    assert g["losses"].maxshape == (None,)
    assert g["losses"].shape == (40,)
    # Nothing was deleted and recreated, so the dataset's header never moved.
    assert g["losses"].id.get_offset() == first


def test_appending_over_something_that_is_not_a_dataset_says_so(tmp_path) -> None:
    g = group(tmp_path)
    g.require_group("losses")
    with pytest.raises(ValueError, match="not a dataset"):
        append_to_dataset(g, "losses", np.zeros(1), start=0)


def test_a_sequence_appended_to_is_a_sequence_written_whole(tmp_path) -> None:
    """The incremental half of a sequence and the all-at-once half agree."""
    g = group(tmp_path)
    models = (Normal(1.0, 2.0), Normal(3.0, 4.0), Normal(5.0, 6.0))

    open_sequence(g, "streamed")
    for index, model in enumerate(models):
        append_to_sequence(g, "streamed", index, model, write_model)
    write_sequence(g, "held", models, write_model)

    assert sequence_length(g, "streamed") == sequence_length(g, "held") == 3
    read = read_sequence(g, "streamed", Distribution.deserialize)
    assert [float(m.loc) for m in read] == [1.0, 3.0, 5.0]


def test_a_sequence_is_as_long_as_what_it_holds_after_every_append(tmp_path) -> None:
    """What a reader sees partway through: the length never claims a member that is not
    there, which is what makes a killed run readable.
    """
    g = group(tmp_path)
    open_sequence(g, "draws")
    assert sequence_length(g, "draws") == 0

    for index in range(3):
        append_to_sequence(g, "draws", index, Normal(float(index), 1.0), write_model)
        assert sequence_length(g, "draws") == index + 1
        assert set(sequence_group(g, "draws")) == {str(i) for i in range(index + 1)}


def test_an_append_out_of_order_is_refused(tmp_path) -> None:
    """The index is asked for rather than worked out, so a caller whose thinning has
    come apart from the file is told.
    """
    g = group(tmp_path)
    open_sequence(g, "draws")
    append_to_sequence(g, "draws", 0, Normal(0.0, 1.0), write_model)

    with pytest.raises(ValueError, match="holds 1 members, so the next one is number"):
        append_to_sequence(g, "draws", 7, Normal(1.0, 1.0), write_model)
    assert sequence_length(g, "draws") == 1


def test_opening_a_sequence_replaces_what_was_there(tmp_path) -> None:
    g = group(tmp_path)
    write_sequence(g, "draws", (Normal(0.0, 1.0), Normal(1.0, 1.0)), write_model)

    open_sequence(g, "draws")

    assert sequence_length(g, "draws") == 0
    assert set(sequence_group(g, "draws")) == set()


@pytest.mark.parametrize(
    ("name", "match"),
    [("missing", "has no 'missing' subgroup"), ("data", "rather than a group")],
)
def test_a_sequence_that_is_not_there_says_so(tmp_path, name, match) -> None:
    g = group(tmp_path)
    write_dataset(g, "data", np.zeros(3))
    with pytest.raises(ValueError, match=match):
        sequence_length(g, name)


# ---------------------------------------------------------------------------
# A setting that is one integer, a row of them, or a table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [7, (3, 2, 4), ((5, 6), (7, 8)), (np.int64(3), np.int32(2))],
    ids=["one", "a-row", "a-table", "numpy"],
)
def test_integers_come_back_as_they_were_written(tmp_path, value) -> None:
    g = group(tmp_path)
    write_integers_attr(g, "counts", value)

    read = read_integers_attr(read_attrs(g), "counts", g)

    assert read == value
    assert isinstance(read, int) or all(isinstance(row, (int, tuple)) for row in read)
    # One number is the number it is, as a file from before it could be several holds.
    assert isinstance(g.attrs["counts"], str) != isinstance(value, int)
    g.file.close()


@pytest.mark.parametrize("value", [2.5, True, "seven", (3, 2.5), ((3, True),), None])
def test_what_is_not_integers_is_neither_written_nor_read(tmp_path, value) -> None:
    g = group(tmp_path)
    with pytest.raises(ValueError, match="neither an integer nor rows of them"):
        write_integers_attr(g, "counts", value)
    with pytest.raises(ValueError, match="neither an integer nor rows of them"):
        read_integers_attr({"counts": value}, "counts", g)
    with pytest.raises(ValueError, match="has no 'counts' attribute"):
        read_integers_attr({}, "counts", g)
    g.file.close()

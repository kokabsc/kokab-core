# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import enum

import numpy as np
import pytest

import kokab_core
from kokab_core.parameters import Parameters


#: One member and the string it stands for, picked because both spellings of a mass
#: exist and telling them apart is the whole point of having names at all.
CASES = [
    (Parameters.REDSHIFT, "redshift"),
    (Parameters.PRIMARY_MASS_DETECTED, "mass_1"),
    (Parameters.PRIMARY_MASS_SOURCE, "mass_1_source"),
    (Parameters.LOG_PRIMARY_MASS_SOURCE, "log_mass_1_source"),
    (Parameters.EFFECTIVE_SPIN, "chi_eff"),
    (Parameters.POLARIZATION_ANGLE, "psi"),
]


@pytest.mark.parametrize("member,spelling", CASES)
def test_a_member_is_its_string(member: Parameters, spelling: str) -> None:
    """It goes wherever a name goes, because it is one.

    Nothing downstream is taught what an enum is: the point of the ``str`` mixin is that
    a member can be handed to code that has never heard of this class.
    """
    assert isinstance(member, str)
    assert member == spelling
    assert spelling == member
    assert member in (spelling,)
    assert (spelling, "other").index(member) == 0
    assert member.upper() == spelling.upper()


@pytest.mark.parametrize("member,spelling", CASES)
def test_a_member_and_its_spelling_are_one_key(
    member: Parameters, spelling: str
) -> None:
    """Hashing by value is what makes the two interchangeable as keys.

    A dictionary written by whoever holds the member has to be readable by whoever holds
    the string, and the other way round; a set of both has one element in it. The same
    property is what lets an estimator built with members share a compiled function with
    one built with strings, its names being part of the treedef.
    """
    assert hash(member) == hash(spelling)
    assert {member: 1}[spelling] == 1
    assert {spelling: 2}[member] == 2
    assert len({member, spelling}) == 1


@pytest.mark.parametrize("member,spelling", CASES)
def test_str_is_the_value_and_not_the_member(member: Parameters, spelling: str) -> None:
    """``str()`` of a ``str``-mixin enum is ``Parameters.REDSHIFT`` without help.

    That string is what would reach an error message, a log line, or a column header
    built by formatting, so this is the one of the three methods that changes behaviour
    rather than writing down what the mixin already does.
    """
    assert str(member) == spelling
    assert f"{member}" == spelling
    assert "".join([member, ""]) == spelling


@pytest.mark.parametrize("member,spelling", CASES)
def test_something_that_is_not_its_string_is_not_equal(
    member: Parameters, spelling: str
) -> None:
    """And is unequal rather than an error, whatever it is."""
    assert member != spelling + "_source_frame"
    assert member != 3
    assert member is not None
    assert member != Parameters.TOTAL_MASS


def test_every_name_is_spelled_once() -> None:
    """``@enum.unique``: two names for one column is not a statement anyone means.

    A repeated value would become a silent alias, and the two members would be one with
    one of the names lost -- which is the failure this vocabulary exists to prevent,
    arriving through the vocabulary itself.
    """
    values = [member.value for member in Parameters]

    assert len(values) == len(set(values))
    assert len(Parameters.__members__) == len(values), "no aliases"
    for member in Parameters:
        assert Parameters(member.value) is member
        assert isinstance(member.value, str) and member.value


def test_a_duplicate_value_is_refused() -> None:
    """The decorator is on the class, so this is what it is doing there."""
    with pytest.raises(ValueError, match="duplicate values"):

        @enum.unique
        class _Twice(str, enum.Enum):
            ONE = "redshift"
            AGAIN = "redshift"


def test_a_member_survives_the_bytes_column_a_file_holds() -> None:
    """A caller writes its input names as an ``S`` column, and reads them back as
    ``str``.

    So a member has to encode as its value and come back equal to itself, or a network's
    input list would round-trip into something that no longer names anything.
    """
    names = [Parameters.PRIMARY_MASS_SOURCE, Parameters.REDSHIFT]
    column = np.array(names, dtype="S")

    assert list(column) == [b"mass_1_source", b"redshift"]
    assert list(column.astype(str)) == names


def test_it_is_reachable_from_the_top_level() -> None:
    """Importing ``kokab_core`` brings the vocabulary with it."""
    assert kokab_core.parameters.Parameters is Parameters

# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import dataclasses
import pathlib
from collections.abc import Callable

import equinox as eqx
import h5py
import jax
import numpy as np
import pytest
from conftest import BijectionCase, ChainCase
from jax import numpy as jnp, random as jrd
from jaxtyping import Array
from numpy.testing import assert_allclose

from kokab_core import bijections, constraints
from kokab_core.bijections import (
    Bijection,
    Box,
    Chain,
    Exp,
    Power,
    ScalarAffine,
    ScalarLoc,
    ScalarScale,
    Sigmoid,
    Tanh,
)
from kokab_core.distributions import Normal
from kokab_core.serialization import read_constraint, write_constraint


RTOL = 1e-6
ATOL = 1e-6


def assert_same_bijection(written: Bijection, read: Bijection, value: Array) -> None:
    r"""Fails unless ``read`` is the bijection ``written`` is, in every way.

    The parameters are compared, and so is what the bijection does with them: two
    bijections that take the same value to the same value, at the same log-determinant
    and in both directions, are the same map whatever route the parameters took to get
    there. Both are checked because either can hold while the other does not -- a
    parameter written to the wrong dataset name is caught by the first, and a network
    whose weights were re-initialised rather than read by the second.
    """
    assert type(read) is type(written)
    assert eqx.tree_equal(written, read)

    for forward in (True, False):
        expected = written.forward(value) if forward else written.inverse(value)
        got = read.forward(value) if forward else read.inverse(value)
        for e, g in zip(expected, got):
            assert_allclose(np.asarray(g), np.asarray(e), rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------


def test_round_trip(bijection_case: BijectionCase, tmp_path: pathlib.Path):
    """Every bijection of ``BIJECTIONS`` survives a write and a read."""
    b = bijection_case.build()
    value = bijection_case.sample(jrd.PRNGKey(0), (16,))
    path = str(tmp_path / "bijection.h5")

    b.serialize(path, "bijection")

    assert_same_bijection(b, Bijection.deserialize(path, "bijection"), value)


def test_chain_round_trip(chain_case: ChainCase, tmp_path: pathlib.Path):
    """And so does every chain of ``CHAINS``, members and order alike."""
    b = chain_case.build()
    value = chain_case.sample(jrd.PRNGKey(0), (16,))
    path = str(tmp_path / "bijection.h5")

    b.serialize(path, "bijection")

    read = Bijection.deserialize(path, "bijection")
    assert isinstance(read, Chain)
    assert [type(m) for m in read.bijections] == [type(m) for m in b.bijections]
    assert_same_bijection(b, read, value)


#: Bijections that hold another one, so that the nesting is written as nesting.
WRAPPED_BIJECTIONS: list[tuple[str, Callable[[], Bijection]]] = [
    ("inverse", lambda: Exp().inv),
    ("inverse-of-a-chain", lambda: Chain([ScalarAffine(1.0, 2.0), Tanh()]).inv),
    ("chain-of-an-inverse", lambda: Chain([Exp().inv, ScalarLoc(1.0)])),
    (
        "chain-of-a-chain",
        lambda: Chain([Chain([Sigmoid(), ScalarScale(2.0)]), Tanh()]),
    ),
    ("repeated-member", lambda: Chain([Tanh(), Tanh(), Tanh()])),
    (
        "inverse-of-a-bounded-affine",
        lambda: (
            ScalarAffine(3.0, 297.0, domain=constraints.open_interval(0.0, 1.0)).inv
        ),
    ),
]


@pytest.mark.parametrize(
    "build", [b for _, b in WRAPPED_BIJECTIONS], ids=[n for n, _ in WRAPPED_BIJECTIONS]
)
def test_round_trip_wrapped(build: Callable[[], Bijection], tmp_path: pathlib.Path):
    """A bijection holding bijections is written as groups holding groups."""
    b = build()
    path = str(tmp_path / "bijection.h5")

    b.serialize(path, "bijection")

    assert_same_bijection(
        b, Bijection.deserialize(path, "bijection"), jnp.linspace(-1.0, 1.0, 8) * 0.5
    )


def test_round_trip_at_root(tmp_path: pathlib.Path):
    b = Chain([ScalarAffine(1.0, 2.0), Tanh()])
    path = str(tmp_path / "bijection.h5")

    b.serialize(path)

    assert_same_bijection(b, Bijection.deserialize(path), jnp.zeros(3))


def test_round_trip_through_an_open_file(tmp_path: pathlib.Path):
    b = ScalarAffine(np.array([1.0, 2.0]), 3.0)
    path = str(tmp_path / "bijection.h5")

    with h5py.File(path, "w") as f:
        b.serialize(f, "bijection")
    with h5py.File(path, "r") as f:
        read = Bijection.deserialize(f, "bijection")

    assert_same_bijection(b, read, jnp.zeros(2))


def test_several_bijections_in_one_file(tmp_path: pathlib.Path):
    """Nothing about the enclosing file is assumed, so one file may hold many."""
    path = str(tmp_path / "bijection.h5")
    written = {
        "first": ScalarAffine(1.0, 2.0),
        "second": Exp(),
        "nested/third": Chain([Tanh(), ScalarLoc(1.0)]),
    }

    for group_path, b in written.items():
        b.serialize(path, group_path)

    for group_path, b in written.items():
        assert_same_bijection(b, Bijection.deserialize(path, group_path), jnp.zeros(3))


# ---------------------------------------------------------------------------
# The file itself
# ---------------------------------------------------------------------------


def test_file_layout(tmp_path: pathlib.Path):
    """The group is the class and one dataset per parameter.

    Pinned rather than left to the round trip: the point of a file format is that
    something other than this package can read it, and a round trip is satisfied by any
    two functions that undo one another.
    """
    b = ScalarAffine(loc=np.array([-1.0, 0.0, 1.0]), scale=2.0)
    path = str(tmp_path / "bijection.h5")

    b.serialize(path, "layer")

    with h5py.File(path, "r") as f:
        group = f["layer"]
        assert isinstance(group, h5py.Group)
        assert dict(group.attrs) == {"bijection": "ScalarAffine"}
        assert set(group) == {"loc", "scale"}
        assert_allclose(group["loc"][()], np.asarray(b.loc))
        assert_allclose(group["scale"][()], np.asarray(b.scale))


def test_parameterless_file_layout(tmp_path: pathlib.Path):
    """A map with no parameters is its name and nothing else."""
    path = str(tmp_path / "bijection.h5")

    Exp().serialize(path, "layer")

    with h5py.File(path, "r") as f:
        assert dict(f["layer"].attrs) == {"bijection": "Exp"}
        assert set(f["layer"]) == set()


def test_chain_file_layout(tmp_path: pathlib.Path):
    """The members are numbered subgroups, and their count is written beside them.

    HDF5 groups iterate as sorted strings, under which ``"10"`` comes before ``"2"``, so
    the order of a chain cannot be left to the file's own iteration order.
    """
    path = str(tmp_path / "bijection.h5")

    Chain([Exp(), ScalarAffine(1.0, 2.0), Tanh()]).serialize(path, "layer")

    with h5py.File(path, "r") as f:
        assert f["layer"].attrs["bijection"] == "Chain"
        assert f["layer/bijections"].attrs["length"] == 3
        assert set(f["layer/bijections"]) == {"0", "1", "2"}
        assert f["layer/bijections/0"].attrs["bijection"] == "Exp"
        assert f["layer/bijections/1"].attrs["bijection"] == "ScalarAffine"
        assert f["layer/bijections/2"].attrs["bijection"] == "Tanh"


def test_written_group_replaces_what_was_there(tmp_path: pathlib.Path):
    """A path written twice holds the second bijection alone."""
    path = str(tmp_path / "bijection.h5")
    Chain([Exp(), Tanh()]).serialize(path, "layer")

    b = ScalarAffine(1.0, 2.0)
    b.serialize(path, "layer")

    with h5py.File(path, "r") as f:
        assert set(f["layer"]) == {"loc", "scale"}
    assert_same_bijection(b, Bijection.deserialize(path, "layer"), jnp.zeros(3))


# ---------------------------------------------------------------------------
# Namespaces
# ---------------------------------------------------------------------------


def test_a_distribution_is_not_a_bijection(tmp_path: pathlib.Path):
    """The two are tagged under different attributes, so neither reads as the other."""
    path = str(tmp_path / "mixed.h5")
    Normal().serialize(path, "prior")
    ScalarAffine(1.0, 2.0).serialize(path, "layer")

    with pytest.raises(ValueError, match="no 'bijection' attribute"):
        Bijection.deserialize(path, "prior")
    with pytest.raises(ValueError, match="no 'distribution' attribute"):
        Normal.deserialize(path, "layer")


def test_read_narrows_to_the_class_it_is_called_on(tmp_path: pathlib.Path):
    """A subclass reads back only its own, which is what makes the call a check."""
    path = str(tmp_path / "bijection.h5")
    b = ScalarAffine(1.0, 2.0)
    b.serialize(path, "affine")
    Exp().serialize(path, "exp")

    assert_same_bijection(b, ScalarAffine.deserialize(path, "affine"), jnp.zeros(3))

    with pytest.raises(ValueError, match="not a ScalarAffine"):
        ScalarAffine.deserialize(path, "exp")


# ---------------------------------------------------------------------------
# Reading what is not there, or is not what it says it is
# ---------------------------------------------------------------------------


def test_read_missing_group_path_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "bijection.h5")
    Exp().serialize(path, "layer")

    with pytest.raises(ValueError, match="not found"):
        Bijection.deserialize(path, "other")


def test_read_dataset_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "bijection.h5")
    ScalarAffine(1.0, 2.0).serialize(path, "layer")

    with pytest.raises(ValueError, match="rather than a group"):
        Bijection.deserialize(path, "layer/loc")


def test_read_unknown_class_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "bijection.h5")
    Exp().serialize(path, "layer")
    with h5py.File(path, "r+") as f:
        f["layer"].attrs["bijection"] = "Householder"

    with pytest.raises(ValueError, match="Householder"):
        Bijection.deserialize(path, "layer")


def test_read_missing_parameter_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "bijection.h5")
    ScalarAffine(1.0, 2.0).serialize(path, "layer")
    with h5py.File(path, "r+") as f:
        del f["layer"]["scale"]

    with pytest.raises(ValueError, match="scale"):
        Bijection.deserialize(path, "layer")


def test_read_a_chain_missing_a_member_raises(tmp_path: pathlib.Path):
    """A chain one member short is a different bijection, not a shorter one.

    The written length is what says so: without it the members that remain would be
    read as the whole chain.
    """
    path = str(tmp_path / "bijection.h5")
    Chain([Exp(), Tanh(), Sigmoid()]).serialize(path, "layer")
    with h5py.File(path, "r+") as f:
        del f["layer/bijections"]["1"]

    with pytest.raises(ValueError, match="must hold exactly"):
        Bijection.deserialize(path, "layer")


def test_read_a_chain_with_no_length_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "bijection.h5")
    Chain([Exp(), Tanh()]).serialize(path, "layer")
    with h5py.File(path, "r+") as f:
        del f["layer/bijections"].attrs["length"]

    with pytest.raises(ValueError, match="length"):
        Bijection.deserialize(path, "layer")


def test_read_a_chain_with_no_members_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "bijection.h5")
    Chain([Exp(), Tanh()]).serialize(path, "layer")
    with h5py.File(path, "r+") as f:
        del f["layer"]["bijections"]

    with pytest.raises(ValueError, match="bijections"):
        Bijection.deserialize(path, "layer")


# ---------------------------------------------------------------------------
# Bijections with no HDF5 form
# ---------------------------------------------------------------------------


class _NoSerialization(Bijection):
    """A bijection with a parameter and no word about how it is written."""

    scale: Array = eqx.field(converter=jnp.asarray, default=1.0)

    def forward(self, value: Array) -> tuple[Array, Array]:
        return value * self.scale, jnp.zeros_like(value)

    def inverse(self, value: Array) -> tuple[Array, Array]:
        return value / self.scale, jnp.zeros_like(value)


def test_unimplemented_write_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "bijection.h5")

    with pytest.raises(NotImplementedError, match="_NoSerialization"):
        _NoSerialization().serialize(path, "layer")


def test_unimplemented_read_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "bijection.h5")
    Exp().serialize(path, "layer")
    with h5py.File(path, "r+") as f:
        f["layer"].attrs["bijection"] = "_NoSerialization"

    with pytest.raises(NotImplementedError, match="_NoSerialization"):
        Bijection.deserialize(path, "layer")


def test_failed_write_leaves_no_group(tmp_path: pathlib.Path):
    """A write that fails partway through removes the group it had started."""
    path = str(tmp_path / "bijection.h5")
    Exp().serialize(path, "keep")

    with pytest.raises(NotImplementedError, match="_NoSerialization"):
        Chain([Exp(), _NoSerialization()]).serialize(path, "layer")

    with h5py.File(path, "r") as f:
        assert set(f) == {"keep"}


# ---------------------------------------------------------------------------
# The registries
# ---------------------------------------------------------------------------


class _Square(Bijection):
    """A bijection outside the package, to check that the two hooks are all one
    needs.
    """

    exponent: Array = eqx.field(converter=jnp.asarray, default=2.0)

    def forward(self, value: Array) -> tuple[Array, Array]:
        return Power(self.exponent).forward(value)

    def inverse(self, value: Array) -> tuple[Array, Array]:
        return Power(self.exponent).inverse(value)

    def _serialize(self, group: h5py.Group) -> None:
        group.create_dataset("exponent", data=np.asarray(self.exponent))

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "_Square":
        return cls(exponent=group["exponent"][()])


def test_bijection_outside_the_package_round_trips(tmp_path: pathlib.Path):
    """Subclassing is the whole of what registers a bijection to be read back."""
    b = _Square(3.0)
    path = str(tmp_path / "bijection.h5")

    b.serialize(path, "layer")

    assert_same_bijection(
        b, Bijection.deserialize(path, "layer"), jnp.linspace(0.5, 2.0, 4)
    )


def test_wrapping_a_bijection_outside_the_package_round_trips(tmp_path: pathlib.Path):
    b = Chain([_Square(3.0), ScalarLoc(1.0)])
    path = str(tmp_path / "bijection.h5")

    b.serialize(path, "layer")

    assert_same_bijection(
        b, Bijection.deserialize(path, "layer"), jnp.linspace(0.5, 2.0, 4)
    )


def test_two_bijections_of_one_name_are_refused():
    """A group names a class, so two classes cannot share a name."""
    with pytest.raises(ValueError, match="ambiguous"):

        class Exp(Bijection):  # noqa: F811
            pass


def test_every_exported_bijection_has_an_hdf5_form():
    """Each one either says how it is written or carries nothing that could be.

    A bijection added later and given neither would raise the first time somebody tried
    to write a model holding it, which is a long way from where it was added.
    """
    for name, cls in vars(bijections).items():
        if not isinstance(cls, type) or not issubclass(cls, Bijection):
            continue
        if cls is Bijection:
            continue
        says_how = any(
            "_serialize" in klass.__dict__
            for klass in cls.__mro__
            if klass is not Bijection
        )
        assert says_how or not dataclasses.fields(cls), name


def test_a_bijection_may_share_a_name_with_a_distribution():
    """The namespaces are separate, so the two never resolve against each other."""

    class Normal(Bijection):  # noqa: F811
        def forward(self, value: Array) -> tuple[Array, Array]:
            return value, jnp.zeros_like(value)

        def inverse(self, value: Array) -> tuple[Array, Array]:
            return value, jnp.zeros_like(value)

    assert Bijection._REGISTRY["Normal"] is Normal


# ---------------------------------------------------------------------------
# A claimed domain
# ---------------------------------------------------------------------------


def test_a_claim_is_written_only_where_one_was_made(tmp_path):
    """A map on the real line is written as it always was, one dataset per parameter, so
    a file from before a map could claim a domain reads as the map it holds; a claim is
    a ``domain`` group beside them, its kind as an attribute and its bounds as datasets,
    pinned so that something other than this package can read it.
    """
    path = str(tmp_path / "bijection.h5")
    ScalarAffine(1.0, 2.0).serialize(path, "plain")
    ScalarAffine(
        jnp.array([3.0, -1.0]),
        jnp.array([297.0, 2.0]),
        domain=constraints.open_interval(0.0, 1.0),
    ).serialize(path, "claimed")

    with h5py.File(path, "r+") as f:
        assert set(f["plain"]) == {"loc", "scale"}
        assert set(f["claimed"]) == {"loc", "scale", "domain"}
        domain = f["claimed"]["domain"]
        assert dict(domain.attrs) == {"constraint": "open_interval"}
        assert set(domain) == {"lower_bound", "upper_bound"}
        assert_allclose(domain["lower_bound"][()], 0.0)
        assert_allclose(domain["upper_bound"][()], 1.0)
        read = Bijection.deserialize(f, "claimed")
        assert isinstance(read.domain, constraints.open_interval)
        del f["claimed"]["domain"]

    plain = Bijection.deserialize(path, "plain")
    unclaimed = Bijection.deserialize(path, "claimed")

    assert plain.domain is constraints.real
    assert unclaimed.domain is constraints.real


@pytest.mark.parametrize(
    "constraint",
    [
        constraints.real,
        constraints.positive,
        constraints.nonnegative,
        constraints.negative,
        constraints.nonpositive,
        constraints.unit_interval,
        constraints.open_interval(0.0, 1.0),
        constraints.interval(jnp.array([3.0, -1.0]), jnp.array([300.0, 1.0])),
    ],
    ids=repr,
)
def test_a_constraint_is_written_by_kind(constraint, tmp_path):
    """The kind as an attribute and each bound as a dataset, so array bounds are arrays;
    the closed half-line and the open interval come back as themselves and not as the
    kind they subclass.
    """
    path = str(tmp_path / "constraint.h5")
    with h5py.File(path, "w") as f:
        write_constraint(f, "domain", constraint)
    with h5py.File(path, "r") as f:
        read = read_constraint(f, "domain")

    assert type(read) is type(constraint)
    assert eqx.tree_equal(read, constraint)
    if read is not constraints.real:
        assert isinstance(read, type(constraint))


def test_a_constraint_that_is_not_written_is_refused(tmp_path):
    path = str(tmp_path / "constraint.h5")
    with h5py.File(path, "w") as f:
        with pytest.raises(ValueError, match="not a constraint that is written"):
            write_constraint(f, "domain", constraints.simplex)
        with pytest.raises(ValueError, match="has no 'domain' group"):
            read_constraint(f, "domain")
        f.create_group("domain").attrs["constraint"] = "banana"
        with pytest.raises(ValueError, match="'banana' constraint"):
            read_constraint(f, "domain")


# ---------------------------------------------------------------------------
# A box is written from its numbers
#
# The bounds are static -- treedef metadata -- so a box read back has to be the treedef
# of one built from the same numbers, and a number that float32 cannot hold is the case
# that says whether it is: written through the float32 array the properties hand out,
# `log 3` comes back an ulp off and the two boxes are two treedefs.
# ---------------------------------------------------------------------------

#: Bounds float32 cannot hold exactly, in every slot a box has one.
INEXACT_LOW = np.array([np.log(3.0), 0.0])
INEXACT_HIGH = np.array([np.log(12.0), 1.9])


@pytest.mark.parametrize(
    "build",
    [
        lambda: Box(INEXACT_LOW, INEXACT_HIGH),
        lambda: Box(np.log(3.0), 1.9),
    ],
    ids=["box", "scalar-box"],
)
def test_a_box_read_back_is_the_treedef_of_one_built_from_the_same_numbers(
    build, tmp_path: pathlib.Path
):
    b = build()
    path = str(tmp_path / "bijection.h5")

    b.serialize(path, "box")

    read = Bijection.deserialize(path, "box")
    assert jax.tree_util.tree_structure(read) == jax.tree_util.tree_structure(b)
    assert eqx.tree_equal(read, b)
    assert read._low == b._low and read._high == b._high  # pyright: ignore[reportAttributeAccessIssue]


def test_a_box_is_written_at_the_precision_of_its_numbers(tmp_path: pathlib.Path):
    """Float64 datasets for float bounds, an integer dataset for integer ones, and the
    integers come back as integers.
    """
    path = str(tmp_path / "bijection.h5")

    Box(INEXACT_LOW, INEXACT_HIGH).serialize(path, "floats")
    Box(0, 1).serialize(path, "ints")

    with h5py.File(path, "r") as f:
        assert f["floats/low"].dtype == np.float64
        assert f["floats/high"].dtype == np.float64
        assert_allclose(f["floats/low"][()], INEXACT_LOW, rtol=0.0, atol=0.0)
        assert np.issubdtype(f["ints/low"].dtype, np.integer)

    read = Bijection.deserialize(path, "ints")
    assert read._low == 0 and read._high == 1  # pyright: ignore[reportAttributeAccessIssue]
    assert jax.tree_util.tree_structure(read) == jax.tree_util.tree_structure(Box(0, 1))


def test_a_box_written_in_float32_still_reads(tmp_path: pathlib.Path):
    """A file from before the bounds were written at full precision holds float32, and
    reads as it always did: a box on the rounded numbers.
    """
    path = str(tmp_path / "bijection.h5")
    Box(INEXACT_LOW, INEXACT_HIGH).serialize(path, "box")
    with h5py.File(path, "r+") as f:
        for name in ("low", "high"):
            data = f["box"][name][()].astype(np.float32)
            del f["box"][name]
            f["box"].create_dataset(name, data=data)

    read = Bijection.deserialize(path, "box")

    assert isinstance(read, Box)
    assert_allclose(read.low, INEXACT_LOW, rtol=1e-6, atol=0.0)
    assert read._low != tuple(INEXACT_LOW.tolist())  # pyright: ignore[reportAttributeAccessIssue]

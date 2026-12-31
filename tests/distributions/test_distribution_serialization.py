# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import dataclasses
import pathlib
from collections.abc import Callable

import equinox as eqx
import h5py
import numpy as np
import pytest
from conftest import MVN_FACTOR_2D, MVN_FACTOR_3D
from jax import numpy as jnp, random as jrd
from jaxtyping import Array, PRNGKeyArray
from numpy.testing import assert_allclose

from kokab_core import constraints, distributions
from kokab_core.bijections import Bijection, ScalarAffine
from kokab_core.constraints import Constraint
from kokab_core.distributions import (
    Blockwise,
    Distribution,
    ExpandedDistribution,
    Independent,
    Mixture,
    MultivariateNormal,
    Normal,
    ScaledDistribution,
    TransformedDistribution,
    Uniform,
)
from tests.conftest import FlatRate


def assert_same_distribution(written: Distribution, read: Distribution) -> None:
    r"""Fails unless ``read`` is the distribution ``written`` is, in every way.

    The parameters are compared, and so is what the distribution does with them: two
    distributions that draw the same samples from one key and assign them the same
    densities are the same distribution, whatever route the parameters took to get
    there. Both are checked because either can hold while the other does not -- a
    parameter written to the wrong dataset name is caught by the first, and one written
    at the wrong shape by the second.
    """
    assert type(read) is type(written)
    assert read.batch_shape == written.batch_shape
    assert read.event_shape == written.event_shape
    assert eqx.tree_equal(written, read)

    key = jrd.PRNGKey(0)
    samples = written.sample(key, (8,))
    assert_allclose(np.asarray(read.sample(key, (8,))), np.asarray(samples))
    assert_allclose(
        np.asarray(read.log_prob(samples)), np.asarray(written.log_prob(samples))
    )


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------


def test_round_trip(
    dist_and_params: tuple[type[Distribution], dict], tmp_path: pathlib.Path
):
    """Every distribution of ``VALID_DISTRIBUTIONS`` survives a write and a read."""
    dist, params = dist_and_params
    d: Distribution = dist(**params)  # pyright: ignore
    path = str(tmp_path / "dist.h5")

    d.serialize(path, "distribution")

    assert_same_distribution(d, Distribution.deserialize(path, "distribution"))


#: Distributions that hold another one, so that the nesting is written as nesting. Both
#: wrappers are covered over each of the three densities, in both orders, and to a
#: depth of more than one -- a base read back as a distribution of the right class but
#: the wrong shape would otherwise pass unnoticed at the top level.
WRAPPED_DISTRIBUTIONS: list[tuple[str, Callable[[], Distribution]]] = [
    (
        "independent-normal",
        lambda: Normal(
            loc=np.array([0.0, 1.0, 2.0]), scale=np.array([1.0, 2.0, 3.0])
        ).to_event(1),
    ),
    ("independent-normal-2d", lambda: Normal(loc=np.zeros((2, 3))).to_event(2)),
    (
        "independent-uniform",
        lambda: Uniform(low=np.zeros((2, 3)), high=1.0).to_event(1),
    ),
    (
        "independent-mvn",
        lambda: MultivariateNormal(
            loc=np.zeros((3, 2)), cholesky=MVN_FACTOR_2D
        ).to_event(1),
    ),
    ("expanded-normal", lambda: Normal(loc=-1.0, scale=2.0).expand((4, 2))),
    ("expanded-uniform", lambda: Uniform(low=np.zeros(3), high=1.0).expand((2, 3))),
    (
        "expanded-mvn",
        lambda: MultivariateNormal(
            loc=np.array([1.0, -2.0, 0.5]), cholesky=MVN_FACTOR_3D
        ).expand((5,)),
    ),
    (
        "expanded-independent",
        lambda: Normal(loc=np.zeros(3), scale=2.0).to_event(1).expand((5,)),
    ),
    (
        "independent-expanded",
        lambda: Independent(ExpandedDistribution(Normal(), (2, 3)), 1),
    ),
    (
        "nested-twice",
        lambda: Independent(
            ExpandedDistribution(
                Uniform(low=np.zeros(3), high=1.0).to_event(1), (2, 3)
            ),
            2,
        ),
    ),
    # A density times a constant, written as the base's group and the factor. The base
    # written is the one construction settled on, so a factor wider than the base is
    # written over the expanded base and must read back as the same distribution.
    (
        "scaled",
        lambda: ScaledDistribution(
            Normal(loc=np.zeros(3), scale=2.0).to_event(1), np.log(7.5)
        ),
    ),
    (
        "scaled-wider-than-base",
        lambda: ScaledDistribution(Normal(), np.array([0.0, 1.0, 2.0])),
    ),
    (
        "independent-of-scaled",
        lambda: ScaledDistribution(
            Normal(loc=np.zeros(3), scale=2.0), np.array([0.0, 1.0, 2.0])
        ).to_event(1),
    ),
    (
        "scaled-blockwise-with-rate",
        lambda: Blockwise([
            Normal(loc=np.array([1.0, -1.0]), scale=0.5),
            ScaledDistribution(FlatRate(1.9, jnp.log(3.0)), jnp.log(4.0)),
        ]),
    ),
    # A sequence rather than a single wrapped distribution, so the members are numbered
    # subgroups and two of them may be the same class.
    (
        "blockwise",
        lambda: Blockwise([
            Normal(loc=np.array([1.0, -1.0]), scale=0.5),
            Uniform(low=np.zeros(3), high=1.0),
            MultivariateNormal(loc=np.zeros(2), cholesky=MVN_FACTOR_2D),
        ]),
    ),
    # The population shape: a rate density over the last component, drawn from its
    # shape and carrying its constant through the joint.
    (
        "blockwise-with-rate",
        lambda: Blockwise([
            Normal(loc=np.array([1.0, -1.0]), scale=0.5),
            FlatRate(1.9, jnp.log(3.0)),
        ]),
    ),
    # A sequence again, but averaged rather than laid side by side, and with members
    # that must agree on the event and the support rather than partition it.
    (
        "mixture",
        lambda: Mixture([
            Normal(loc=np.array([1.0, -1.0]), scale=0.5).to_event(1),
            MultivariateNormal(loc=np.zeros(2), cholesky=MVN_FACTOR_2D),
        ]),
    ),
    (
        "mixture-of-wrappers",
        lambda: Mixture([
            Normal(loc=np.zeros(2)).to_event(1).expand((4,)),
            TransformedDistribution(
                Normal(loc=np.zeros(2)).to_event(1), ScalarAffine(1.0, 2.0)
            ).expand((4,)),
        ]),
    ),
    (
        "blockwise-of-mixtures",
        lambda: Blockwise([
            Mixture([
                Normal(loc=np.zeros(2)).to_event(1),
                Normal(loc=np.ones(2)).to_event(1),
            ]),
            Uniform(low=np.zeros(3), high=1.0),
        ]),
    ),
    (
        "blockwise-of-wrappers",
        lambda: Blockwise([
            Normal(loc=np.zeros(2)).to_event(1).expand((4,)),
            TransformedDistribution(
                Normal(loc=np.zeros(3)).to_event(1), ScalarAffine(1.0, 2.0)
            ),
        ]),
    ),
]


@pytest.mark.parametrize(
    "make_dist",
    [pytest.param(make, id=name) for name, make in WRAPPED_DISTRIBUTIONS],
)
def test_round_trip_wrapped(
    make_dist: Callable[[], Distribution], tmp_path: pathlib.Path
):
    """A wrapper is written as a group holding the group of what it wraps."""
    d = make_dist()
    path = str(tmp_path / "dist.h5")

    d.serialize(path, "distribution")

    assert_same_distribution(d, Distribution.deserialize(path, "distribution"))


def test_round_trip_at_root(tmp_path: pathlib.Path):
    """The root group is the default, and is a group like any other."""
    d = Normal(loc=np.array([1.0, 2.0]), scale=0.5)
    path = str(tmp_path / "dist.h5")

    d.serialize(path)

    assert_same_distribution(d, Distribution.deserialize(path))


@pytest.mark.parametrize("group_path", ["a", "a/b/c", "/a/b/c", "prior/loc/scale"])
def test_round_trip_at_group_path(group_path: str, tmp_path: pathlib.Path):
    """A distribution goes wherever it is put, however deep, and takes no other path
    with it.
    """
    d = Uniform(low=np.array([-1.0, 0.0]), high=np.array([1.0, 10.0]))
    path = str(tmp_path / "dist.h5")

    d.serialize(path, group_path)

    assert_same_distribution(d, Distribution.deserialize(path, group_path))


def test_round_trip_through_open_file(tmp_path: pathlib.Path):
    """An open file is a target, so that a distribution can be written beside data that
    is already being written.
    """
    d = Normal(loc=3.0, scale=4.0)
    path = str(tmp_path / "dist.h5")

    with h5py.File(path, "w") as f:
        f.create_dataset("samples", data=np.zeros((4, 2)))
        d.serialize(f, "prior")

    with h5py.File(path, "r") as f:
        read = Distribution.deserialize(f, "prior")
        assert "samples" in f

    assert_same_distribution(d, read)


def test_round_trip_through_open_group(tmp_path: pathlib.Path):
    """A group is a target too, and paths are then relative to it."""
    d = MultivariateNormal(loc=np.array([0.5, -1.0]), cholesky=MVN_FACTOR_2D)
    path = str(tmp_path / "dist.h5")

    with h5py.File(path, "w") as f:
        d.serialize(f.require_group("run"), "prior")

    with h5py.File(path, "r") as f:
        assert_same_distribution(d, Distribution.deserialize(f["run"], "prior"))
        assert_same_distribution(d, Distribution.deserialize(f, "run/prior"))


def test_several_distributions_in_one_file(tmp_path: pathlib.Path):
    """Writing does not disturb what is already in the file, at any other path."""
    written = {
        "prior/mass": Normal(loc=30.0, scale=5.0),
        "prior/spin": Uniform(low=-1.0, high=1.0),
        "posterior": MultivariateNormal(loc=np.zeros(2), cholesky=MVN_FACTOR_2D),
    }
    path = str(tmp_path / "dist.h5")

    for group_path, d in written.items():
        d.serialize(path, group_path)

    for group_path, d in written.items():
        assert_same_distribution(d, Distribution.deserialize(path, group_path))


# ---------------------------------------------------------------------------
# The file itself
# ---------------------------------------------------------------------------


def test_file_layout(tmp_path: pathlib.Path):
    """The group is the class, the shapes, and one dataset per parameter.

    Pinned rather than left to the round trip: the point of a file format is that
    something other than this package can read it, and a round trip is satisfied by any
    two functions that undo one another.
    """
    d = Normal(loc=np.array([-1.0, 0.0, 1.0]), scale=2.0)
    path = str(tmp_path / "dist.h5")

    d.serialize(path, "prior")

    with h5py.File(path, "r") as f:
        group = f["prior"]
        assert isinstance(group, h5py.Group)
        assert dict(group.attrs) == {
            "distribution": "Normal",
            "batch_shape": "[3]",
            "event_shape": "[]",
        }
        assert set(group) == {"loc", "scale"}
        assert_allclose(group["loc"][()], np.asarray(d.loc))
        assert_allclose(group["scale"][()], np.asarray(d.scale))


def test_nested_file_layout(tmp_path: pathlib.Path):
    """What a wrapper holds is a subgroup named after the field that holds it."""
    d = Normal(loc=np.zeros(3)).to_event(1).expand((2, 3))
    path = str(tmp_path / "dist.h5")

    d.serialize(path, "prior")

    with h5py.File(path, "r") as f:
        assert f["prior"].attrs["distribution"] == "ExpandedDistribution"
        assert f["prior"].attrs["batch_shape"] == "[2, 3]"
        assert f["prior/base_dist"].attrs["distribution"] == "Independent"
        assert f["prior/base_dist"].attrs["reinterpreted_batch_ndims"] == 1
        assert f["prior/base_dist/base_dist"].attrs["distribution"] == "Normal"
        assert set(f["prior/base_dist/base_dist"]) == {"loc", "scale"}


def test_written_group_replaces_what_was_there(tmp_path: pathlib.Path):
    """A path written twice holds the second distribution alone.

    A ``Normal`` written over an ``Independent`` must not leave the wrapped distribution
    behind: the group would read back as a ``Normal`` with a ``base_dist`` beside it,
    which is a file no writer could have produced.
    """
    path = str(tmp_path / "dist.h5")
    Normal(loc=np.zeros(3)).to_event(1).serialize(path, "prior")

    d = Uniform(low=-1.0, high=1.0)
    d.serialize(path, "prior")

    with h5py.File(path, "r") as f:
        assert set(f["prior"]) == {"low", "high"}
    assert_same_distribution(d, Distribution.deserialize(path, "prior"))


def test_mode_truncates(tmp_path: pathlib.Path):
    """``mode="w"`` is how the root group is cleared, since it cannot be deleted."""
    path = str(tmp_path / "dist.h5")
    Normal().serialize(path)

    d = Uniform(low=-1.0, high=1.0)
    d.serialize(path, mode="w")

    with h5py.File(path, "r") as f:
        assert set(f) == {"low", "high"}
    assert_same_distribution(d, Distribution.deserialize(path))


def test_root_group_keeps_what_it_cannot_delete(tmp_path: pathlib.Path):
    """Appending to the root leaves the previous parameters beside the new ones.

    The documented exception to ``test_written_group_replaces_what_was_there``, and the
    reason ``mode="w"`` exists: the root group cannot be deleted, so the stale datasets
    stay. The distribution read back is still the one written last, since the class
    attribute and its own parameters were overwritten.
    """
    path = str(tmp_path / "dist.h5")
    Normal().serialize(path)

    d = Uniform(low=-1.0, high=1.0)
    d.serialize(path)

    with h5py.File(path, "r") as f:
        assert set(f) == {"loc", "scale", "low", "high"}
    assert_same_distribution(d, Distribution.deserialize(path))


# ---------------------------------------------------------------------------
# Reading what is not there, or is not what it says it is
# ---------------------------------------------------------------------------


def test_read_narrows_to_the_class_it_is_called_on(tmp_path: pathlib.Path):
    """A subclass reads back only its own, which is what makes the call a check."""
    path = str(tmp_path / "dist.h5")
    d = Normal(loc=1.0, scale=2.0)
    d.serialize(path, "normal")
    Uniform().serialize(path, "uniform")

    assert_same_distribution(d, Normal.deserialize(path, "normal"))

    with pytest.raises(ValueError, match="not a Normal"):
        Normal.deserialize(path, "uniform")


def test_read_missing_group_path_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "dist.h5")
    Normal().serialize(path, "prior")

    with pytest.raises(ValueError, match="not found"):
        Distribution.deserialize(path, "posterior")


def test_read_dataset_raises(tmp_path: pathlib.Path):
    """A dataset is a parameter, not a distribution."""
    path = str(tmp_path / "dist.h5")
    Normal().serialize(path, "prior")

    with pytest.raises(ValueError, match="rather than a group"):
        Distribution.deserialize(path, "prior/loc")


def test_read_untagged_group_raises(tmp_path: pathlib.Path):
    """A group that names no class says nothing about what its datasets mean."""
    path = str(tmp_path / "dist.h5")
    with h5py.File(path, "w") as f:
        group = f.require_group("prior")
        group.create_dataset("loc", data=np.zeros(3))
        group.create_dataset("scale", data=np.ones(3))

    with pytest.raises(ValueError, match="no 'distribution' attribute"):
        Distribution.deserialize(path, "prior")


def test_read_unknown_class_raises(tmp_path: pathlib.Path):
    """A name this package cannot resolve is refused rather than guessed at."""
    path = str(tmp_path / "dist.h5")
    Normal().serialize(path, "prior")
    with h5py.File(path, "r+") as f:
        f["prior"].attrs["distribution"] = "Gumbel"

    with pytest.raises(ValueError, match="Gumbel"):
        Distribution.deserialize(path, "prior")


@pytest.mark.parametrize("attr", ["batch_shape", "event_shape"])
def test_read_shape_disagreement_raises(attr: str, tmp_path: pathlib.Path):
    """The written shapes are checked against the parameters rather than trusted.

    They are not needed to rebuild the distribution -- they follow from the parameters
    -- which is exactly what makes them worth writing: they are the only statement in
    the file that can be checked against the rest of it.
    """
    path = str(tmp_path / "dist.h5")
    MultivariateNormal(loc=np.zeros(2), cholesky=MVN_FACTOR_2D).serialize(path, "prior")
    with h5py.File(path, "r+") as f:
        f["prior"].attrs[attr] = "[7]"

    with pytest.raises(ValueError, match="shape"):
        Distribution.deserialize(path, "prior")


def test_read_missing_shape_attribute_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "dist.h5")
    Normal().serialize(path, "prior")
    with h5py.File(path, "r+") as f:
        del f["prior"].attrs["event_shape"]

    with pytest.raises(ValueError, match="event_shape"):
        Distribution.deserialize(path, "prior")


def test_read_shape_attribute_that_is_not_a_shape_raises(tmp_path: pathlib.Path):
    """An attribute that is not a shape is refused rather than passed on.

    ``ExpandedDistribution`` is the one distribution whose batch shape is a constructor
    argument rather than something derived, so it is the one that would otherwise be
    handed whatever the attribute happened to hold.
    """
    path = str(tmp_path / "dist.h5")
    Normal().expand((2, 3)).serialize(path, "prior")
    with h5py.File(path, "r+") as f:
        f["prior"].attrs["batch_shape"] = 2

    with pytest.raises(ValueError, match="which is not a shape"):
        Distribution.deserialize(path, "prior")


def test_read_reinterpreted_batch_ndims_that_is_not_an_integer_raises(
    tmp_path: pathlib.Path,
):
    """Nor is a count taken on trust, for the same reason: ``Independent`` is built from
    it.
    """
    path = str(tmp_path / "dist.h5")
    Normal(loc=np.zeros(3)).to_event(1).serialize(path, "prior")
    with h5py.File(path, "r+") as f:
        f["prior"].attrs["reinterpreted_batch_ndims"] = "one"

    with pytest.raises(ValueError, match="which is not an integer"):
        Distribution.deserialize(path, "prior")


def test_read_missing_parameter_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "dist.h5")
    Normal().serialize(path, "prior")
    with h5py.File(path, "r+") as f:
        del f["prior"]["scale"]

    with pytest.raises(ValueError, match="scale"):
        Distribution.deserialize(path, "prior")


def test_read_missing_base_dist_raises(tmp_path: pathlib.Path):
    """A wrapper without what it wraps is as incomplete as a missing parameter."""
    path = str(tmp_path / "dist.h5")
    Normal(loc=np.zeros(3)).to_event(1).serialize(path, "prior")
    with h5py.File(path, "r+") as f:
        del f["prior"]["base_dist"]

    with pytest.raises(ValueError, match="base_dist"):
        Distribution.deserialize(path, "prior")


# ---------------------------------------------------------------------------
# Distributions holding a bijection
# ---------------------------------------------------------------------------


def _transformed() -> TransformedDistribution:
    return TransformedDistribution(Normal(loc=np.zeros(3)), ScalarAffine(1.0, 2.0))


def test_transformed_distribution_round_trips(tmp_path: pathlib.Path):
    """A bijection is written the same way a distribution is, so one holding one is
    written whole.
    """
    d = _transformed()
    path = str(tmp_path / "dist.h5")

    d.serialize(path, "prior")

    assert_same_distribution(d, Distribution.deserialize(path, "prior"))


def test_wrapping_a_transformed_distribution_round_trips(tmp_path: pathlib.Path):
    """And is reached through a wrapper like anything else."""
    d = Independent(_transformed(), 1)
    path = str(tmp_path / "dist.h5")

    d.serialize(path, "prior")

    assert_same_distribution(d, Distribution.deserialize(path, "prior"))


def test_transformed_distribution_file_layout(tmp_path: pathlib.Path):
    """The bijection is a subgroup tagged under its own attribute.

    ``bijection`` rather than ``distribution``: the two are separate namespaces, so a
    group cannot be read as the wrong one of them by mistake.
    """
    path = str(tmp_path / "dist.h5")

    _transformed().serialize(path, "prior")

    with h5py.File(path, "r") as f:
        assert f["prior"].attrs["distribution"] == "TransformedDistribution"
        assert f["prior/base_dist"].attrs["distribution"] == "Normal"
        assert f["prior/bijection"].attrs["bijection"] == "ScalarAffine"
        assert set(f["prior/bijection"]) == {"loc", "scale"}


def test_read_missing_bijection_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "dist.h5")
    _transformed().serialize(path, "prior")
    with h5py.File(path, "r+") as f:
        del f["prior"]["bijection"]

    with pytest.raises(ValueError, match="bijection"):
        Distribution.deserialize(path, "prior")


class _Labelled(TransformedDistribution):
    """A transformed distribution carrying something besides the four fields it is."""

    label: str = eqx.field(static=True, default="")

    def __init__(
        self, base_dist: Distribution, bijection: Bijection, label: str
    ) -> None:
        super().__init__(base_dist, bijection)
        self.label = label


def test_a_transformed_distribution_carrying_more_says_how_it_is_read(
    tmp_path: pathlib.Path,
):
    """Writing it works -- the two parts are written the same way -- but reading it back
    would silently drop the rest, so it is refused instead.

    ``_from_parts`` is what reads one of these, and it builds from the base and the
    bijection alone; anything else the class holds would come back at its default.
    """
    labelled = _Labelled(Normal(loc=np.zeros(3)), ScalarAffine(1.0, 2.0), "population")
    path = str(tmp_path / "dist.h5")

    labelled.serialize(path, "prior")

    with pytest.raises(NotImplementedError, match="label"):
        Distribution.deserialize(path, "prior")


def _says_how_it_is_read(cls: type) -> bool:
    """Whether ``cls`` reads itself rather than leaning on ``_from_parts``.

    Only what is declared *below* ``TransformedDistribution`` counts. It and everything
    above it declare the hook already -- ``Serializable`` as the stub every subclass
    overrides and ``TransformedDistribution`` as the one implementation ``_from_parts``
    stands behind -- so asking the whole MRO answers yes for every class there is and
    asks nothing at all.
    """
    return any(
        "_deserialize" in klass.__dict__
        for klass in cls.__mro__[: cls.__mro__.index(TransformedDistribution)]
    )


def _fields_beyond_the_parts(cls: type) -> list[str]:
    """What ``cls`` carries that ``_from_parts`` would not set, and so would drop."""
    return [
        field.name
        for field in dataclasses.fields(cls)
        if field.name not in TransformedDistribution._PARTS
    ]


def test_every_transformed_distribution_exported_has_an_hdf5_form():
    """Each one is the four fields ``TransformedDistribution`` is, or says how it is
    read.

    A subclass whose ``__init__`` is a builder is read through ``_from_parts`` rather
    than through ``__init__``, and one that grew a field and was left here would be
    written whole and read back short. The refusal has to be reached rather than
    assumed.
    """
    # `_Labelled` is the class this is looking for, so it says what the two questions
    # answer when the answer is the interesting one. A scan whose predicates hold of
    # everything passes whatever it is pointed at, which is the way a test like this
    # fails: quietly, and only once something has already been let through.
    assert _fields_beyond_the_parts(_Labelled) == ["label"]
    assert not _says_how_it_is_read(_Labelled)

    for name, cls in vars(distributions).items():
        if not isinstance(cls, type) or not issubclass(cls, TransformedDistribution):
            continue
        assert _says_how_it_is_read(cls) or not _fields_beyond_the_parts(cls), name


# ---------------------------------------------------------------------------
# Distributions with no HDF5 form
# ---------------------------------------------------------------------------


class _NoSerialization(Distribution):
    """A distribution that implements neither hook, i.e. the default."""

    def __post_init__(self) -> None:
        self.batch_shape = ()


def test_unimplemented_write_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "dist.h5")

    with pytest.raises(NotImplementedError, match="_NoSerialization"):
        _NoSerialization().serialize(path, "prior")


def test_unimplemented_read_raises(tmp_path: pathlib.Path):
    path = str(tmp_path / "dist.h5")
    Normal().serialize(path, "prior")
    with h5py.File(path, "r+") as f:
        f["prior"].attrs["distribution"] = "_NoSerialization"

    with pytest.raises(NotImplementedError, match="_NoSerialization"):
        Distribution.deserialize(path, "prior")


def test_failed_write_leaves_no_group(tmp_path: pathlib.Path):
    """A write that fails partway through removes the group it had started.

    A group tagged with a class but missing its parameters would read back as a corrupt
    distribution rather than as an absent one, which is the worse of the two.
    """
    path = str(tmp_path / "dist.h5")
    Normal().serialize(path, "keep")

    with pytest.raises(NotImplementedError, match="_NoSerialization"):
        ExpandedDistribution(_NoSerialization(), (2, 3)).serialize(path, "prior")

    with h5py.File(path, "r") as f:
        assert set(f) == {"keep"}


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------


class _PointMass(Distribution):
    """A distribution outside the package, to check that the two hooks are all one
    needs.
    """

    loc: Array = eqx.field(converter=jnp.asarray, default=0.0)

    def __post_init__(self) -> None:
        self.batch_shape = jnp.shape(self.loc)

    @property
    def support(self) -> Constraint:
        return constraints.real

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        return jnp.broadcast_to(self.loc, self.shape(sample_shape))

    def log_prob(self, value: Array) -> Array:
        return jnp.where(value == self.loc, 0.0, -jnp.inf)

    def _serialize(self, group: h5py.Group) -> None:
        group.create_dataset("loc", data=np.asarray(self.loc))

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "_PointMass":
        return cls(loc=group["loc"][()])


def test_distribution_outside_the_package_round_trips(tmp_path: pathlib.Path):
    """Subclassing is the whole of what registers a distribution to be read back."""
    d = _PointMass(loc=np.array([1.0, 2.0]))
    path = str(tmp_path / "dist.h5")

    d.serialize(path, "prior")

    assert_same_distribution(d, Distribution.deserialize(path, "prior"))


def test_wrapping_a_distribution_outside_the_package_round_trips(
    tmp_path: pathlib.Path,
):
    d = Independent(_PointMass(loc=np.array([1.0, 2.0])), 1)
    path = str(tmp_path / "dist.h5")

    d.serialize(path, "prior")

    assert_same_distribution(d, Distribution.deserialize(path, "prior"))


def test_two_distributions_of_one_name_are_refused():
    """A group names a class, so two classes cannot share a name.

    Whichever was imported second would otherwise take over the reads of the first,
    silently and depending on import order.
    """
    with pytest.raises(ValueError, match="ambiguous"):

        class Normal(Distribution):  # noqa: F811
            pass

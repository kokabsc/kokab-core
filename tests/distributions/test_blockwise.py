# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import jax
import numpy as np
import pytest
from jax import numpy as jnp, random as jrd
from jaxtyping import Array, PRNGKeyArray
from numpy.testing import assert_allclose

from kokab_core import constraints
from kokab_core.constraints import Constraint
from kokab_core.distributions import (
    Blockwise,
    Distribution,
    MultivariateNormal,
    Normal,
    TransformedDistribution,
    Uniform,
    validate_sample,
)
from kokab_core.serialization import read_dataset, write_dataset
from tests.conftest import FlatRate


RTOL = 1e-5
ATOL = 1e-6


class _Rate(Distribution):
    r"""A density over one positive number that carries a constant, i.e. what a rate
    block is.

    Deliberately not the suite's ``FlatRate``: what a block admits is any distribution
    over one number, and a test written against the one that motivated it would not say
    so. Up to its constant it is the unit exponential, which is what the draw is.
    """

    log_scale: Array = eqx.field(converter=jnp.asarray, default=0.0)

    def __post_init__(self) -> None:
        self.batch_shape = jnp.shape(self.log_scale)
        self.event_shape = ()

    @property
    def support(self) -> Constraint:
        return constraints.positive

    @validate_sample
    def log_prob(self, value: Array) -> Array:
        return self.log_scale - value

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        draw = jrd.exponential(key, tuple(sample_shape) + self.batch_shape)
        # Strictly positive, as the support is open: a uniform draw of exactly zero
        # would otherwise land on zero.
        return jnp.maximum(draw, jnp.finfo(draw.dtype).tiny)

    def _serialize(self, group) -> None:
        write_dataset(group, "log_scale", self.log_scale)

    @classmethod
    def _deserialize(cls, group, attrs: dict) -> "_Rate":
        return cls(read_dataset(group, "log_scale"))


def _vector_model(n_features: int = 3) -> MultivariateNormal:
    """A correlated law over a vector, i.e. the case a block is really there for: a
    model whose event is several components and whose parameters are learnable.
    """
    factor = jnp.eye(n_features) + 0.3 * jnp.tri(n_features, k=-1)
    return MultivariateNormal(loc=0.1 * jnp.arange(n_features), cholesky=factor)


# ---------------------------------------------------------------------------
# What fills a block
# ---------------------------------------------------------------------------


def test_the_blocks_are_read_off_the_members():
    """Each member is given as many components as its event shape says it holds."""
    d = Blockwise([
        _vector_model(),
        Uniform(low=jnp.zeros(2), high=1.0),
        MultivariateNormal(loc=jnp.zeros(4), cholesky=jnp.eye(4)),
    ])

    assert d.batch_shape == ()
    assert d.event_shape == (9,)
    assert d.block_slices == (slice(0, 3), slice(3, 5), slice(5, 9))


def test_a_model_over_a_vector_goes_in_as_itself():
    """A model is a ``Distribution``, so a block holds it and not a copy of it.

    Nothing is unwrapped on the way in, which is what leaves the block able to say
    afterwards which model is in it.
    """
    made = _vector_model()

    d = Blockwise([made])

    assert isinstance(d.dists[0], Distribution)
    assert d.dists[0] is made


def test_components_and_an_event_fill_the_same_block():
    """``Normal(loc=zeros(3))`` and the same taken ``to_event`` are one block of 3."""
    over_components = Blockwise([Normal(loc=jnp.zeros(3), scale=2.0)])
    over_an_event = Blockwise([Normal(loc=jnp.zeros(3), scale=2.0).to_event(1)])

    assert over_components.event_shape == over_an_event.event_shape == (3,)
    assert eqx.tree_equal(over_components, over_an_event)


def test_a_member_over_a_single_number_fills_one_component():
    """The only width it could fill, and the one a rate density needs."""
    d = Blockwise([Normal(loc=jnp.zeros(2)), Normal()])

    assert d.event_shape == (3,)
    assert d.block_slices == (slice(0, 2), slice(2, 3))
    assert d.sample(jrd.PRNGKey(0), (4,)).shape == (4, 3)


def test_a_member_over_more_than_one_axis_is_not_a_block():
    class _Matrix(Normal):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.batch_shape = ()
            self.event_shape = (2, 3)

    with pytest.raises(ValueError, match="contiguous run of one axis"):
        Blockwise([_Matrix(loc=jnp.zeros((2, 3)))])


def test_a_member_must_be_a_distribution():
    with pytest.raises(ValueError, match="must be a distribution"):
        Blockwise([Normal(loc=jnp.zeros(2)), object()])  # pyright: ignore


def test_at_least_one_member_is_required():
    with pytest.raises(ValueError, match="at least one distribution"):
        Blockwise([])


# ---------------------------------------------------------------------------
# The block that carries a constant
# ---------------------------------------------------------------------------


def test_a_rate_block_hands_its_constant_to_the_joint():
    """The constant of one factor is the constant of the product, and that is the point.

    A population model is a rate density over redshift times the shapes of everything
    else, so the joint carries what the rate carries -- and draws all the same, the
    rate's block from the rate's shape.
    """
    joint = Blockwise([Normal(loc=jnp.zeros(2), scale=2.0), _Rate(jnp.log(7.0))])
    value = jnp.array([0.3, -0.7, 1.5])

    assert joint.event_shape == (3,)
    assert joint.block_slices == (slice(0, 2), slice(2, 3))
    assert_allclose(
        np.asarray(joint.log_prob(value)),
        np.asarray(
            Normal(loc=jnp.zeros(2), scale=2.0).to_event(1).log_prob(value[:2])
            + _Rate(jnp.log(7.0)).log_prob(value[2])
        ),
        rtol=RTOL,
    )
    draws = joint.sample(jrd.PRNGKey(11), (32,))
    assert draws.shape == (32, 3)
    assert bool(jnp.all(draws[..., 2] > 0.0))
    assert bool(jnp.all(jnp.isfinite(joint.log_prob(draws))))


def test_a_batch_of_rates_over_one_number_is_taken_over_an_event_of_them():
    """``Normal(loc=zeros(2))`` fills two components because ``to_event`` says it may,
    and a batch of two rates is read the same way: nothing marks a rate out from any
    other distribution over one number, so the two ways of writing two components fill
    the same block.
    """
    joint = Blockwise([
        Normal(loc=jnp.zeros(2)),
        _Rate(jnp.log(jnp.array([2.0, 20.0]))),
    ])

    assert joint.event_shape == (4,)
    assert joint.batch_shape == ()
    assert joint.log_prob(jnp.ones((4, 4))).shape == (4,)
    assert joint.sample(jrd.PRNGKey(12), (5,)).shape == (5, 4)


def test_a_rate_over_redshift_fills_the_last_block_and_draws_inside_it():
    """The population shape itself: a model over the parameters and a rate over ``z``.

    The rate's block is drawn from the rate's shape, so it lies where the rate is
    defined, and a batch of rates taken over an event draws that event.
    """
    joint = Blockwise([_vector_model(n_features=2), FlatRate(1.9, jnp.log(10.0))])
    draws = joint.sample(jrd.PRNGKey(13), (64,))

    assert joint.event_shape == (3,)
    assert draws.shape == (64, 3)
    assert bool(jnp.all((draws[..., 2] > 0.0) & (draws[..., 2] < 1.9)))
    assert bool(jnp.all(jnp.isfinite(joint.log_prob(draws))))

    batched = FlatRate(1.9, jnp.log(jnp.array([4.0, 40.0]))).to_event(1)
    assert batched.sample(jrd.PRNGKey(14), (5,)).shape == (5, 2)
    assert batched.log_prob(batched.sample(jrd.PRNGKey(14), (5,))).shape == (5,)


def test_a_joint_with_a_rate_block_reads_back_as_what_it_is(tmp_path):
    """It goes to disk members and all, the rate's constant included."""
    path = str(tmp_path / "joint.h5")
    joint = Blockwise([Normal(loc=jnp.zeros(2), scale=0.5), _Rate(jnp.log(3.0))])
    joint.serialize(path, "joint")

    read = Distribution.deserialize(path, "joint")
    value = jnp.array([0.1, 0.2, 0.9])

    assert type(read) is Blockwise
    assert read.event_shape == joint.event_shape
    assert_allclose(
        np.asarray(read.log_prob(value)), np.asarray(joint.log_prob(value)), rtol=RTOL
    )


# ---------------------------------------------------------------------------
# The density and the draws
#
# A block is independent of the others, so the joint density is the sum of the members'
# and a joint draw is theirs laid side by side. Both are checked against the members
# themselves rather than against a number written down here.
# ---------------------------------------------------------------------------


def test_log_prob_is_the_sum_over_the_blocks():
    made = _vector_model()
    uniform = Uniform(low=jnp.zeros(2), high=jnp.array([1.0, 4.0])).to_event(1)
    d = Blockwise([made, uniform])
    value = d.sample(jrd.PRNGKey(1), (16,))

    log_prob = d.log_prob(value)

    assert jnp.shape(log_prob) == (16,)
    assert_allclose(
        np.asarray(log_prob),
        np.asarray(made.log_prob(value[..., :3]) + uniform.log_prob(value[..., 3:])),
        rtol=RTOL,
        atol=ATOL,
    )


def test_a_block_off_its_support_sinks_the_whole_value():
    """The members send their own values to ``-inf``, and a sum containing one is
    one.
    """
    d = Blockwise([Normal(loc=jnp.zeros(2)), Uniform(low=jnp.zeros(2), high=1.0)])
    value = jnp.array([[0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.5, 7.0]])

    with pytest.warns(UserWarning, match="Out-of-support"):
        log_prob = d.log_prob(value)

    assert jnp.isfinite(log_prob[0])
    assert log_prob[1] == -jnp.inf


@pytest.mark.parametrize("sample_shape", [(), (5,), (2, 3)])
def test_sample_shape(sample_shape: tuple[int, ...]):
    d = Blockwise([_vector_model(), Uniform(low=jnp.zeros(2), high=1.0)])

    samples = d.sample(jrd.PRNGKey(2), sample_shape)

    assert jnp.shape(samples) == sample_shape + d.batch_shape + d.event_shape
    assert jnp.shape(d.log_prob(samples)) == sample_shape + d.batch_shape


def test_each_block_is_drawn_from_its_own_key():
    """Two blocks of the same distribution must not come back holding the same draw."""
    d = Blockwise([Normal(loc=jnp.zeros(2)), Normal(loc=jnp.zeros(2))])

    samples = d.sample(jrd.PRNGKey(3), (64,))

    assert not np.allclose(np.asarray(samples[..., :2]), np.asarray(samples[..., 2:]))


def test_a_block_is_drawn_as_the_member_would_have_drawn_it():
    normal = Normal(loc=jnp.array([1.0, -1.0]), scale=0.5).to_event(1)
    d = Blockwise([normal, Uniform(low=jnp.zeros(3), high=1.0)])
    key = jrd.PRNGKey(4)

    samples = d.sample(key, (8,))

    assert_allclose(
        np.asarray(samples[..., :2]),
        np.asarray(normal.sample(jrd.split(key, 2)[0], (8,))),
        rtol=RTOL,
    )


def test_members_are_widened_to_the_shared_batch_shape():
    """A block over a narrower batch is expanded, so the blocks line up axis for
    axis.
    """
    d = Blockwise([
        Normal(loc=jnp.zeros((4, 2))),
        MultivariateNormal(loc=jnp.zeros(3), cholesky=jnp.eye(3)),
    ])

    assert d.batch_shape == (4,)
    assert d.event_shape == (5,)
    assert jnp.shape(d.sample(jrd.PRNGKey(5), (6,))) == (6, 4, 5)
    assert jnp.shape(d.log_prob(d.sample(jrd.PRNGKey(5), (6,)))) == (6, 4)


def test_a_value_of_the_wrong_width_is_refused():
    d = Blockwise([Normal(loc=jnp.zeros(2)), Uniform(low=jnp.zeros(3), high=1.0)])

    with pytest.raises(ValueError, match="does not end in the 5 components"):
        d.log_prob(jnp.zeros((4, 3)))


def test_the_support_is_the_members_cut_up_the_same_way():
    d = Blockwise([Normal(loc=jnp.zeros(2)), Uniform(low=jnp.zeros(2), high=1.0)])
    inside = jnp.array([0.0, 0.0, 0.5, 0.5])

    assert d.support.event_dim == 1
    assert bool(d.support(inside))
    assert not bool(d.support(inside.at[3].set(2.0)))


def test_it_is_a_distribution_like_any_other():
    """``expand`` and ``to_event`` are the base class's and have nothing to add."""
    d = Blockwise([Normal(loc=jnp.zeros(2)), Uniform(low=jnp.zeros(2), high=1.0)])

    expanded = d.expand((3,))

    assert expanded.batch_shape == (3,)
    assert expanded.event_shape == (4,)
    assert jnp.shape(expanded.log_prob(expanded.sample(jrd.PRNGKey(6), (2,)))) == (2, 3)


# ---------------------------------------------------------------------------
# Transformations
# ---------------------------------------------------------------------------


def test_jit_and_grad():
    """The members hold the learnable arrays, so a block has to be differentiable."""
    d = Blockwise([_vector_model(), Normal(loc=jnp.zeros(2))])
    value = d.sample(jrd.PRNGKey(7), (16,))

    eager = d.log_prob(value)
    jitted = eqx.filter_jit(lambda dist, x: dist.log_prob(x))(d, value)
    grads = eqx.filter_grad(lambda dist, x: jnp.sum(dist.log_prob(x)))(d, value)

    assert_allclose(np.asarray(jitted), np.asarray(eager), rtol=1e-4, atol=1e-5)
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_inexact_array))
    assert leaves and all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)


def test_no_tracer_leak():
    d = Blockwise([Normal(loc=jnp.zeros(2)), Uniform(low=jnp.zeros(2), high=1.0)])
    value = d.sample(jrd.PRNGKey(8), (4,))

    with jax.check_tracer_leaks():
        eqx.filter_jit(lambda dist, x: dist.log_prob(x))(d, value)


def test_a_block_may_be_a_transformed_distribution():
    """Anything that is a distribution by the time it arrives fills a block."""
    from kokab_core.bijections import Exp

    base = Normal(loc=jnp.zeros(2)).to_event(1)
    d = Blockwise([TransformedDistribution(base, Exp()), Normal(loc=jnp.zeros(1))])
    samples = d.sample(jrd.PRNGKey(9), (32,))

    assert jnp.all(samples[..., :2] > 0)
    assert jnp.all(jnp.isfinite(d.log_prob(samples)))


def test_round_trip_through_hdf5_with_a_model_over_a_vector_in_a_block(tmp_path):
    """The file is self-describing all the way down."""
    d = Blockwise([_vector_model(), Uniform(low=jnp.zeros(2), high=1.0)])
    path = str(tmp_path / "blockwise.h5")

    d.serialize(path, "prior")
    read = Distribution.deserialize(path, "prior")

    assert type(read) is Blockwise
    # The block comes back as the model it was, written under its own class name.
    assert type(read.dists[0]) is MultivariateNormal
    assert read.event_shape == d.event_shape
    assert eqx.tree_equal(d, read)
    samples = d.sample(jrd.PRNGKey(10), (8,))
    assert_allclose(
        np.asarray(read.log_prob(samples)),
        np.asarray(d.log_prob(samples)),
        rtol=RTOL,
        atol=ATOL,
    )

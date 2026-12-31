# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import h5py
import jax
import pytest
from jax import numpy as jnp, random as jrd
from jaxtyping import Array, PRNGKeyArray
from loguru import logger

from kokab_core import constraints, log
from kokab_core.constraints import Constraint
from kokab_core.distributions import Distribution
from kokab_core.distributions._base import validate_sample
from kokab_core.serialization import read_dataset, read_float_attr, write_dataset


# A matrix product in full float32, on whatever device the suite is run on. An Nvidia
# card takes one in TensorFloat-32 unless told otherwise, ten bits of mantissa and an
# answer good to 1e-3, and this suite holds two routes to one number together at 1e-5:
# on a CPU, where CI runs it, that is round-off, and on a GPU it was thirteen failures
# of ``tests/nn`` that were no error of the model's. Set here, before anything is
# traced, and for the suite alone: what a study runs at is the study's to say.
jax.config.update("jax_default_matmul_precision", "float32")


@pytest.fixture(scope="session", autouse=True)
def logs_in_a_temporary_directory(tmp_path_factory) -> None:
    """Every log this suite writes goes under ``tmp_path``, and none of them into
    ``./logs``.

    The algorithms log unconditionally -- being able to say afterwards what a run did is
    the point of them -- and this suite runs a few hundred of them, so left alone a test
    run would leave a few hundred files in the working directory. Pointing the whole
    session at one temporary directory keeps the logging *on*, which is what a suite
    that treats a warning as a failure wants: a fit that cannot open its log is a
    failure here and not a quiet one.
    """
    directory = tmp_path_factory.mktemp("logs")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KOKAB_CORE_LOG_DIR", str(directory))
        yield
    log.stop()


class Records(list):
    """What the package logged while it was being captured, one record each."""

    def at(self, severity: str) -> str:
        """Everything logged at ``severity``, one message per line.

        A string and not a list, because what a test does with it is look for a phrase
        in it -- which is the same thing the person reading the log does.
        """
        return "\n".join(
            record["message"]
            for record in self
            if record["level"].name == severity.upper()
        )


@pytest.fixture
def records():
    """Captures what the package logs, for a test that means to read it back.

    The verifiers report by logging and answer with a bool, so the log *is* the finding
    and a test that checks what was found has to read it there. Filtered on the package
    the way its own sinks are, so a test reads what a run would; ``clear()`` between two
    calls is how a test that compares them keeps them apart.
    """
    captured = Records()
    handler = logger.add(
        lambda message: captured.append(message.record),
        level="TRACE",
        filter=log.admitted,
    )
    try:
        yield captured
    finally:
        logger.remove(handler)


class FlatRate(Distribution):
    r"""The suite's rate density over redshift: :math:`R(z) = R_0` on :math:`(0,
    z_{max})`.

    What a population's redshift block is, is the analysis code's to say -- the package
    ships none and admits any -- and this is the stand-in the tests say it with. It is
    the whole of what the package asks of a rate: a distribution over one number whose
    ``log_prob`` is the rate as it stands, constant included, so that a
    :class:`~kokab_core.distributions.Blockwise` of a shape and this is a population.

    ``log_R_0_yr`` is the leaf and not :math:`R_0`, for the reason
    :class:`~kokab_core.distributions.ScaledDistribution` gives for
    ``log_factor``: a step in the log is a fraction of the rate wherever the rate lives,
    and the rate stays positive by construction. ``z_max`` is static because it is the
    support and not a parameter. The draw is uniform on the range, held one
    floating-point step inside the open support at both ends.
    """

    z_max: float = eqx.field(converter=float, static=True)
    log_R_0_yr: Array = eqx.field(converter=jnp.asarray)

    def __post_init__(self) -> None:
        self.batch_shape = jnp.shape(self.log_R_0_yr)
        self.event_shape = ()

    @property
    def support(self) -> Constraint:
        return constraints.open_interval(0.0, self.z_max)

    @property
    def R_0(self) -> Array:
        return jnp.exp(self.log_R_0_yr)

    @validate_sample
    def log_prob(self, value: Array) -> Array:
        return jnp.broadcast_to(self.log_R_0_yr, jnp.shape(value))

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        z = jrd.uniform(key, tuple(sample_shape) + self.batch_shape, maxval=self.z_max)
        zero, one = jnp.zeros((), z.dtype), jnp.ones((), z.dtype)
        z_max = jnp.asarray(self.z_max, z.dtype)
        return jnp.clip(z, jnp.nextafter(zero, one), jnp.nextafter(z_max, zero))

    def _serialize(self, group: h5py.Group) -> None:
        group.attrs["z_max"] = float(self.z_max)
        write_dataset(group, "log_R_0_yr", self.log_R_0_yr)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "FlatRate":
        return cls(
            z_max=read_float_attr(attrs, "z_max", group),
            log_R_0_yr=read_dataset(group, "log_R_0_yr"),
        )

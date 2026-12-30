# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The distributions here follow NumPyro's `numpyro.distributions.continuous`, and
# `tri_logabsdet` and `_batch_mahalanobis` below are taken from
# `numpyro.distributions.util`.
#
# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import h5py
from jax import numpy as jnp, random as jrd
from jax._src.numpy.util import promote_args_inexact, promote_dtypes_inexact
from jax.scipy.linalg import solve_triangular
from jaxtyping import Array, PRNGKeyArray

from .. import constraints
from ..constraints import Constraint, strict_check
from ..serialization import read_dataset, write_dataset
from ._base import Distribution, validate_sample


class Normal(Distribution):
    loc: Array = eqx.field(converter=jnp.asarray, default=0.0)
    scale: Array = eqx.field(converter=jnp.asarray, default=1.0)

    def __check_init__(self) -> None:
        strict_check(constraints.real, self.loc, "loc")
        strict_check(constraints.real, self.scale, "scale")
        strict_check(constraints.positive, self.scale, "scale")

    def __post_init__(self) -> None:
        self.batch_shape = jnp.broadcast_shapes(
            jnp.shape(self.loc), jnp.shape(self.scale)
        )

    @property
    def support(self) -> Constraint:
        return constraints.real

    @validate_sample
    def log_prob(self, value: Array) -> Array:
        value, loc, scale = promote_args_inexact(
            "kokab_core.distributions.Normal.log_prob",
            value,
            self.loc,
            self.scale,
        )
        scale_sqrd = jnp.square(scale)
        log_normalizer = jnp.log(2.0 * jnp.pi * scale_sqrd)
        quadratic = jnp.square(value - loc) / scale_sqrd
        return (log_normalizer + quadratic) / -2.0

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        eps = jrd.normal(key, shape=self.shape(sample_shape))
        return self.loc + eps * self.scale

    def _serialize(self, group: h5py.Group) -> None:
        write_dataset(group, "loc", self.loc)
        write_dataset(group, "scale", self.scale)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "Normal":
        return cls(
            loc=read_dataset(group, "loc"),
            scale=read_dataset(group, "scale"),
        )


# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0
def tri_logabsdet(a: Array) -> Array:
    """Evaluate the ``logabsdet`` of a triangular positive-definite matrix."""
    return jnp.log(jnp.diagonal(a, axis1=-1, axis2=-2)).sum(axis=-1)


# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0
def _batch_mahalanobis(bL: Array, bx: Array) -> Array:
    if bL.shape[:-1] == bx.shape:
        # no need to use the below optimization procedure
        solve_bL_bx = solve_triangular(bL, bx[..., None], lower=True).squeeze(-1)
        return jnp.sum(jnp.square(solve_bL_bx), -1)

    # NB: The following procedure handles the case: bL.shape = (i, 1, n, n), bx.shape = (i, j, n)
    # because we don't want to broadcast bL to the shape (i, j, n, n).

    # Assume that bL.shape = (i, 1, n, n), bx.shape = (..., i, j, n),
    # we are going to make bx have shape (..., 1, j,  i, 1, n) to apply batched tril_solve
    sample_ndim = bx.ndim - bL.ndim + 1  # size of sample_shape
    out_shape = jnp.shape(bx)[:-1]  # shape of output
    # Reshape bx with the shape (..., 1, i, j, 1, n)
    bx_new_shape = out_shape[:sample_ndim]
    for sL, sx in zip(bL.shape[:-2], out_shape[sample_ndim:]):
        bx_new_shape += (sx // sL, sL)
    bx_new_shape += (-1,)
    bx = jnp.reshape(bx, bx_new_shape)
    # Permute bx to make it have shape (..., 1, j, i, 1, n)
    permute_dims = (
        tuple(range(sample_ndim))
        + tuple(range(sample_ndim, bx.ndim - 1, 2))
        + tuple(range(sample_ndim + 1, bx.ndim - 1, 2))
        + (bx.ndim - 1,)
    )
    bx = jnp.transpose(bx, permute_dims)

    # reshape to (-1, i, 1, n)
    xt = jnp.reshape(bx, (-1,) + bL.shape[:-1])
    # permute to (i, 1, n, -1)
    xt = jnp.moveaxis(xt, 0, -1)
    solve_bL_bx = solve_triangular(bL, xt, lower=True)  # shape: (i, 1, n, -1)
    M = jnp.sum(solve_bL_bx**2, axis=-2)  # shape: (i, 1, -1)
    # permute back to (-1, i, 1)
    M = jnp.moveaxis(M, -1, 0)
    # reshape back to (..., 1, j, i, 1)
    M = jnp.reshape(M, bx.shape[:-1])
    # permute back to (..., 1, i, j, 1)
    permute_inv_dims = tuple(range(sample_ndim))
    for i in range(bL.ndim - 2):
        permute_inv_dims += (sample_ndim + i, len(out_shape) + i)
    M = jnp.transpose(M, permute_inv_dims)
    return jnp.reshape(M, out_shape)


class MultivariateNormal(Distribution):
    loc: Array = eqx.field(converter=jnp.asarray)
    cholesky: Array = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        strict_check(constraints.real, self.loc, "loc")
        strict_check(constraints.real, self.cholesky, "cholesky")
        # `cholesky` is the triangular factor `L` of the covariance, not the
        # covariance itself: everything below reads it as one, from the `lower=True`
        # triangular solve in the Mahalanobis term to the sum over its diagonal that
        # stands in for half the log-determinant. It is therefore triangular, and so
        # symmetric only when diagonal, which is why the positive-definiteness
        # constraint that applies to `L @ L.T` is the wrong one to impose here.
        strict_check(constraints.lower_cholesky, self.cholesky, "cholesky")

    def __post_init__(self) -> None:
        loc_shape = jnp.shape(self.loc)
        cholesky_shape = jnp.shape(self.cholesky)
        # Both parameters carry the event on their trailing axes, so a rank too low is
        # not a batch shape of `()` but a missing event, and would otherwise surface
        # far downstream as a broadcasting error inside the density.
        if len(loc_shape) < 1:
            raise ValueError(
                f"loc must have at least one axis, got shape {loc_shape}; a"
                " multivariate normal is defined on a vector"
            )
        if len(cholesky_shape) < 2:
            raise ValueError(
                f"cholesky must have at least two axes, got shape {cholesky_shape}"
            )
        if cholesky_shape[-1] != cholesky_shape[-2]:
            raise ValueError(
                f"cholesky must be square on its last two axes, got {cholesky_shape}"
            )
        if loc_shape[-1] != cholesky_shape[-1]:
            raise ValueError(
                f"loc has event size {loc_shape[-1]} but cholesky has event size"
                f" {cholesky_shape[-1]}"
            )
        # `loc` is laid out as `batch_shape + (n,)` and `cholesky` as
        # `batch_shape + (n, n)`, so the event axes dropped from each differ in
        # number.
        self.batch_shape = jnp.broadcast_shapes(loc_shape[:-1], cholesky_shape[:-2])
        self.event_shape = cholesky_shape[-1:]

    @property
    def support(self) -> Constraint:
        return constraints.real_vector

    @validate_sample
    def log_prob(self, value: Array) -> Array:
        # Only the dtypes are promoted here. `promote_args_inexact` would also
        # promote the shapes, which lines the arguments up to a common rank and
        # broadcasts them against one another -- but `value` and `loc` are vectors
        # while `cholesky` is a matrix, so they are not meant to broadcast together,
        # and pairing a batch of values against the matrix axes either raises or
        # silently produces a density for the wrong quantity.
        value, loc, cholesky = promote_dtypes_inexact(value, self.loc, self.cholesky)
        M = _batch_mahalanobis(cholesky, value - loc)
        half_log_det = tri_logabsdet(cholesky)
        normalize_term = half_log_det + 0.5 * cholesky.shape[-1] * jnp.log(2 * jnp.pi)
        return -0.5 * M - normalize_term

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        eps = jrd.normal(key, shape=self.shape(sample_shape))
        return self.loc + jnp.squeeze(
            jnp.matmul(self.cholesky, eps[..., jnp.newaxis]), axis=-1
        )

    def _serialize(self, group: h5py.Group) -> None:
        # The triangular factor, as it is held: writing the covariance it factors would
        # be the friendlier number to read out of the file, but it would have to be
        # factored again on the way back in, and a factorisation is not what was
        # written down.
        write_dataset(group, "loc", self.loc)
        write_dataset(group, "cholesky", self.cholesky)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "MultivariateNormal":
        return cls(
            loc=read_dataset(group, "loc"),
            cholesky=read_dataset(group, "cholesky"),
        )

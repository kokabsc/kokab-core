# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import numpy as np
from jax import lax, numpy as jnp
from jax._src.numpy.util import promote_args_inexact
from jax.core import Tracer
from jaxtyping import Array, ArrayLike


def not_jax_tracer(x: Array) -> bool:
    """Checks if ``x`` is not an array generated inside ``jit``, ``pmap``, ``vmap``, or
    ``lax_control_flow``.
    """
    # source: https://github.com/pyro-ppl/numpyro/blob/0791b1ffc51a61f8f4424997a4902b8aa92b835d/numpyro/util.py#L160-L164
    return not isinstance(x, Tracer)


def sum_rightmost(x: Array, dim: int) -> Array:
    """Sums out the ``dim`` rightmost axes of ``x``.

    ``dim == 0`` returns ``x`` unchanged, which is what makes this usable
    unconditionally wherever an event of some number of axes has to be reduced to one
    number per batch element.

    Parameters
    ----------
    x : Array
        Array to reduce.
    dim : int
        Number of trailing axes to sum over.

    Returns
    -------
    Array
        ``x`` summed over its ``dim`` trailing axes.

    Raises
    ------
    ValueError
        If ``dim`` is negative or exceeds the rank of ``x``.
    """
    if dim == 0:
        return x
    if dim < 0:
        raise ValueError(f"cannot sum over {dim} axes")
    if jnp.ndim(x) < dim:
        raise ValueError(
            f"cannot sum over {dim} trailing axes of an array of shape {jnp.shape(x)}"
        )
    return jnp.sum(x, axis=tuple(range(-dim, 0)))


def logsumexp_and_square(x: Array, axis: int) -> tuple[Array, Array]:
    r"""``logsumexp(x, axis)`` and ``logsumexp(2 * x, axis)`` from one pass over ``x``.

    The two reductions every weight sum here is read off -- the sum of the weights and
    the sum of their squares, for the estimate and for its variance -- shifted by one
    maximum: :math:`m + \log\sum_i e^{x_i - m}` and :math:`2m + \log\sum_i e^{2(x_i -
    m)}`, where two ``logsumexp`` calls would read ``x`` twice and shift the second by a
    maximum of its own. The shift is stopped from the gradient as
    :func:`jax.nn.logsumexp` stops its own, the result not depending on it, and a slice
    with no finite entry is shifted by zero so it comes out ``-inf`` as that function's
    does -- with the same gradient there, a NaN, which a caller with such a slice guards
    against as :class:`~kokab_core.distributions.Mixture` does.

    Parameters
    ----------
    x : Array
        Log weights, ``-inf`` where a weight is nothing.
    axis : int
        The axis reduced over.

    Returns
    -------
    tuple[Array, Array]
        The log of the sum of ``exp(x)`` and of ``exp(2 x)`` over ``axis``.
    """
    shift = lax.stop_gradient(jnp.max(x, axis=axis, keepdims=True))
    shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
    scaled = jnp.exp(x - shift)
    shift = jnp.squeeze(shift, axis=axis)
    return (
        shift + jnp.log(jnp.sum(scaled, axis=axis)),
        2.0 * shift + jnp.log(jnp.sum(jnp.square(scaled), axis=axis)),
    )


@jax.jit
def logsubexp(a: ArrayLike, b: ArrayLike) -> ArrayLike:
    r"""Compute :math:`\log(\exp(a) - \exp(b))` in a numerically stable way.

    Parameters
    ----------
    a : ArrayLike
        input array
    b : ArrayLike
        input array

    Returns
    -------
    ArrayLike
        The value of :math:`\log(\exp(a) - \exp(b))`.
    """
    a, b = promote_args_inexact("logsubexp", a, b)
    return lax.add(a, lax.log1p(lax.neg(lax.exp(lax.sub(b, a)))))


def as_nested_tuples(value: Any) -> Any:
    """A nested list as nested tuples, so that it is hashable.

    What ``np.asarray(x).tolist()`` hands back is a list of lists of Python numbers, and
    a static field -- the one place an array's *values* have to be carried without the
    array -- has to hold something hashable, which a list is not.
    """
    if isinstance(value, list):
        return tuple(as_nested_tuples(item) for item in value)
    return value


# Copyright 2023 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0
def to_structured(data: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """Converts a 2D array to a structured array with given field names.

    Parameters
    ----------
    data : np.ndarray
        2D array of shape (n_samples, n_features).
    names : Sequence[str]
        List of field names for the structured array.

    Returns
    -------
    np.ndarray
        Structured array with fields named according to ``names``.
    """
    dtype = [(n, "<f8") for n in names]
    return np.rec.fromarrays(data.T, dtype=dtype)


# Copyright 2023 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0
def from_structured(data: np.ndarray) -> tuple[np.ndarray, Sequence[str]]:
    """Converts a structured array to a 2D array.

    Parameters
    ----------
    data : np.ndarray
        Structured array.

    Returns
    -------
    tuple[np.ndarray, Sequence[str]]
        A tuple containing:

        - 2D array of shape (n_samples, n_features).
        - List of field names from the structured array.
    """
    return np.vstack([data[name] for name in data.dtype.names]).T, data.dtype.names


def read_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    """The object a JSON file holds.

    A configuration is one JSON object, its fields by name, so a file that is missing,
    is not JSON, or is JSON of another kind is the same thing to whoever passed its
    path: a statement about that file.

    Raises
    ------
    ConfigurationError
        If the file cannot be read, is not JSON, or does not hold an object.
    """
    from .data.errors import (
        ConfigurationError,  # at call time: data imports this module
    )

    name = os.fspath(path)
    try:
        with open(name, encoding="utf-8") as file:
            content = json.load(file)
    except OSError as error:
        raise ConfigurationError(f"'{name}' cannot be read: {error}") from error
    except json.JSONDecodeError as error:
        raise ConfigurationError(f"'{name}' is not valid JSON: {error}") from error
    if not isinstance(content, dict):
        raise ConfigurationError(
            f"'{name}' holds a JSON {type(content).__name__}, and a configuration is"
            " an object: its fields by name"
        )
    return content


def write_json(json_file: str, content: dict) -> None:
    """Write a dictionary to a json file.

    Parameters
    ----------
    json_file : str
        path of the json file
    content : dict
        content to write to the json file

    Raises
    ------
    ValueError
        If the file is not writable or if the content is not a valid json serializable object
    """
    try:
        with open(json_file, "w") as f:
            json.dump(content, f, indent=4)
    except (FileNotFoundError, TypeError) as e:
        raise ValueError(f"Error writing configuration: {e}")


def normalize_path(raw_path: str | os.PathLike) -> Path:
    """Expand environment variables and ``~``, then resolve to an absolute path.

    Parameters
    ----------
    raw_path : str | os.PathLike
        The path to normalize, possibly containing shell variables (``$HOME/data``)
        or a leading tilde (``~/docs``).

    Returns
    -------
    Path
        A fully resolved, absolute :class:`pathlib.Path`.

    Examples
    --------
    .. code-block:: python

        >>> normalize_path("$HOME/documents/data.csv")  # doctest: +SKIP
        PosixPath('/home/user/documents/data.csv')
        >>> normalize_path(Path("~/Desktop/test.txt"))  # doctest: +SKIP
        PosixPath('/home/user/Desktop/test.txt')
    """
    path_str = os.fspath(raw_path)

    # Expand shell variables ($VAR)
    expanded = os.path.expandvars(path_str)

    # Expand tilde (~) and resolve to an absolute path
    return Path(expanded).expanduser().resolve()

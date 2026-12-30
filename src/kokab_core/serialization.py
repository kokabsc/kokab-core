# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

r"""How everything this package holds is written down, and read back.

There is one form and it is HDF5, which is what every helper below is typed on; the
format is the choice this module has made rather than the subject it is about.
:meth:`Serializable.serialize` and :meth:`Serializable.deserialize` are the whole of the
API, and a group written through them is self-describing: it carries the name of the
class it was written from and everything that class needs to be built again, so reading
it is a lookup from that name back to the class rather than a question the caller has to
answer.

That is the whole difference between this and ``equinox.tree_serialise_leaves``, which
pours leaves into a tree the reader must already hold: a model read back from here needs
nothing but the file, whereas one read back from leaves needs the code that built it,
configured exactly as it was. That function is nothing this module wraps -- it is called
directly by whoever wants the cheaper route, and keeps its own spelling.

Two layers make that work, and they are what the sections below are:

* :class:`Serializable`, which every distribution and bijection inherits. It writes
  the class name and hands the group to the class's own hooks, so a new one of any of
  them needs only those two hooks and no knowledge of files at all.
* the leaf helpers, which write the arrays of a module against its structure. A network
  is written as its configuration and its weights, and read back by building the
  configuration and pouring the weights in, which is the one part of this that does work
  the way ``equinox.tree_serialise_leaves`` does -- the difference being that the
  configuration comes out of the same file.
"""

import contextlib
import json
import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any, ClassVar, Literal, Self

import equinox as eqx
import h5py
import jax
import numpy as np
from jax import numpy as jnp
from jaxtyping import Array

from . import constraints
from .constraints import Constraint


#: What a group may be addressed by: the path of a file, or a file or group already
#: open. A path is opened and closed here; anything already open is left as it is
#: found, since it is the caller's.
Target = str | os.PathLike[str] | h5py.File | h5py.Group

#: The modes a file may be opened in to be written to.
WriteMode = Literal["r+", "w", "w-", "a"]

#: The group paths that name a file's root, which cannot be deleted and so are the one
#: exception to a group being replaced rather than merged with.
_ROOT = ("/", ".")


# ---------------------------------------------------------------------------
# Files, groups, attributes and datasets
# ---------------------------------------------------------------------------


def open_target(target: Target, mode: WriteMode | Literal["r"] = "r"):
    r"""``target`` as a context manager over the file or group it names.

    A path is opened in ``mode`` and closed on the way out; a file or group that is
    already open is yielded as it is and left open, since closing something the caller
    handed in would be closing something it still holds.

    Parameters
    ----------
    target : Target
        Path or file descriptor of the HDF5 file to open.
    mode : WriteMode | Literal["r"], optional
        The mode to open a path in, by default ``"r"``. Ignored unless ``target`` is a
        path.

    Returns
    -------
    contextlib.AbstractContextManager
        A context manager over the file or group.
    """
    if isinstance(target, (str, os.PathLike)):
        return h5py.File(os.fspath(target), mode)
    return contextlib.nullcontext(target)


def read_attrs(group: h5py.Group) -> dict:
    r"""The attributes of ``group``, as the Python values they were written from.

    ``h5py`` hands back what the file holds -- a ``numpy`` scalar for a number, and
    bytes for a string written by something that writes them that way -- and a shape is
    written as JSON, so this is the one place both are undone; everything downstream
    reads a plain dict. A string that is not JSON is the string it is, since a class
    name is exactly that.
    """
    attrs = {}
    for key, value in group.attrs.items():
        if isinstance(value, np.generic):
            value = value.item()
        elif isinstance(value, bytes):
            value = value.decode("utf-8")
        elif isinstance(value, np.integer):
            value = int(value)
        elif isinstance(value, np.floating):
            value = float(value)
        elif isinstance(value, np.bool_):
            value = bool(value)
        elif isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        attrs[key] = value
    return attrs


def required_attr(attrs: dict, key: str, group: h5py.Group) -> Any:
    r"""``attrs[key]``, as a ``ValueError`` rather than a ``KeyError`` when absent.

    Everything read here comes off a file, which may have been written by anything at
    all; a missing key is therefore a statement about the file rather than a bug in the
    caller, and is reported as one.
    """
    if key not in attrs:
        raise ValueError(
            f"group '{group.name}' has no '{key}' attribute, so it does not hold what"
            " it would have to for the class it names to be built again"
        )
    return attrs[key]


def read_shape_attr(attrs: dict, key: str, group: h5py.Group) -> tuple[int, ...]:
    r"""``attrs[key]`` as a shape, i.e. as a tuple of integers.

    A shape is written as a JSON list and comes back as one, so anything else in its
    place is a file that was not written here and is reported as such rather than left
    to fail as a ``TypeError`` somewhere further in.
    """
    value = required_attr(attrs, key, group)
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(size, int) and not isinstance(size, bool) for size in value
    ):
        raise ValueError(
            f"the '{key}' attribute of group '{group.name}' is {value!r}, which is not"
            " a shape"
        )
    return tuple(value)


def write_shape_attr(group: h5py.Group, key: str, shape: Sequence[int]) -> None:
    r"""Writes ``shape`` to the ``key`` attribute of ``group``, as a JSON list.

    JSON rather than an array of integers because a shape may hold ``numpy`` scalars,
    and because an attribute that is one number and an attribute that is a shape of one
    axis are then not the same thing on disk.
    """
    group.attrs[key] = json.dumps([int(size) for size in shape])


#: One integer, a row of them, or rows of rows: a setting that is one number for a
#: whole model, one a component, or one a pair of components.
Integers = int | tuple["Integers", ...]


def _as_integers(value: Any) -> Integers | None:
    """``value`` with every list a tuple, or ``None`` where something in it is not an
    integer.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if not isinstance(value, (list, tuple)):
        return None
    members = tuple(_as_integers(member) for member in value)
    return None if any(member is None for member in members) else members


def read_integers_attr(attrs: dict, key: str, group: h5py.Group) -> Integers:
    r"""``attrs[key]`` as one integer or as nested tuples of them.

    What :func:`write_integers_attr` wrote: a setting that is one number where a model
    states one and a row or a table where it states several, so that a file from before
    the setting could be several -- which holds the one number -- reads as it always
    did.
    """
    value = _as_integers(required_attr(attrs, key, group))
    if value is None:
        raise ValueError(
            f"the '{key}' attribute of group '{group.name}' is {attrs[key]!r}, which is"
            " neither an integer nor rows of them"
        )
    return value


def write_integers_attr(group: h5py.Group, key: str, value: Integers) -> None:
    r"""Writes ``value`` to the ``key`` attribute of ``group``: one integer as the
    number it is, rows of them as JSON.
    """
    integers = _as_integers(value)
    if integers is None:
        raise ValueError(
            f"the '{key}' of group '{group.name}' is {value!r}, which is neither an"
            " integer nor rows of them"
        )
    group.attrs[key] = integers if isinstance(integers, int) else json.dumps(integers)


def read_int_attr(attrs: dict, key: str, group: h5py.Group) -> int:
    r"""``attrs[key]`` as an integer, which a ``bool`` is not taken for."""
    value = required_attr(attrs, key, group)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"the '{key}' attribute of group '{group.name}' is {value!r}, which is not"
            " an integer"
        )
    return value


def read_float_attr(attrs: dict, key: str, group: h5py.Group) -> float:
    r"""``attrs[key]`` as a number, an integer being one."""
    value = required_attr(attrs, key, group)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(
            f"the '{key}' attribute of group '{group.name}' is {value!r}, which is not"
            " a number"
        )
    return float(value)


def read_bool_attr(attrs: dict, key: str, group: h5py.Group) -> bool:
    r"""``attrs[key]`` as a flag."""
    value = required_attr(attrs, key, group)
    if not isinstance(value, bool):
        raise ValueError(
            f"the '{key}' attribute of group '{group.name}' is {value!r}, which is not"
            " a flag"
        )
    return value


def read_str_attr(attrs: dict, key: str, group: h5py.Group) -> str:
    r"""``attrs[key]`` as a string."""
    value = required_attr(attrs, key, group)
    if not isinstance(value, str):
        raise ValueError(
            f"the '{key}' attribute of group '{group.name}' is {value!r}, which is not"
            " a string"
        )
    return value


def write_dataset(group: h5py.Group, name: str, data: Array) -> None:
    r"""Writes ``data`` to the ``name`` dataset of ``group``, over what was there.

    Replacing rather than refusing is what lets something be written twice to the root
    group, which :meth:`Serializable.serialize` cannot delete on the way in. Every other
    group is deleted before it is written, so there is nothing left there to replace.
    """
    if name in group:
        del group[name]
    group.create_dataset(name, data=np.asarray(data))


def append_to_dataset(group: h5py.Group, name: str, data: Array, *, start: int) -> None:
    r"""Writes ``data`` into the ``name`` dataset of ``group`` at ``start``, growing it.

    :func:`write_dataset` for something arrived at a piece at a time. The difference is
    that it does not delete what is there: HDF5 does not reclaim the space a deleted
    dataset held, so a trace rewritten whole after every draw of a long run leaves the
    file carrying every earlier version of itself. This resizes and writes the new tail
    in place, so the file grows by what was added and nothing else.

    The dataset is created on the first call, chunked and unbounded along its first
    axis, from ``data``'s dtype and trailing shape -- the length is not known when the
    header is written, and a run that is killed should leave a dataset as long as the
    part of it that happened rather than one padded out to the length that was planned.
    """
    values = np.asarray(data)
    if name not in group:
        group.create_dataset(
            name,
            shape=(0, *values.shape[1:]),
            maxshape=(None, *values.shape[1:]),
            dtype=values.dtype,
            chunks=True,
        )
    dataset = group[name]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(
            f"'{dataset.name}' is a {type(dataset).__name__} and not a dataset, so"
            " there is nothing there to append to"
        )
    dataset.resize(start + len(values), axis=0)
    dataset[start:] = values


def read_dataset(group: h5py.Group, name: str) -> Array:
    r"""The ``name`` dataset of ``group``, as a ``ValueError`` when it is absent.

    A parameter missing from a group that claims to hold something is a statement about
    the file rather than a bug in the caller, for the reason :func:`required_attr`
    gives, and is reported the same way.
    """
    if name not in group:
        raise ValueError(
            f"group '{group.name}' has no '{name}' dataset, so it does not hold the"
            " parameters of the class it names"
        )
    return np.asarray(group[name][()])  # type: ignore


# ---------------------------------------------------------------------------
# Everything of this package's own
# ---------------------------------------------------------------------------


#: The constraints a bijection may carry as configuration, by the name each is written
#: under: the real line, and the half-lines and intervals, whose bounds are datasets
#: so that array-valued ones are written as arrays. Matched by exact class, since the
#: closed half-line and the open interval subclass the other kind.
_CONSTRAINT_KINDS: tuple[tuple[str, type[Constraint], tuple[str, ...]], ...] = (
    ("real", type(constraints.real), ()),
    ("greater_than", constraints.greater_than, ("lower_bound",)),
    ("greater_than_eq", constraints.greater_than_eq, ("lower_bound",)),
    ("less_than", constraints.less_than, ("upper_bound",)),
    ("less_than_eq", constraints.less_than_eq, ("upper_bound",)),
    ("interval", constraints.interval, ("lower_bound", "upper_bound")),
    ("open_interval", constraints.open_interval, ("lower_bound", "upper_bound")),
)
_CONSTRAINT_ATTR = "constraint"


def write_constraint(group: h5py.Group, name: str, constraint: Constraint) -> None:
    r"""Writes ``constraint`` as the ``name`` subgroup of ``group``.

    A constraint is not a :class:`Serializable` -- it is a predicate a bijection or a
    distribution carries, not a thing with a registry of its own -- and the ones a
    bijection is configured with are few: the real line, a half-line, an interval. So
    they are written by kind, the kind as an attribute and each bound as a dataset, and
    anything else is refused by name rather than written as something it is not.

    Parameters
    ----------
    group : h5py.Group
        Where to write.
    name : str
        The subgroup to write to, replaced if it is there.
    constraint : Constraint
        One of the kinds above.

    Raises
    ------
    ValueError
        If ``constraint`` is of a kind this does not write.
    """
    for kind, cls, bounds in _CONSTRAINT_KINDS:
        if type(constraint) is cls:
            break
    else:
        raise ValueError(
            f"{constraint!r} is not a constraint that is written to a file; the ones"
            f" that are: {[kind for kind, _, _ in _CONSTRAINT_KINDS]}"
        )
    if name in group:
        del group[name]
    subgroup = group.require_group(name)
    subgroup.attrs[_CONSTRAINT_ATTR] = kind
    for bound in bounds:
        write_dataset(subgroup, bound, getattr(constraint, bound))


def read_constraint(group: h5py.Group, name: str) -> Constraint:
    r"""The constraint written to the ``name`` subgroup of ``group`` by
    :func:`write_constraint`.

    Raises
    ------
    ValueError
        If the subgroup is absent, or names a kind this does not read.
    """
    if name not in group:
        raise ValueError(
            f"'{group.name}' has no '{name}' group, so it does not say what constraint"
            " was written there"
        )
    subgroup = group[name]
    kind = read_attrs(subgroup).get(_CONSTRAINT_ATTR)
    for known, cls, bounds in _CONSTRAINT_KINDS:
        if kind == known:
            if not bounds:
                return constraints.real
            return cls(*(read_dataset(subgroup, bound) for bound in bounds))
    raise ValueError(
        f"'{subgroup.name}' says it holds a '{kind}' constraint, and the kinds that are"
        f" read are {[kind for kind, _, _ in _CONSTRAINT_KINDS]}"
    )


class Serializable(eqx.Module):
    r"""A module written as its class name and whatever that class needs to be rebuilt.

    Subclassing is the whole of what registers a class to be read back, and the two
    hooks below are the whole of what a subclass says about itself: ``_serialize`` puts
    the parameters in a group already tagged with the class, and ``_deserialize`` builds
    the class from a group that was. Everything else -- opening the file, replacing what
    was at the path, tagging the group, resolving the name back to a class, removing a
    group whose write failed partway through -- is the same for all of them and is done
    here.

    Roots and registries
    --------------------
    A group is tagged under the attribute its root declares -- ``distribution``,
    ``bijection``, ``run`` -- and resolved against the registry that
    same root declares, so the namespaces are separate: a ``Chain`` of bijections
    and a hypothetical ``Chain`` of distributions could coexist, and neither could be
    read where the other was expected. A root is any class that sets ``_REGISTRY`` and
    ``_CLASS_ATTR`` in its own body; everything under it is registered in that registry
    under its class name.

    Reading is therefore narrowed by the class it is called on rather than steered by
    it: ``Bijection.deserialize(path)`` returns whatever bijection is there, and
    ``Chain.deserialize(path)`` returns the same thing but refuses anything that is not
    a ``Chain``.
    """

    #: Every subclass of the root, under the name a written group is tagged with. A
    #: group on disk is parameters and a name, so reading one back is a lookup from
    #: that name to the class that knows what the parameters mean.
    _REGISTRY: ClassVar[dict[str, Any]]

    #: The attribute that name is written under.
    _CLASS_ATTR: ClassVar[str]

    def __init_subclass__(cls, **kwargs) -> None:
        r"""Registers ``cls`` under its name, so that a file can name it.

        Subclassing is the moment the name comes into existence, which is why the
        registry is filled here rather than by a decorator that would have to be
        remembered on every class.
        """
        super().__init_subclass__(**kwargs)
        registry = getattr(cls, "_REGISTRY", None)
        if registry is None:
            raise TypeError(
                f"{cls.__module__}.{cls.__qualname__} declares no _REGISTRY and"
                " inherits none, so there is nowhere for a file naming it to be"
                " resolved against"
            )
        registered = registry.get(cls.__name__)
        # Two different classes of one name would make a group tagged with it
        # ambiguous, and the loser would be whichever was imported first. Re-importing
        # the same module is not that -- it rebuilds a class equal to the old one in
        # everything but identity -- so it passes through.
        if registered is not None and (
            registered.__module__,
            registered.__qualname__,
        ) != (cls.__module__, cls.__qualname__):
            raise ValueError(
                f"{cls.__module__}.{cls.__qualname__} and"
                f" {registered.__module__}.{registered.__qualname__} are both called"
                f" {cls.__name__!r}, so a group tagged with that name would be"
                " ambiguous"
            )
        registry[cls.__name__] = cls

    def serialize(
        self,
        target: Target,
        group_path: str = "/",
        mode: WriteMode = "a",
    ) -> None:
        r"""Writes this to ``group_path`` of an HDF5 file.

        The group is written as its class name and its parameters, which is everything
        :meth:`deserialize` needs to build it again:

        * the class attribute -- ``distribution``, ``bijection``,
          ``run``, whichever this is one of -- is the class name, and is joined by
          whatever else the class carries that is not a parameter, such as a
          distribution's shapes;
        * every array-valued parameter is a dataset named after its field;
        * everything held that is itself written this way is a subgroup of the same
          form, so a ``Chain`` is a group whose numbered subgroups are its members and a
          model over a network is a group whose ``network`` subgroup is its network.

        Nothing about the enclosing file is assumed: several things may be written to
        one file at different paths, and a path may be reused, in which case what was
        there before is removed rather than merged with -- a ``Normal`` written over an
        ``Independent`` would otherwise be read back with a stale ``base_dist`` sitting
        beside it. The same holds when the write fails partway through: the group is
        removed rather than left half written. The root group is the one exception to
        both, since it cannot be deleted; pass ``mode="w"`` to write to the root of a
        file that may already hold something.

        Parameters
        ----------
        target : Target
            Path or file descriptor to the HDF5 file to write to.
        group_path : str, optional
            The path of the group to write to, by default ``"/"``.
        mode : WriteMode, optional
            The mode in which to open the HDF5 file, by default ``"a"``. Ignored unless
            ``target`` is a path.

        Raises
        ------
        NotImplementedError
            If this, or something it holds, has no HDF5 form.
        """
        group_path = group_path.strip() or "/"
        with open_target(target, mode) as f:
            if group_path not in _ROOT and group_path in f:
                del f[group_path]
            group = f.require_group(group_path)
            try:
                group.attrs[self._CLASS_ATTR] = type(self).__name__
                self._write_metadata(group)
                self._serialize(group)
            except Exception:
                # A group tagged with a class but missing its parameters is worse than
                # no group at all: it is a file that reads as a corrupt object rather
                # than as an absent one. The most common way to get one is something
                # holding a module that refuses only once the write has reached it.
                if group_path not in _ROOT:
                    del f[group_path]
                raise

    @classmethod
    def deserialize(cls, target: Target, group_path: str = "/") -> Self:
        r"""What was written at ``group_path`` of an HDF5 file.

        The class comes from the group rather than from the caller, so
        ``Bijection.deserialize(path)`` reads back whatever was written there. Calling
        it on a subclass narrows what is acceptable instead of choosing how the group is
        read: ``Chain.deserialize(path)`` returns a ``Chain`` and refuses a group
        holding anything else, which is the difference between reading a file and
        reading the file that was expected.

        Parameters
        ----------
        target : Target
            Path or file descriptor to the HDF5 file to read from.
        group_path : str, optional
            The path of the group to read from, by default ``"/"``.

        Returns
        -------
        Self
            What the group holds.

        Raises
        ------
        ValueError
            If ``group_path`` is absent, holds something other than a ``cls`` written
            this way, or holds parameters that do not describe what it says they do.
        NotImplementedError
            If what is written there has no HDF5 form.
        """
        group_path = group_path.strip() or "/"
        with open_target(target, "r") as f:
            if group_path not in f:
                raise ValueError(f"Group path '{group_path}' not found in '{target}'.")
            group = f[group_path]
            if not isinstance(group, h5py.Group):
                raise ValueError(
                    f"'{group_path}' is a {type(group).__name__} rather than a group,"
                    f" so it does not hold a {cls._CLASS_ATTR}"
                )
            attrs = read_attrs(group)
            name = required_attr(attrs, cls._CLASS_ATTR, group)
            if not isinstance(name, str):
                raise ValueError(
                    f"the '{cls._CLASS_ATTR}' attribute of '{group_path}' is a"
                    f" {type(name).__name__} rather than a class name"
                )
            klass = cls._REGISTRY.get(name)
            if klass is None:
                raise ValueError(
                    f"'{group_path}' holds a {cls._CLASS_ATTR} called {name!r}, which"
                    f" is not a {cls._CLASS_ATTR} this package knows of; it must be"
                    " imported before it can be read"
                )
            if not issubclass(klass, cls):
                raise ValueError(
                    f"'{group_path}' holds a {name}, which is not a {cls.__name__}"
                )
            obj = klass._deserialize(group, attrs)
            obj._check_metadata(group, attrs)
        return obj  # pyright: ignore[reportReturnType]

    def _write_metadata(self, group: h5py.Group) -> None:
        r"""Writes what the class carries besides its name and its parameters.

        A root overrides this together with ``_check_metadata`` when it has something
        every one of its classes writes -- a distribution writes its two shapes here --
        and the pair is then the same for all of them, which is what keeps it out of the
        per-class hooks below.
        """
        return None

    def _check_metadata(self, group: h5py.Group, attrs: dict) -> None:
        r"""Fails unless what ``_write_metadata`` wrote describes ``self``."""
        return None

    def _serialize(self, group: h5py.Group) -> None:
        r"""Writes the parameters to a group already tagged with the class.

        This and ``_deserialize`` are the pair a class implements; the two public
        methods above are the same for every one of them.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement HDF5 serialization"
        )

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> Self:
        r"""What ``group`` holds, given its already-read ``attrs``."""
        raise NotImplementedError(
            f"{cls.__name__} does not implement HDF5 deserialization"
        )


# ---------------------------------------------------------------------------
# Sequences
#
# A `Chain` holds bijections and a `Blockwise` holds distributions, and neither
# is a mapping from names: the order is the whole of what they mean. HDF5 groups are
# unordered and iterate their members as sorted strings, under which `"10"` comes
# before `"2"`, so the members are addressed by index rather than iterated and the
# count is written down to say how many there are.
# ---------------------------------------------------------------------------


#: The attribute a sequence's length is written under.
_LENGTH_ATTR = "length"


def write_sequence(
    group: h5py.Group,
    name: str,
    items: Sequence[Any],
    write_item: Callable[[Any, h5py.Group, str], None],
) -> None:
    r"""Writes ``items`` as the numbered subgroups of the ``name`` subgroup of ``group``.

    Parameters
    ----------
    group : h5py.Group
        The group to write the sequence into.
    name : str
        The name of the subgroup that holds it.
    items : Sequence[Any]
        What to write, in order.
    write_item : Callable[[Any, h5py.Group, str], None]
        Writes one item to a named subgroup of a group.
    """
    # Replaced rather than merged with, for the reason a group is: a chain of two
    # written over a chain of five would otherwise keep the last three beside it.
    if name in group:
        del group[name]
    subgroup = group.require_group(name)
    subgroup.attrs[_LENGTH_ATTR] = len(items)
    for i, item in enumerate(items):
        write_item(item, subgroup, str(i))


def sequence_group(group: h5py.Group, name: str) -> h5py.Group:
    r"""The ``name`` subgroup of ``group``, as a ``ValueError`` when it is not a
    sequence's.

    The half of reading a sequence that says where it is, split from the half that says
    what is in it so that a reader taking one member at a time can ask the two questions
    at different moments.
    """
    if name not in group:
        raise ValueError(
            f"group '{group.name}' has no '{name}' subgroup, so it does not hold the"
            " sequence the class it names is built from"
        )
    subgroup = group[name]
    if not isinstance(subgroup, h5py.Group):
        raise ValueError(
            f"'{subgroup.name}' is a {type(subgroup).__name__} rather than a group, so"
            " it does not hold a sequence"
        )
    return subgroup


def sequence_length(group: h5py.Group, name: str) -> int:
    r"""How many members the sequence in the ``name`` subgroup of ``group`` says it has.

    What it says rather than what it holds, for the reason :func:`read_sequence` gives.
    """
    subgroup = sequence_group(group, name)
    length = read_int_attr(read_attrs(subgroup), _LENGTH_ATTR, subgroup)
    if length < 0:
        raise ValueError(
            f"'{subgroup.name}' says it holds {length} items, which is not a length"
        )
    return length


def open_sequence(group: h5py.Group, name: str) -> h5py.Group:
    r"""An empty sequence in the ``name`` subgroup of ``group``, over what was there.

    :func:`write_sequence`'s first half, for a sequence whose members are not all in
    hand when it starts: this writes the header a reader needs and
    :func:`append_to_sequence` adds one member at a time. The subgroup is replaced
    rather than merged with, for the reason :func:`write_sequence` gives.
    """
    if name in group:
        del group[name]
    subgroup = group.require_group(name)
    subgroup.attrs[_LENGTH_ATTR] = 0
    return subgroup


def append_to_sequence(
    group: h5py.Group,
    name: str,
    index: int,
    item: Any,
    write_item: Callable[[Any, h5py.Group, str], None],
) -> None:
    r"""Writes ``item`` as the next member of the sequence :func:`open_sequence` began.

    The member is written before the length is raised to include it, so the file never
    claims a member it does not hold: a run killed partway through a write leaves a
    sequence one member shorter than it reached, which reads, rather than one member
    that does not, which does not.

    Parameters
    ----------
    group : h5py.Group
        The group the sequence was opened in.
    name : str
        The name of the subgroup that holds it.
    index : int
        Which member this is. It is the sequence's current length, and is asked for
        rather than worked out so that a caller thinning a loop is told when its
        arithmetic and the file have come apart.
    item : Any
        What to write.
    write_item : Callable[[Any, h5py.Group, str], None]
        Writes one item to a named subgroup of a group.

    Raises
    ------
    ValueError
        If the subgroup is absent, says nothing about its length, or is not ``index``
        members long.
    """
    subgroup = sequence_group(group, name)
    length = sequence_length(group, name)
    if index != length:
        raise ValueError(
            f"'{subgroup.name}' holds {length} members, so the next one is number"
            f" {length}; got {index}"
        )
    write_item(item, subgroup, str(index))
    subgroup.attrs[_LENGTH_ATTR] = index + 1


def read_sequence(
    group: h5py.Group,
    name: str,
    read_item: Callable[[h5py.Group, str], Any],
) -> tuple[Any, ...]:
    r"""The sequence :func:`write_sequence` wrote to the ``name`` subgroup of ``group``.

    The written length is what the members are read against, rather than whatever the
    subgroup happens to hold: a member missing from the middle of a chain would
    otherwise come back as a shorter chain, which is a different bijection rather than
    a broken file.

    Parameters
    ----------
    group : h5py.Group
        The group the sequence was written into.
    name : str
        The name of the subgroup that holds it.
    read_item : Callable[[h5py.Group, str], Any]
        Reads one item from a named subgroup of a group.

    Returns
    -------
    tuple[Any, ...]
        The items, in the order they were written.

    Raises
    ------
    ValueError
        If the subgroup is absent, says nothing about its length, or does not hold the
        members that length calls for.
    """
    subgroup = sequence_group(group, name)
    length = sequence_length(group, name)
    expected = {str(i) for i in range(length)}
    if set(subgroup) != expected:
        raise ValueError(
            f"'{subgroup.name}' says it holds {length} items, so it must hold exactly"
            f" the subgroups {sorted(expected)}, and it holds {sorted(subgroup)}"
        )
    return tuple(read_item(subgroup, str(i)) for i in range(length))


# ---------------------------------------------------------------------------
# Weights
#
# A network is written as its configuration and its weights: the configuration is what
# rebuilds the structure, and the weights are then poured into it. The alternative --
# writing the arrays and working the structure out from them -- would make the file
# describe an `equinox` module rather than the network it is, and would have to be
# revisited every time one gained a field.
# ---------------------------------------------------------------------------


def _leaf_name(path: Iterable[Any]) -> str:
    r"""The dataset name a leaf at ``path`` of a module is written under.

    ``layers.0.weight`` rather than JAX's own ``.layers[0].weight``: the name is read by
    whoever opens the file, and the punctuation of a Python expression is not what it is
    for. ``/`` is what separates groups in HDF5 and so cannot appear in a name at all.
    """
    parts = []
    for key in path:
        if isinstance(key, jax.tree_util.GetAttrKey):
            part = key.name
        elif isinstance(key, jax.tree_util.SequenceKey):
            part = str(key.idx)
        elif isinstance(key, jax.tree_util.DictKey):
            part = str(key.key)
        else:
            raise NotImplementedError(
                f"a leaf held at {key!r} has no name that can be written to HDF5"
            )
        if "/" in part:
            raise NotImplementedError(
                f"a leaf held at {part!r} has no name that can be written to HDF5,"
                " since '/' separates groups"
            )
        parts.append(part)
    return ".".join(parts)


def write_leaves(module: eqx.Module, group: h5py.Group) -> None:
    r"""Writes every array of ``module`` to ``group``, named after where it is held.

    Parameters
    ----------
    module : eqx.Module
        The module whose arrays are written.
    group : h5py.Group
        The group to write them into.
    """
    for path, leaf in jax.tree_util.tree_leaves_with_path(
        eqx.filter(module, eqx.is_array)
    ):
        write_dataset(group, _leaf_name(path), leaf)


def read_leaves(template: eqx.Module, group: h5py.Group) -> eqx.Module:
    r"""``template`` with every one of its arrays replaced by the one ``group`` holds.

    The template is what the file's configuration builds, so it already has the right
    structure and the right shapes; the arrays it was initialised with are thrown away
    and only their shapes are kept, as the statement the datasets are checked against.
    A file whose configuration and whose weights disagree is refused here rather than
    read into a network that would fail at its first call.

    Parameters
    ----------
    template : eqx.Module
        A module of the structure the group was written from.
    group : h5py.Group
        The group the arrays were written into.

    Returns
    -------
    eqx.Module
        The template holding the arrays of the file.

    Raises
    ------
    ValueError
        If an array is missing, or is not of the shape the template calls for.
    """
    arrays, static = eqx.partition(template, eqx.is_array)

    def read_leaf(path: Iterable[Any], leaf: Array) -> Array:
        name = _leaf_name(path)
        value = jnp.asarray(read_dataset(group, name))
        if jnp.shape(value) != jnp.shape(leaf):
            raise ValueError(
                f"the '{name}' dataset of group '{group.name}' is of shape"
                f" {jnp.shape(value)}, but the configuration written beside it calls"
                f" for {jnp.shape(leaf)}"
            )
        return value

    return eqx.combine(jax.tree_util.tree_map_with_path(read_leaf, arrays), static)

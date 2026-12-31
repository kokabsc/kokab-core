# Copyright 2023 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import enum


@enum.unique
class Parameters(str, enum.Enum):
    r"""The names of the event coordinates, as one vocabulary rather than as strings.

    A parameter is named in a file's column header, in the list a network was trained
    against, in the order a population's blocks lay its event out, and in whatever
    configuration says which of those is which. All of them have to agree on a string.
    Spelled out as strings they agree by luck: ``mass_1`` is a detector-frame mass and
    ``mass_1_source`` is a source-frame one, and an estimator handed the wrong one of
    the two reads a real column, finds real numbers in it, and returns an answer wrong
    by a factor of :math:`(1+z)` with nothing anywhere to say so. Spelled as members of
    this enum they agree by construction, and a name that does not exist fails at the
    line that writes it rather than several layers below it.

    A member *is* its string. This subclasses :class:`str`, so a member goes wherever a
    name goes -- into an f-string, into a ``dict``, into a NumPy bytes column, into the
    ``parameters`` of a loader's configuration -- and nothing
    downstream has to be taught what an enum is. What is bought over a bare string is
    that the vocabulary is closed, written once, and spelled the same way by everything
    that reads it.

    The three methods
    -----------------
    ``__str__`` is the one that changes anything. A ``str``-mixin enum's ``str()`` is
    ``"Parameters.REDSHIFT"`` on every Python this package supports, and that string is
    what reaches an error message, a log line, or anything that formats a name;
    returning the value keeps a member indistinguishable from its spelling there too.

    ``__eq__`` and ``__hash__`` write down what the mixin already provides rather than
    adding it -- comparison and hashing by value, on 3.12, 3.13 and 3.14 alike. That is
    deliberate. The property is what everything here relies on, it is not readable off
    the class statement, and ``enum``'s treatment of mixins has been revisited more than
    once between versions; written down, ``{Parameters.REDSHIFT: ...}["redshift"]``
    cannot quietly stop working. They also have to be written as a pair, since defining
    ``__eq__`` alone sets ``__hash__`` to ``None`` and leaves every member unhashable.

    Hashing by value is also what makes a member and its spelling interchangeable inside
    an ``equinox`` treedef, where a likelihood's ``parameters`` are static: one built
    with ``Parameters.REDSHIFT`` and one built with ``"redshift"`` compare equal, so the
    second does not retrace what the first compiled.

    ``@enum.unique`` because two names for one column is a statement nobody means to
    make: a repeated value would otherwise become a silent alias, and the two spellings
    would be one member with one of the names lost.
    """

    def __str__(self) -> str:
        """The parameter's string value.

        Returns
        -------
        str
            The member's value, e.g. ``"mass_1_source"``.
        """
        return str(self.value)

    def __hash__(self) -> int:
        """Hash the parameter by its string value.

        Returns
        -------
        int
            ``hash`` of the member's value, so a member and its string spelling land in
            the same dictionary bucket.
        """
        return hash(self.value)

    def __eq__(self, other: object) -> bool:
        """Compare equal to plain strings as well as to other members.

        Parameters
        ----------
        other : object
            The object to compare against.

        Returns
        -------
        bool
            ``True`` if ``other`` is this member's string value, or the member itself.
        """
        if isinstance(other, str):
            return self.value == other
        return super().__eq__(other)

    CHI_1 = "chi_1"
    CHI_2 = "chi_2"
    CHI_MINUS = "chiminus"
    CHIRP_MASS = "chirp_mass"
    CHIRP_MASS_DETECTOR = "chirp_mass_detector"
    CHIRP_MASS_SOURCE = "chirp_mass_source"
    COS_IOTA = "cos_iota"
    COS_TILT_1 = "cos_tilt_1"
    COS_TILT_2 = "cos_tilt_2"
    DELTA_M = "delta_m"
    DETECTION_TIME = "detection_time"
    ECCENTRICITY = "eccentricity"
    EFFECTIVE_SPIN = "chi_eff"
    LOG_PRIMARY_MASS_DETECTED = "log_mass_1"
    LOG_PRIMARY_MASS_SOURCE = "log_mass_1_source"
    LOG_SECONDARY_MASS_DETECTED = "log_mass_2"
    LOG_SECONDARY_MASS_SOURCE = "log_mass_2_source"
    LUMINOSITY_DISTANCE = "luminosity_distance"
    MASS_RATIO = "mass_ratio"
    MEAN_ANOMALY = "mean_anomaly"
    PHI_1 = "phi_1"
    PHI_12 = "phi_12"
    PHI_2 = "phi_2"
    PHI_ORB = "phi_orb"
    POLARIZATION_ANGLE = "psi"
    PRECESSING_SPIN = "chi_p"
    PRIMARY_MASS_DETECTED = "mass_1"
    PRIMARY_MASS_SOURCE = "mass_1_source"
    PRIMARY_SPIN_MAGNITUDE = "a_1"
    PRIMARY_SPIN_X = "spin_1x"
    PRIMARY_SPIN_Y = "spin_1y"
    PRIMARY_SPIN_Z = "spin_1z"
    REDSHIFT = "redshift"
    REDUCED_MASS = "reduced_mass"
    RIGHT_ASCENSION = "ra"
    SECONDARY_MASS_DETECTED = "mass_2"
    SECONDARY_MASS_SOURCE = "mass_2_source"
    SECONDARY_SPIN_MAGNITUDE = "a_2"
    SECONDARY_SPIN_X = "spin_2x"
    SECONDARY_SPIN_Y = "spin_2y"
    SECONDARY_SPIN_Z = "spin_2z"
    SIN_DECLINATION = "dec"
    SYMMETRIC_MASS_RATIO = "symmetric_mass_ratio"
    TOTAL_MASS = "total_mass"

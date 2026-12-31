# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0
"""Cosmology module, adapted from code written by `Reed Essick
<https://orcid.org/0000-0001-8196-9267>`__ included in the `gw-distributions
<https://git.ligo.org/reed.essick/gw-distributions>`__ package at `source
<https://git.ligo.org/reed.essick/gw-distributions/-/blob/master/gwdistributions/utils/cosmology.py>`__."""

from ._cosmology import Cosmology as Cosmology
from ._planck import (
    COSMOLOGY_REGISTRY as COSMOLOGY_REGISTRY,
    DEFAULT_COSMOLOGY as DEFAULT_COSMOLOGY,
    default_cosmology as default_cosmology,
    get_cosmology as get_cosmology,
    PLANCK_2013_Cosmology as PLANCK_2013_Cosmology,
    PLANCK_2015_Cosmology as PLANCK_2015_Cosmology,
    PLANCK_2018_Cosmology as PLANCK_2018_Cosmology,
)

# Copyright 2023 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the structured-array conversions, by which event columns are named."""

import numpy as np

from kokab_core.utils import from_structured, to_structured


class TestStructuredArrays:
    def test_round_trip(self):
        data = np.arange(12.0).reshape(4, 3)
        names = ["mass_1_source", "mass_2_source", "redshift"]

        recovered, recovered_names = from_structured(to_structured(data, names))

        np.testing.assert_allclose(recovered, data)
        assert list(recovered_names) == names

    def test_fields_are_named_columns(self):
        data = np.arange(6.0).reshape(3, 2)

        structured = to_structured(data, ["a", "b"])

        np.testing.assert_allclose(structured["a"], data[:, 0])
        np.testing.assert_allclose(structured["b"], data[:, 1])

    def test_fields_are_double_precision(self):
        structured = to_structured(np.zeros((2, 2), dtype=np.float32), ["a", "b"])

        assert all(structured.dtype[name] == np.float64 for name in ("a", "b"))

    def test_single_column(self):
        data = np.linspace(0.0, 1.0, 5).reshape(5, 1)

        recovered, names = from_structured(to_structured(data, ["z"]))

        np.testing.assert_allclose(recovered, data)
        assert list(names) == ["z"]

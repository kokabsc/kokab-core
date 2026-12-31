# Priors

How a prior is stated, and the functions that evaluate one and carry a density between coordinates. [Priors](../priors.md) is the page that says what the numbers mean.

```{eval-rst}
.. currentmodule:: kokab_core.data

.. autoclass:: PriorConfig

```

```{eval-rst}
.. currentmodule:: kokab_core.data.priors

.. autodata:: MassPrior

.. autodata:: DistancePrior

.. autodata:: SpinPrior

.. autofunction:: log_pe_prior

.. autofunction:: derive_injections

.. autoclass:: DerivedInjections

.. autodata:: NATIVE_PARAMETERS

.. autofunction:: aligned_spin_prior

.. autofunction:: chi_effective_prior

.. autofunction:: chi_effective_chi_p_prior

.. autofunction:: dilog

.. autofunction:: dilog_complex

.. autofunction:: mass_pair

.. autoclass:: MassPair

.. autofunction:: chirp_mass_jacobian

```

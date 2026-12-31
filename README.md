<div align="center">
  <picture>
    <!-- Dark mode image -->
    <source srcset="docs/assets/kokab-core-logo-on-dark.svg" media="(prefers-color-scheme: dark)">
    <!-- Light mode image -->
    <source srcset="docs/assets/kokab-core-logo-on-light.svg" media="(prefers-color-scheme: light)">
    <!-- Fallback image -->
    <img src="docs/assets/kokab-core-logo-on-light.svg" alt="Kokab-Core logo" width="420">
  </picture>
</div>

<h2 align="center">
The generic functionality shared across the packages of the Kokab Scientific Collaboration
</h2>

<p align="center">
  <a href="https://kokab-core.readthedocs.io/en/latest/installation.html"><b>Installation</b></a> |
  <a href="https://kokab-core.readthedocs.io/"><b>Documentation</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/github/license/kokabsc/kokab_core?logo=open-source-initiative&logoColor=white&color=blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue?logo=python&logoColor=white" alt="Python versions">
  <a href="https://kokab-core.readthedocs.io/en/latest/?badge=latest">
    <img src="https://img.shields.io/readthedocs/kokab-core?logo=Read-the-Docs" alt="Documentation Status">
  </a>
  <a href="https://github.com/kokabsc/kokab_core/actions/workflows/ci.yml">
    <img src="https://github.com/kokabsc/kokab_core/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
</p>

## Overview

Kokab-Core is what the packages of the **Kokab Scientific Collaboration** have in common, written once. Built on top of **JAX** and **Equinox**, it holds the pieces a package of the collaboration would otherwise write for itself, so that they are written, tested and fixed in one place.

It provides the constraints, bijections and distributions that models are built from, a cosmology, the names of the parameters of a compact binary and the changes between their coordinates, loaders for injection campaigns and GWTC posterior samples, a self-describing HDF5 serialization, and the log a run leaves behind.

## Contributing

We welcome contributions from the community. If you would like to contribute to Kokab-Core, please see the [development guide](https://kokab-core.readthedocs.io/en/latest/development.html).

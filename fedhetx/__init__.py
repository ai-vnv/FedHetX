"""FedHetX: random-effects estimators and experiment pipelines.

Importing ``fedhetx`` as a package (from the repository root) exposes the
statistical estimators used throughout the paper, e.g.::

    from fedhetx import compute_reml_i2, cochran_q

The individual experiment scripts import their siblings flatly
(``import estimators``) because they are run as scripts, e.g.
``python fedhetx/run_experiments.py``. Both styles work: the package directory
is placed on ``sys.path`` below so that flat imports resolve identically
whether a module is reached as ``fedhetx.estimators`` or as ``estimators``.

The package was previously named ``code``, which shadowed the Python standard
library module of the same name and broke ``pytest`` collection.
"""
from __future__ import annotations

import os as _os
import sys as _sys

_HERE = _os.path.dirname(_os.path.abspath(__file__))
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)

from .estimators import (  # noqa: E402
    cochran_Q,
    cochran_q,
    compute_reml_i2,
    dl_tau2,
    knapp_hartung_ci,
    pm_tau2,
    pooled_mean,
    qprofile_tau2_ci,
    reml_profile_tau2_ci,
    reml_tau2,
    wald_mu_ci,
)

__all__ = [
    "cochran_Q",
    "cochran_q",
    "compute_reml_i2",
    "dl_tau2",
    "knapp_hartung_ci",
    "pm_tau2",
    "pooled_mean",
    "qprofile_tau2_ci",
    "reml_profile_tau2_ci",
    "reml_tau2",
    "wald_mu_ci",
]

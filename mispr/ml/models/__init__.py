"""Ready-to-use model classes for the ML prediction workflows.

Each class satisfies the contract of ``mispr.ml.utilities.model.load_model``:
it is instantiated with JSON-serializable keyword arguments and exposes a
callable ``predict(ctx)``, where ``ctx`` is one of the chemical contexts
defined in ``mispr.ml.utilities.context``.
"""

from mispr.ml.models.classic import (
    LinearRegressionModel,
    LogisticRegressionModel,
    SVMModel,
)

__all__ = [
    "LinearRegressionModel",
    "LogisticRegressionModel",
    "SVMModel",
]

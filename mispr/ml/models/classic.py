"""Classic scikit-learn estimators wrapped for the ML prediction workflows.

Each wrapper holds one sklearn estimator and satisfies the model contract of
``mispr.ml.utilities.model.load_model`` — JSON-serializable ``kwargs`` in the
workflow spec, ``predict(ctx)`` at run time — so it can be referenced as e.g.
``{"entry": "mispr.ml.models:LinearRegressionModel", "kwargs": {"model_path":
"...", "per_atom": true}}``.

Training is offline: call ``fit(contexts, targets)`` (or ``fit`` on a model
constructed with ``estimator_kwargs``) and ``save(path)`` to persist the
fitted estimator, then point ``model_path`` at that file in the workflow.
Set ``per_atom=True`` for per-atom targets such as ESP partial charges; the
estimator is then fitted on / applied to one feature row per atom.
"""

import logging

import numpy as np

from mispr.ml.models.features import atom_features, context_features

logger = logging.getLogger(__name__)


def _import_sklearn():
    try:
        import joblib
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.svm import SVC, SVR
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "scikit-learn and joblib are required by mispr.ml.models; "
            "install them with `pip install mispr[ml]`"
        ) from e
    return joblib, LinearRegression, LogisticRegression, SVC, SVR


class _SklearnBase:
    """Common behaviour: featurize a context and delegate to an sklearn estimator.

    Args:
        model_path (str, optional): Path to a joblib-persisted fitted
            estimator. Mutually exclusive with ``estimator_kwargs``.
        estimator_kwargs (dict, optional): Keyword arguments for building a
            fresh estimator (train it with ``fit`` before use).
        n_bits (int, optional): Morgan fingerprint size; must match between
            training and prediction. Defaults to 2048.
        per_atom (bool, optional): If True, ``predict`` returns one value per
            atom (e.g. ESP charges); otherwise one value per context.
    """

    _task = "regression"  # subclasses may set "classification"

    def __init__(
        self,
        model_path=None,
        estimator_kwargs=None,
        n_bits=2048,
        per_atom=False,
    ):
        self.n_bits = n_bits
        self.per_atom = per_atom
        joblib, *_ = _import_sklearn()
        if model_path is not None and estimator_kwargs:
            raise ValueError("model_path and estimator_kwargs are mutually exclusive")
        if model_path is not None:
            self._estimator = joblib.load(model_path)
            self._model_path = model_path
        else:
            self._estimator = self._build_estimator(**(estimator_kwargs or {}))
            self._model_path = None
        self.metadata = {
            "class": type(self).__name__,
            "estimator": type(self._estimator).__name__,
            "n_bits": n_bits,
            "per_atom": per_atom,
            "model_path": self._model_path,
        }

    def _build_estimator(self, **kwargs):
        raise NotImplementedError

    def _features(self, ctx):
        if self.per_atom:
            return atom_features(ctx, self.n_bits)
        return context_features(ctx, self.n_bits).reshape(1, -1)

    def predict(self, ctx):
        """Run the estimator on ``ctx``.

        Returns:
            float or list[float]: scalar prediction, or one value per atom
                when ``per_atom`` is set.
        """
        prediction = self._estimator.predict(self._features(ctx))
        if self.per_atom:
            return [float(v) for v in prediction]
        return float(prediction[0])

    def fit(self, contexts, targets):
        """Fit the wrapped estimator on a list of contexts and targets.

        When ``per_atom`` is set, ``targets`` must be one array of per-atom
        values per context; rows are stacked. Returns ``self``.
        """
        if self.per_atom:
            x = np.concatenate([atom_features(ctx, self.n_bits) for ctx in contexts])
            y = np.concatenate([np.asarray(t, dtype=float).ravel() for t in targets])
        else:
            x = np.array([context_features(ctx, self.n_bits) for ctx in contexts])
            y = np.asarray(targets).ravel()
        self._estimator.fit(x, y)
        return self

    def save(self, path):
        """Persist the (fitted) estimator to ``path`` with joblib."""
        joblib, *_ = _import_sklearn()
        joblib.dump(self._estimator, path)
        self._model_path = path
        self.metadata["model_path"] = path
        return path


class LinearRegressionModel(_SklearnBase):
    """Ordinary least-squares regression (``sklearn.linear_model.LinearRegression``).

    Baseline regressor for the continuous ML workflow targets (BDE, ESP
    charges, binding energy, IP/EA free-energy differences).
    """

    def _build_estimator(self, **kwargs):
        _, LinearRegression, _, _, _ = _import_sklearn()
        return LinearRegression(**kwargs)


class LogisticRegressionModel(_SklearnBase):
    """Logistic regression classifier (``sklearn.linear_model.LogisticRegression``).

    For binary targets (e.g. reactive/unreactive, stable/unstable). With
    ``predict_proba=True`` in ``estimator_kwargs``-independent form, use the
    ``proba`` constructor flag: ``predict`` then returns the probability of
    the positive class instead of the label.

    Args:
        proba (bool, optional): Return ``predict_proba`` for the positive
            class instead of the predicted label. Defaults to False.
    """

    _task = "classification"

    def __init__(self, proba=False, **kwargs):
        self._proba = proba
        super().__init__(**kwargs)
        self.metadata["proba"] = proba

    def _build_estimator(self, **kwargs):
        _, _, LogisticRegression, _, _ = _import_sklearn()
        kwargs.setdefault("max_iter", 1000)
        return LogisticRegression(**kwargs)

    def predict(self, ctx):
        if self._proba:
            x = self._features(ctx)
            positive = list(self._estimator.classes_).index(
                max(self._estimator.classes_)
            )
            proba = self._estimator.predict_proba(x)[:, positive]
            if self.per_atom:
                return [float(v) for v in proba]
            return float(proba[0])
        return super().predict(ctx)


class SVMModel(_SklearnBase):
    """Support-vector machine (``sklearn.svm.SVC`` or ``sklearn.svm.SVR``).

    Args:
        task (str, optional): ``"classification"`` (SVC) or ``"regression"``
            (SVR). Defaults to ``"classification"``.
        proba (bool, optional): For classification only; return the positive
            class probability instead of the label (requires the SVC to be
            built with ``probability=True``). Defaults to False.
    """

    def __init__(self, task="classification", proba=False, **kwargs):
        if task not in ("classification", "regression"):
            raise ValueError(f"task must be 'classification' or 'regression', got {task!r}")
        self._task = task
        self._proba = proba
        super().__init__(**kwargs)
        self.metadata["task"] = task
        self.metadata["proba"] = proba

    def _build_estimator(self, **kwargs):
        _, _, _, SVC, SVR = _import_sklearn()
        if self._task == "classification":
            kwargs.setdefault("probability", self._proba)
            return SVC(**kwargs)
        return SVR(**kwargs)

    def predict(self, ctx):
        if self._task == "classification" and self._proba:
            x = self._features(ctx)
            positive = list(self._estimator.classes_).index(
                max(self._estimator.classes_)
            )
            proba = self._estimator.predict_proba(x)[:, positive]
            if self.per_atom:
                return [float(v) for v in proba]
            return float(proba[0])
        return super().predict(ctx)

"""In-context classification."""

import numpy as np
from sklearn.base import ClassifierMixin

from ._estimator import _Estimator, _Features


class EXAONETabularClassifier(ClassifierMixin, _Estimator):
    """Predict class labels and probabilities from labeled examples.

    The default Base preset averages two ensembles. Set ``preset="fast"``
    for a single member. The first fit loads weights on the current CUDA
    device unless an index is given, for example ``device="cuda:1"``.
    """

    _task = "classification"

    @property
    def classes_(self) -> np.ndarray:
        """Class labels in the order of the columns returned by ``predict_proba``."""
        return self._fitted_predictor().classes.copy()

    @property
    def n_classes_(self) -> int:
        """Number of distinct class labels observed during ``fit``."""
        return len(self.classes_)

    def predict_proba(self, features: _Features, *, batch_rows: int = 0) -> np.ndarray:
        """Return one probability per class for each row, in ``classes_`` order.

        Use the same column order as in ``fit``. A positive ``batch_rows`` caps
        the number of rows per batch. Zero selects the batch size automatically.
        """
        frame, predictor = self._query(features)
        if frame.empty:
            return np.empty((0, self.n_classes_), dtype=np.float64)
        return predictor.predict(frame, row_cap=batch_rows).astype(np.float64)

    def predict(self, features: _Features, *, batch_rows: int = 0) -> np.ndarray:
        """Return the most probable class label for each row.

        Column order and ``batch_rows`` follow ``predict_proba``.
        """
        probabilities = self.predict_proba(features, batch_rows=batch_rows)
        return self.classes_[probabilities.argmax(axis=1)]

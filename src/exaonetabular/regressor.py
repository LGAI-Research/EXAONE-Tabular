"""In-context regression."""

import numpy as np
from sklearn.base import RegressorMixin

from ._estimator import _Estimator, _Features


class EXAONETabularRegressor(RegressorMixin, _Estimator):
    """Predict continuous targets from labeled examples.

    The default Base preset averages two ensembles. Set ``preset="fast"``
    for a single member. The first fit loads weights on the current CUDA
    device unless an index is given, for example ``device="cuda:1"``.
    """

    _task = "regression"

    def predict(self, features: _Features, *, batch_rows: int = 0) -> np.ndarray:
        """Return one continuous prediction per row.

        Use the same column order as in ``fit``. A positive ``batch_rows`` caps
        the number of rows per batch. Zero selects the batch size automatically.
        """
        frame, predictor = self._query(features)
        if frame.empty:
            return np.empty(0, dtype=np.float64)
        return predictor.predict(frame, row_cap=batch_rows).reshape(len(frame))

"""Optional controls for peak preprocessing memory during prediction."""

from ._regression_memory import regression_predict_memory
from .regressor import NeuroTabularRegressor

__all__ = ["predict_bounded"]


def predict_bounded(model: NeuroTabularRegressor, X):
    """Predict in target units, using tiled normalization on eligible CPU frames.

    The ordinary validation rules and network batch size apply. Other layouts
    fall back to regular predict. The transformed matrix still scales with X.
    """
    if not isinstance(model, NeuroTabularRegressor):
        raise TypeError("Expected a NeuroTabularRegressor.")
    with regression_predict_memory("bounded"):
        return model.predict(X)

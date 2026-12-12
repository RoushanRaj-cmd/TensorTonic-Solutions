import numpy as np


def mean_squared_error(y_pred, y_true):
    """
    Returns: float MSE
    """
    y_pred_arr = np.asarray(y_pred)
    y_true_arr = np.asarray(y_true)
    return 1 / np.size(y_pred_arr) * np.sum((y_pred_arr - y_true_arr) ** 2)

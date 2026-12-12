import numpy as np


def huber_loss(y_true, y_pred, delta=1.0):
    """
    Compute Huber Loss for regression.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    e = np.absolute(y_true_arr - y_pred_arr)
    return np.mean(np.where(e <= delta, 0.5 * (e) ** 2, delta * (e - 0.5 * delta)))

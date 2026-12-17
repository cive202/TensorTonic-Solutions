import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    x1 = np.asarray(x, dtype=float)
    y = 1 / (1 + np.exp(-x1))

    if np.isscalar(x):
        return float(y)
    return y 

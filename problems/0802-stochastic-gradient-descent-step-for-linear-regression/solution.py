import numpy as np

def sgd_update(X: np.ndarray, y: np.ndarray, weights: np.ndarray, learning_rate: float, n_iter: int) -> list:
    """
    Perform n_iter steps of stochastic gradient descent on a linear regression
    model with MSE loss, cycling through samples in order.

    Returns the final weight vector as a Python list.
    """
    m,n = X.shape
    y = y.reshape(m,1)
    weights = weights.reshape(n,1)

    for step in range(n_iter):
        i= step % m
        y_pred = X[i] @ weights

        error = y_pred - y[i]
        weights -= learning_rate * (2 * error * X[i]).reshape(n,1)

    return weights.flatten().tolist()

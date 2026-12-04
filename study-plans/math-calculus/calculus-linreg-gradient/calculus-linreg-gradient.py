import numpy as np

def linear_regression_gradient(X: list, y: list, w: list) -> dict:
    """
    Returns the SSE loss and analytical and numerical gradients.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)

    residual = X @ w - y

    loss = np.sum(residual**2)

    a_grad = 2 * X.T @ residual

    n_grad = np.zeros_like(w)
    h = 1e-5
    for j in range(w.size):
        w_plus = w.copy()
        w_plus[j] += h
        w_minus = w.copy()
        w_minus[j] -= h
        n_grad[j] = (np.sum((X @ w_plus - y)**2) - np.sum((X @ w_minus - y)**2)) / (2 * h)
    
    return {"loss": loss.item(), "analytical_gradient": a_grad, "numerical_gradient": n_grad}
import numpy as np

def directional_derivative_analysis(w: list, v: list) -> dict:
    """
    Returns gradient and directional steepest-descent data.
    """
    w = np.asarray(w, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)

    grad = np.array([2.0, 6.0], dtype=np.float64) * w
    grad_norm = np.linalg.norm(grad)

    return {
        "gradient": grad.tolist(),
        "directional_derivative": np.dot(grad, v),
        "steepest_descent_direction": [0, 0] if grad_norm == 0.0 else (-grad / grad_norm).tolist(),
        "max_descent_rate": -grad_norm
    }
    
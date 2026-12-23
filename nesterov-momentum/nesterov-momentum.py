import numpy as np

def nesterov_momentum_step(w: list, v: list, grad: list, lr: float = 0.01, momentum: float = 0.9) -> dict:
    """
    Returns a dictionary with new_w and new_v.
    """
    v = np.asarray(v, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    grad = np.asarray(grad, dtype=np.float64)

    new_v = momentum * v + lr * grad
    new_w = w - new_v

    return {"new_w": new_w, "new_v": new_v}
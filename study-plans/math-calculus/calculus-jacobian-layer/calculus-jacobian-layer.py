import numpy as np

def _numerical_jacobian(f, x, h=1e-5):
    d = x.shape[0]
    m = f(x).shape[0]
    J = np.zeros((m, d))
    for j in range(d):
        x_plus = x.copy()
        x_plus[j] += h
        x_minus = x.copy()
        x_minus[j] -= h
        J[:, j] = (f(x_plus) - f(x_minus)) / (2 * h)
    return J

def jacobian_network_layer(W: list, b: list, x: list) -> dict:
    """
    Returns layer values and analytical and numerical Jacobians.
    """
    W = np.asarray(W, dtype=np.float64) # (m, d)
    b = np.asarray(b, dtype=np.float64) # (m,)
    x = np.asarray(x, dtype=np.float64) # (d,)

    z = W @ x + b # (m,)
    f = 1 / (1 + np.exp(-z)) # (m,)
    sd = f * (1 - f) # (m,)

    return {
        "z": z.tolist(),
        "f": f.tolist(),
        "analytical_jacobian": (sd[:, np.newaxis] * W).tolist(),
        "numerical_jacobian": _numerical_jacobian(lambda val: 1 / (1 + np.exp(-(W @ val + b))), x)
    }
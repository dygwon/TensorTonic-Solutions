import numpy as np

def gradient_check_product_chain(
    a: float,
    b: float,
    c: float,
    f: float,
    h: float,
) -> tuple[float, list, list, float]:
    """
    Returns loss, analytic gradients, numerical gradients, and maximum error.
    """
    def _e(a, b, c):
        return a * b + c
        
    def _loss(a, b, c, f):
        return _e(a, b, c) * f
        
    loss = _loss(a, b, c, f)

    grads_n = [f * b, f * a, f, _e(a, b, c)]
    grads_a = []

    grads_a.append((_loss(a + h, b, c, f) - loss) / h)
    grads_a.append((_loss(a, b + h, c, f) - loss) / h)
    grads_a.append((_loss(a, b, c + h, f) - loss) / h)
    grads_a.append((_loss(a, b, c, f + h) - loss) / h)

    max_err = np.max(np.abs(np.asarray(grads_a) - np.asarray(grads_n))).item()

    return loss, grads_a, grads_n, max_err
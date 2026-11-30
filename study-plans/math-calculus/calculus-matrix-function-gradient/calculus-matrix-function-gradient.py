def matrix_polynomial_gradient(x: float) -> list:
    """
    Returns the 3 by 3 entrywise derivative matrix.
    """
    res = []
    for i in range(1, 4):
        inner = []
        for j in range(1, 4):
            inner.append((i + j - 1) * x**(i + j - 2))
        res.append(inner)

    return res
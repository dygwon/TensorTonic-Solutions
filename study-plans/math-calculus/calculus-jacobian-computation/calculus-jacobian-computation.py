def jacobian_3d(x: float, y: float, z: float) -> list:
    """
    Returns the 3 by 3 Jacobian as a nested list.
    """
    return [
        [2 * x * y, x**2, 0.0],
        [0.0, 2 * y, 1.0],
        [z**2, 0.0, 2 * x * z]
    ]
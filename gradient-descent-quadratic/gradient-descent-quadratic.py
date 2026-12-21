def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    def _grad(curr_x: float) -> float:
        return 2 * a * curr_x + b

    x = x0
    for _ in range(steps):
        x -= lr * _grad(x)

    return x
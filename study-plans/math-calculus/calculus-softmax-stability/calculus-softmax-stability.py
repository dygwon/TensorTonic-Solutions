import numpy as np

def softmax_stability_analysis(z: list) -> dict:
    """
    Returns direct and stable softmax results with an issue flag.
    """
    z = np.asarray(z, dtype=np.float64)
    a = np.exp(z)
    naive = a / np.sum(a)

    m = np.max(z)
    b = np.exp(z - m)
    stable = b / np.sum(b)

    return {"naive": naive, "stable": stable, "naive_has_issues": np.any(np.isnan(naive))}
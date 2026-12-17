import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    x = np.asarray(x, dtype=np.float64)

    variance = np.sum((x - np.mean(x))**2) / (x.shape[0] - 1)

    return {"variance": variance, "standard_deviation": np.sqrt(variance)}
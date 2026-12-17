import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code here
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    norm_prod = np.linalg.norm(a) * np.linalg.norm(b)
    if norm_prod == 0.0:
        return 0.0

    return np.dot(a, b) / norm_prod
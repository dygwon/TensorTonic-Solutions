import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.empty(shape=(A.shape[1], A.shape[0]), dtype=np.float64)

    for i, j in np.ndindex(A.shape):
        B[j, i] = A[i, j]

    return B

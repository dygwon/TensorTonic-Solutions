import numpy as np

def batch_generator(X: list, y: list, batch_size: int, seed: int = 42, drop_last: bool = False):
    """
    Returns a generator of (X_batch, y_batch) tuples.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    rng = np.random.default_rng(seed)
    indices = np.arange(len(X))
    rng.shuffle(indices)

    for i in range(0, len(X), batch_size):
        batch = indices[i:i+batch_size]
    
        if drop_last and len(batch) < batch_size:
            break

        yield X[batch], y[batch]
    
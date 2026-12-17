import numpy as np

def impute_missing(X: list, strategy: str = "mean") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as X.
    """
    X = np.asarray(X, dtype=np.float64)

    if strategy == "mean":
        interp = np.nanmean(X, axis=0)
    else:
        interp = np.nanmedian(X, axis=0)

    interp = np.nan_to_num(interp)
    X = np.where(np.isnan(X), interp, X)

    return X
import numpy as np

def stratified_split(X: list, y: list, test_size: float = 0.2, seed: int = 42) -> dict:
    """
    Returns a dictionary with X_train, X_test, y_train, and y_test.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    rng = np.random.default_rng(seed)

    one_indices = np.where(y == 1)

    test_indices = np.array([])
    train_indices = np.array([])
    for target in np.unique(y):
        indices = np.flatnonzero(y == target)
        indices = rng.permutation(indices)
        num_test = np.round(len(indices) * test_size).astype(int)
        if len(indices) >= 1:
            num_test = min(num_test, len(indices) - 1)
        
        test_indices = np.concat([test_indices, indices[:num_test]]).astype(int)
        train_indices = np.concat([train_indices, indices[num_test:]]).astype(int)

    test_indices = np.sort(test_indices)
    train_indices = np.sort(train_indices)
    X_test = X[test_indices]
    y_test = y[test_indices]
    X_train = X[train_indices]
    y_train = y[train_indices]

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }

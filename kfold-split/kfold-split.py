import numpy as np

def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    """
    Returns a list of dictionaries with train_idx and val_idx.
    """

    indices = list(range(N))
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    # k folds, with one extra index for first N % k folds
    num_per_fold = [N // k for _ in range(k)]
    for i in range(N % k):
        num_per_fold[i] += 1

    folds = []
    idx = 0
    for num_in_fold in num_per_fold:
        val = indices[idx : idx + num_in_fold]
        train = indices[:idx] + indices[idx + num_in_fold:]
        folds.append({"train_idx": train, "val_idx": val})
        idx += num_in_fold

    return folds
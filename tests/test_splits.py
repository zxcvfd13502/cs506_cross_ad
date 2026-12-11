"""Cross-validation splits: a participant is never in both train and test."""
import numpy as np

from crossad.paired.paired_train import inner_splits, make_splits


def test_outer_splits_separate_participants_and_cover_everyone():
    # 20 participants, some with 2-3 visits, so rows != participants
    groups = np.repeat([f"S{i}" for i in range(20)], [1, 2, 3, 1] * 5)
    y = np.array([i % 2 for i in range(20)])[np.unique(groups, return_inverse=True)[1]]
    splits = make_splits(y, groups, folds=5, repeats=3, seed=2026)
    assert len(splits) == 15
    for rep in range(3):
        tests = [te for r, k, tr, te in splits if r == rep]
        assert sorted(np.concatenate(tests)) == list(range(len(y)))   # every row tested once
    for _, _, tr, te in splits:
        assert not set(groups[tr]) & set(groups[te])


def test_inner_splits_stay_inside_training_set():
    """Inner tuning folds of every outer training set (real cohort shape: 15 AD, 10 CN)."""
    groups = np.array([f"P{i}" for i in range(25)])
    y = np.array([1] * 15 + [0] * 10)
    for rep, k, tr, te in make_splits(y, groups, 5, 10, 2026):
        for itr, ite in inner_splits(y[tr], groups[tr], folds=3, seed=2026 + 100 * rep + k):
            assert not set(groups[tr][itr]) & set(groups[tr][ite])
            assert not set(groups[tr][ite]) & set(groups[te])          # never touches the test fold
            assert len(np.unique(y[tr][ite])) == 2                      # both classes to score F1


def test_splits_are_reproducible():
    groups = np.array([f"S{i}" for i in range(25)])
    y = np.array([1] * 15 + [0] * 10)
    a = make_splits(y, groups, 5, 2, 2026)
    b = make_splits(y, groups, 5, 2, 2026)
    assert all((x[3] == z[3]).all() for x, z in zip(a, b))

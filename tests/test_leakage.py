"""Pretrain-then-fuse: the test participants of a split never reach a pretrained encoder.

Every pool row carries a unique marker in its first feature. A spy replaces the encoder class,
records the markers of every pool it is fitted on, and the test checks that no test participant
of the split is among them, in the EEG pool or in any MRI pool variant.
"""
import numpy as np
import pandas as pd

from crossad.paired.paired_train import make_splits
from crossad.pretrain import pretrain_train as pt


def build_pools(df, ecols, mcols, rng):
    extra = 40
    ids = list(df["mri_id"]) + [f"U{i:02d}" for i in range(extra)]
    dx = list(df["dx"]) + ["AD", "CN"] * (extra // 2)
    y = (np.array(dx) == "AD").astype(float)
    E = rng.normal(size=(len(ids), len(ecols))) + y[:, None]
    M = rng.normal(size=(len(ids), len(mcols))) + y[:, None]
    marker = np.arange(len(ids), dtype=float) + 1000.0       # unique per participant
    E[:, 0], M[:, 0] = marker, marker
    eeg = pd.DataFrame(E, columns=ecols).assign(participant=ids, dx=dx)
    mri = pd.DataFrame(M, columns=mcols).assign(mri_id=ids, dx=dx,
                                                site=["CLB", "PE"] * (len(ids) // 2) + ["CLB"] * (len(ids) % 2))
    # the paired participants' own pool rows are what the paired run uses as features
    df = df.copy()
    df[ecols] = eeg.set_index("participant").loc[df["mri_id"], ecols].to_numpy()
    df[mcols] = mri.set_index("mri_id").loc[df["mri_id"], mcols].to_numpy()
    return df, eeg, mri, dict(zip(ids, marker))


def test_test_participants_never_in_pretraining_pools(paired, small_cfg, rng, monkeypatch):
    df, ecols, mcols = paired
    df, eeg, mri, marker = build_pools(df, ecols, mcols, rng)
    seen = []

    class Spy(pt.Frozen):
        def __init__(self, X, y, mode, hp, seed):
            seen.append(set(X[:, 0]))
            super().__init__(X, y, mode, hp, seed)

    monkeypatch.setattr(pt, "Frozen", Spy)
    cfg = {"classes": ["CN", "AD"],
           "pretrain": {**small_cfg, "mri_pools": {"all": None, "clb_only": ["CLB"]},
                        "main_mri_pool": "all"},
           "fusion": {"logreg_C": [1.0]},
           "paired": {"cv": {"inner_folds": 2, "seed": 0}}}
    y = (df["dx"] == "AD").astype(int).to_numpy()
    groups = df["mri_id"].to_numpy()
    rep, k, tr, te = make_splits(y, groups, 5, 1, 0)[0]
    preds, enc_log, _ = pt.one_split((rep, k, tr, te), cfg, df, ecols, mcols, mri, eeg, y, groups)

    test_markers = {marker[i] for i in groups[te]}
    train_markers = {marker[i] for i in groups[tr]}
    assert len(seen) == 3                                    # EEG + 2 MRI pool variants
    for pool in seen:
        assert not pool & test_markers, "a test participant reached an encoder"
    assert train_markers <= seen[0]                          # paired training people stay in
    out = pd.DataFrame(preds)
    assert set(out["row"]) == set(te)                        # only test rows are scored
    assert np.allclose(out[["p0", "p1"]].sum(axis=1), 1)

"""Shared synthetic data for the unit tests. No BrainLat / ADNI data is needed."""
import numpy as np
import pandas as pd
import pytest

N_EEG, N_MRI = 6, 5


def make_table(ids, dx, n_feat, prefix, rng, shift=0.8):
    """Features whose mean shifts with diagnosis, so the models have something to learn."""
    y = (np.asarray(dx) == "AD").astype(float)
    X = rng.normal(size=(len(ids), n_feat)) + shift * y[:, None]
    return pd.DataFrame(X, columns=[f"{prefix}{j}" for j in range(n_feat)])


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def paired(rng):
    """25 'paired participants' (15 AD, 10 CN), like the real cohort."""
    ids = [f"P{i:02d}" for i in range(25)]
    dx = ["AD"] * 15 + ["CN"] * 10
    df = pd.DataFrame({"mri_id": ids, "dx": dx})
    E = make_table(ids, dx, N_EEG, "eeg_", rng)
    M = make_table(ids, dx, N_MRI, "vol_", rng)
    return pd.concat([df, E, M], axis=1), list(E.columns), list(M.columns)


@pytest.fixture
def small_cfg():
    """Minimal model / CV settings (few epochs) shared by the training tests."""
    return {"emb_dim": 4, "hidden": 8, "dropout": 0.1, "lr": 0.01, "epochs": 5,
            "weight_decay": [0.01], "val_fraction": 0.2, "batch_size": 0}

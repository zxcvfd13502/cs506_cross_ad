"""End-to-end smoke run: every paired-only model, one repeat x 5 folds, on synthetic features."""
import numpy as np
import pandas as pd

from crossad.paired.paired_train import (LOGREG, NN, arrays, bootstrap_diff, confusion,
                                         make_splits, per_repeat, run_cv)


def test_all_models_train_and_evaluate(paired, small_cfg, tmp_path):
    df, ecols, mcols = paired
    rng = np.random.default_rng(1)
    df = df.assign(age=rng.integers(55, 85, len(df)), sex=rng.integers(0, 2, len(df)))
    classes = ["CN", "AD"]
    cfg = {"cv": {"seed": 0, "inner_folds": 2},
           "model": {**small_cfg, "logreg_C": [0.1, 1.0], "weight_decay": [0.01, 0.1],
                     "select_k": None}}
    X, y, groups = arrays(df, ecols, mcols, classes)
    splits = make_splits(y, groups, 5, 1, 0)
    models = list(LOGREG) + list(NN)
    preds, gates, chosen = run_cv(X, y, groups, df["mri_id"].to_numpy(), splits, cfg, 2,
                                  models, log=lambda *a: None)

    assert set(preds["model"]) == set(models)
    assert (preds.groupby("model").size() == len(df)).all()     # each person scored once per model
    assert np.allclose(preds[["p0", "p1"]].sum(axis=1), 1)
    assert len(gates) == len(df)                                # gate model reports its weights

    rep = per_repeat(preds, 2, classes)
    assert rep["macro_f1"].between(0, 1).all() and rep["roc_auc"].between(0, 1).all()
    boot = pd.DataFrame(bootstrap_diff(preds, "fusion_concat", "mlp_mri", 2, classes, 50, 0))
    assert set(boot["metric"]) == {"macro_f1", "balanced_accuracy"}
    assert (boot["ci95_low"] <= boot["ci95_high"]).all() and boot["boot_frac_gt0"].between(0, 1).all()
    for name, table in {"metrics_by_repeat": rep, "confusion": confusion(preds, 2, classes),
                        "comparisons": boot}.items():
        table.to_csv(tmp_path / f"{name}.csv", index=False)
        assert (tmp_path / f"{name}.csv").stat().st_size > 0

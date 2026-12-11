"""
Shared pieces of the EEG v2 experiments (eegv2_features_train.py, eegv2_cnn.py):
paired cohort + outer splits (identical to the paired and model-1 runs), the model-1 MRI
encoder (same pool, same seeds -> same embeddings), the v2 EEG feature table, the
participant-level fusion head and the evaluation / bootstrap tables.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from crossad.paired.paired_train import bootstrap_diff, confusion, load_paired, make_splits, per_repeat
from crossad.pretrain.pretrain_train import Frozen, fit_head, near_duplicates

M1_MODELS = {"pt_fusion_concat": "m1:pt_fusion_concat", "pt_eeg_lr": "m1:pt_eeg_lr",
             "pt_mri_lr": "m1:pt_mri_lr", "pt_eeg_head": "m1:pt_eeg_head"}
BP26 = (["relpow_%s_%s" % (b, r) for r in ("global", "frontal", "central", "temporal",
                                            "posterior") for b in ("delta", "theta", "alpha", "beta")]
        + ["theta_alpha_ratio_%s" % r for r in ("global", "frontal", "central", "temporal",
                                                 "posterior")] + ["peak_alpha_freq"])
EXT = BP26 + ["%s_%s" % (k, r) for k in ("aperiodic_exp", "spectral_entropy")
              for r in ("global", "frontal", "central", "temporal", "posterior")] \
           + ["wpli_%s_global" % b for b in ("delta", "theta", "alpha", "beta")]
FEATURE_SETS = {"bp26": BP26, "ext": EXT}


def load_cfg(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["paired_config"]) as f:
        cfg["paired"] = yaml.safe_load(f)
    with open(cfg["pretrain_config"]) as f:
        cfg["pretrain"] = yaml.safe_load(f)
    return cfg


class Setup:
    """Paired cohort, splits, MRI pool and v2 EEG table; everything participant-level."""

    def __init__(self, cfg, work=None):
        P = cfg["paired"]
        self.cfg, self.classes = cfg, cfg["classes"]
        self.pwork = P["paths"]["work"]
        self.m1work = cfg["pretrain"]["paths"]["work"]
        self.work = work or cfg["paths"]["work"]
        df, _, mcols, dropped = load_paired(self.pwork, self.classes)
        assert not dropped
        self.df, self.mcols = df, mcols
        self.y = df["dx"].map({c: i for i, c in enumerate(self.classes)}).to_numpy()
        self.groups = df["mri_id"].to_numpy()
        C = P["cv"]
        splits = make_splits(self.y, self.groups, C["outer_folds"], C["repeats"], C["seed"])
        old = pd.read_csv(os.path.join(self.pwork, "splits.csv"))
        for rep, k, tr, te in splits:
            o = old[(old["repeat"] == rep) & (old["fold"] == k) & (old["split"] == "test")]
            assert sorted(o["row"]) == sorted(te), f"split mismatch repeat {rep} fold {k}"
        self.splits = splits
        # MRI pool exactly as model 1 (pool "all", near-duplicates of paired scans removed)
        mp = pd.read_csv(os.path.join(self.m1work, "mri_pool.csv"))
        mf = pd.read_csv(os.path.join(self.m1work, "mri_pool_features.csv"))
        mri = mp.merge(mf[["mri_id"] + mcols], on="mri_id", how="inner")
        dups, _ = near_duplicates(df, mri, mcols)
        self.mri = mri[~mri["mri_id"].isin({d["pool"] for d in dups})]
        self.mri_dups = dups
        # v2 EEG features (every processed recording, all diagnoses)
        inv = pd.read_csv(os.path.join(self.work, "eeg_all.csv"))
        ef = pd.read_csv(os.path.join(self.work, "eeg_all_features.csv"))
        self.eeg = ef.merge(inv[["participant", "dataset", "paired", "mri_id"]],
                            on="participant", how="left")
        missing = set(df["mri_id"]) - set(self.eeg["participant"])
        assert not missing, f"paired participants without v2 EEG features: {missing}"
        self.eeg_paired = self.eeg.set_index("participant").loc[df["mri_id"]].reset_index()

    def seed(self, rep, k):
        return self.cfg["paired"]["cv"]["seed"] + 100 * rep + k

    def mri_embedding(self, rep, k, te):
        """Model-1 MRI encoder for this split (pool 'all' minus the test participants)."""
        H = self.cfg["pretrain"]["pretrain"]
        hp = {k_: H[k_] for k_ in ("emb_dim", "hidden", "dropout", "lr", "epochs",
                                   "weight_decay", "val_fraction")}
        test_ids = set(self.df["mri_id"].iloc[te])
        pool = self.mri[~self.mri["mri_id"].isin(test_ids)]
        cmap = {c: i for i, c in enumerate(self.classes)}
        enc = Frozen(pool[self.mcols].to_numpy(float), pool["dx"].map(cmap).to_numpy(),
                     "mri", hp, self.seed(rep, k))
        zm, _ = enc.embed(self.df[self.mcols].to_numpy(float))
        return zm, enc

    def head(self, F, tr, te, rep, k):
        Cs = self.cfg["pretrain"]["fusion"]["logreg_C"]
        return fit_head(F, self.y, tr, te, self.groups, Cs,
                        self.cfg["paired"]["cv"]["inner_folds"], self.seed(rep, k))

    def rows(self, model, rep, k, te, prob):
        return [{"model": model, "repeat": rep, "fold": k, "row": i,
                 "id": self.df["mri_id"].iat[i], "group": self.groups[i], "y": self.y[i],
                 "p0": prob[j, 0], "p1": prob[j, 1]} for j, i in enumerate(te)]

    def model1_predictions(self, reps):
        po = pd.read_csv(os.path.join(self.m1work, "oof_predictions.csv"))
        po = po[po["model"].isin(M1_MODELS) & (po["repeat"] < reps)].copy()
        po["model"] = po["model"].map(M1_MODELS)
        return po


def _boot(args):
    allp, a, b, classes, n_boot, seed = args
    return bootstrap_diff(allp, a, b, 2, classes, n_boot, seed)


def evaluate(setup, preds, comparisons, res, jobs=1, n_boot=None, extra_info=None):
    """Metrics per repeat / summary / confusion / bootstrap comparisons, incl. model 1."""
    os.makedirs(res, exist_ok=True)
    classes = setup.classes
    reps = int(preds["repeat"].max()) + 1
    m1 = setup.model1_predictions(reps)
    allp = pd.concat([preds, m1], ignore_index=True)
    rep = per_repeat(allp, 2, classes)
    rep.to_csv(os.path.join(res, "metrics_by_repeat.csv"), index=False)
    summ = rep.drop(columns="repeat").groupby("model").agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    order = list(dict.fromkeys(preds["model"])) + list(M1_MODELS.values())
    summ = summ.reindex([m for m in order if m in summ.index])
    summ.to_csv(os.path.join(res, "metrics_summary.csv"))
    confusion(allp, 2, classes).to_csv(os.path.join(res, "confusion_matrices.csv"), index=False)
    n_boot = n_boot or setup.cfg["paired"]["cv"]["bootstrap"]
    seed = setup.cfg["paired"]["cv"]["seed"]
    comparisons = [(a, b) for a, b in comparisons if a in set(allp["model"]) and
                   b in set(allp["model"])]
    tasks = [(allp[allp["model"].isin([a, b])], a, b, classes, n_boot, seed)
             for a, b in comparisons]
    if jobs > 1:
        import multiprocessing as mp
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as ex:
            out = list(ex.map(_boot, tasks))
    else:
        out = [_boot(t) for t in tasks]
    boot = pd.DataFrame([r for part in out for r in part])
    boot.to_csv(os.path.join(res, "comparisons.csv"), index=False)
    if extra_info is not None:
        with open(os.path.join(res, "run_info.json"), "w") as f:
            json.dump(extra_info, f, indent=2, default=str)
    return summ, boot

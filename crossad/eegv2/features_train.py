"""
CROSS-AD EEG v2, job 1 (CPU): feature-based EEG encoders on the larger EEG pool, fused with
the model-1 MRI encoder on the 25 paired participants.

For each outer split (identical 10 x 5 folds to the paired and model-1 runs), test
participants are removed from every pool, then for each EEG variant
    pool          brainlat (AR + CL, as model 1)  |  all (+ ds004504, site GR)
    harmonisation none | site_z (each site z-scored with its own CN+AD pool rows) |
                  site_cn (each site z-scored with its own CN pool rows: deviation from
                  that site's healthy controls; paired participants use the CL statistics)
    features      bp26 (model-1 features, now on the common 19-channel montage) | ext (+14)
    encoder       mlp (model-1 encoder, 8-dim embedding) | lr (L2 logistic regression,
                  1-dim decision value as embedding)
the EEG encoder is pretrained on the pool, frozen, and three models are scored:
    eeg_head[v]   pretrained encoder + its own head, no paired fitting
    eeg_lr[v]     frozen EEG embedding -> logistic regression on paired train
    fusion[v]     [EEG embedding | model-1 MRI embedding] -> logistic regression
plus mri_lr (model-1 MRI encoder -> LR; reproduces model 1's pt_mri_lr).
The main variant (fixed before running) is cfg features.main_variant.

  python -m crossad.eegv2.features_train --config configs/eegv2_config.yaml [--jobs 8] [--repeats 1]
"""
import argparse
import itertools
import os
import platform
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crossad.eegv2.common import FEATURE_SETS, Setup, evaluate, load_cfg
from crossad.paired.paired_train import macro_f1
from crossad.pretrain.pretrain_train import Frozen

warnings.filterwarnings("ignore", category=ConvergenceWarning)


class FrozenLR:
    """Imputer + scaler + L2 logistic regression; C chosen on a stratified validation split."""

    def __init__(self, X, y, Cs, val_fraction, seed):
        sss = StratifiedShuffleSplit(1, test_size=val_fraction, random_state=seed)
        tr, va = next(sss.split(X, y))
        mk = lambda C: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     LogisticRegression(C=C, class_weight="balanced",
                                                        max_iter=5000, random_state=seed))
        self.val = {C: macro_f1(y[va], mk(C).fit(X[tr], y[tr]).predict_proba(X[va]))
                    for C in Cs}
        self.wd = max(sorted(self.val), key=lambda c: self.val[c])     # ties -> smallest C
        self.model = mk(self.wd).fit(X, y)
        self.n = len(y)

    def embed(self, X):
        d = self.model.decision_function(X)[:, None]
        return d, np.hstack([-d / 2, d / 2])

    def prob(self, X):
        return self.model.predict_proba(X)


def harmonise(pool, paired, cols, mode):
    """Site-wise z-scoring with statistics from the pool rows only."""
    if mode == "none":
        return pool[cols].to_numpy(float), paired[cols].to_numpy(float)
    ref = pool if mode == "site_z" else pool[pool["dx"] == "CN"]
    stats = {s: (g[cols].mean(), g[cols].std().replace(0, 1)) for s, g in ref.groupby("site")}
    z = lambda d: np.vstack([((r[cols] - stats[r["site"]][0]) / stats[r["site"]][1])
                             .to_numpy(float) for _, r in d.iterrows()])
    return z(pool), z(paired)


def one_split(split, setup, variants, hp, lrC):
    rep, k, tr, te = split
    t0 = time.time()
    S = setup
    seed = S.seed(rep, k)
    test_ids = set(S.df["mri_id"].iloc[te])
    cmap = {c: i for i, c in enumerate(S.classes)}
    zm, menc = S.mri_embedding(rep, k, te)
    preds = S.rows("mri_lr", rep, k, te, S.head(zm, tr, te, rep, k)[0])
    preds += S.rows("mri_head", rep, k, te, menc.prob(S.df[S.mcols].to_numpy(float))[te])
    enc_log = []
    eeg = S.eeg[S.eeg["dx"].isin(S.classes) & ~S.eeg["participant"].isin(test_ids)]
    for pool_name, sites, harm, fs, enc in variants:
        v = f"{pool_name}|{harm}|{fs}|{enc}"
        cols = FEATURE_SETS[fs]
        pool = eeg[eeg["site"].isin(sites)]
        assert not test_ids & set(pool["participant"])
        Xp, Xq = harmonise(pool, S.eeg_paired, cols, harm)
        yp = pool["dx"].map(cmap).to_numpy()
        if enc == "mlp":
            f = Frozen(Xp, yp, "eeg", hp, seed)
        else:
            f = FrozenLR(Xp, yp, lrC, hp["val_fraction"], seed)
        ze, _ = f.embed(Xq)
        preds += S.rows(f"eeg_head[{v}]", rep, k, te, f.prob(Xq[te]))
        preds += S.rows(f"eeg_lr[{v}]", rep, k, te, S.head(ze, tr, te, rep, k)[0])
        preds += S.rows(f"fusion[{v}]", rep, k, te,
                        S.head(np.hstack([ze, zm]), tr, te, rep, k)[0])
        enc_log.append({"repeat": rep, "fold": k, "variant": v, "n_pool": f.n,
                        "n_pool_AD": int(yp.sum()), "hyperparameter": f.wd,
                        "val_f1": f.val[f.wd]})
    print(f"  repeat {rep} fold {k} done in {time.time() - t0:.0f}s", flush=True)
    return preds, enc_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eegv2_config.yaml")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=0)
    ap.add_argument("--work", default=None)
    ap.add_argument("--results", default=None)
    ap.add_argument("--n-boot", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true",
                    help="re-score saved predictions + encoder log without retraining")
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_cfg(args.config)
    S = Setup(cfg, args.work)
    F = cfg["features"]
    res = args.results or os.path.join(cfg["paths"]["results"], "features")
    reps = args.repeats or cfg["paired"]["cv"]["repeats"]
    splits = [s for s in S.splits if s[0] < reps]
    H = cfg["pretrain"]["pretrain"]
    hp = {k: H[k] for k in ("emb_dim", "hidden", "dropout", "lr", "epochs", "weight_decay",
                            "val_fraction")}
    variants = [(p, F["pools"][p], h, fs, e) for p, h, fs, e in itertools.product(
        F["pools"], F["harmonisation"], F["feature_sets"], F["encoders"])]
    print(f"{len(splits)} splits x {len(variants)} EEG variants; paired n={len(S.df)}",
          flush=True)

    work = args.work or cfg["paths"]["work"]
    if args.eval_only:      # re-score saved predictions (training is deterministic)
        preds = pd.read_csv(os.path.join(work, "features_oof_predictions.csv"))
        enc_log = pd.read_csv(os.path.join(work, "features_encoder_log.csv"))
    else:
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial
        import multiprocessing as mp
        f = partial(one_split, setup=S, variants=variants, hp=hp, lrC=F["lr_C"])
        with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn")) as ex:
            out = list(ex.map(f, splits))
        preds = pd.DataFrame([r for o in out for r in o[0]])
        enc_log = pd.DataFrame([r for o in out for r in o[1]])
        preds.to_csv(os.path.join(work, "features_oof_predictions.csv"), index=False)
        enc_log.to_csv(os.path.join(work, "features_encoder_log.csv"), index=False)

    main_v = F["main_variant"]
    comps = [("mri_lr", "m1:pt_mri_lr"), (f"fusion[{main_v}]", "mri_lr"),
             (f"fusion[{main_v}]", "m1:pt_fusion_concat"),
             (f"eeg_lr[{main_v}]", "m1:pt_eeg_lr"), (f"fusion[{main_v}]", f"eeg_lr[{main_v}]")]
    for p, _, h, fs, e in variants:
        v = f"{p}|{h}|{fs}|{e}"
        if v != main_v:
            comps.append((f"fusion[{v}]", "mri_lr"))
        comps.append((f"fusion[{v}]", "m1:pt_fusion_concat"))
    os.makedirs(res, exist_ok=True)
    enc_sum = enc_log.groupby("variant").agg(n_pool=("n_pool", "median"),
                                             n_pool_AD=("n_pool_AD", "median"),
                                             val_f1_mean=("val_f1", "mean"),
                                             val_f1_std=("val_f1", "std"))
    enc_sum.to_csv(os.path.join(res, "eeg_encoders.csv"))
    pool = S.eeg[S.eeg["dx"].isin(S.classes)]
    info = {"job": "features", "n_paired": len(S.df), "repeats": reps,
            "outer_folds": cfg["paired"]["cv"]["outer_folds"], "main_variant": main_v,
            "n_variants": len(variants),
            "eeg_pool_by_site_dx": {f"{s}/{d}": int(n) for (s, d), n in
                                    pool.groupby(["site", "dx"]).size().items()},
            "mri_pool_n": len(S.mri), "mri_near_duplicates_removed": len(S.mri_dups),  # count only: IDs stay out of results/
            "test_participants_in_pretraining": 0,
            "runtime_s": round(time.time() - t0, 1), "python": platform.python_version(),
            "torch": torch.__version__}
    summ, boot = evaluate(S, preds, comps, res, jobs=args.jobs,
                          n_boot=args.n_boot or None, extra_info=info)
    info["runtime_s"] = round(time.time() - t0, 1)
    import json
    with open(os.path.join(res, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=2, default=str)
    pd.set_option("display.width", 250)
    print(summ[["macro_f1_mean", "macro_f1_std", "roc_auc_mean"]].round(3).to_string())
    print(boot[boot["metric"] == "macro_f1"].round(3).to_string())
    print(enc_sum.round(3).to_string())


if __name__ == "__main__":
    main()

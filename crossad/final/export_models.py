"""
CROSS-AD: train the two final models on all available data and write their parameters to
models/crossad_final.json (plain JSON, read by crossad.final.predict).

    selected      EEG variant all|site_z|bp26|mlp + model-1 MRI encoder + fusion LR
                  (exactly the per-fold recipe of crossad.eegv2.features_train)
    seven_marker  bio_fusion_nofit of crossad.eegv2.interpret

Unlike the cross-validation runs, nothing is held out: the encoders see the full pools
(AR + CL + GR EEG; every BrainLat MRI except near-duplicates of paired scans) and the fusion
head sees all 25 paired participants (C tuned on inner folds, seed = cv.seed). The released
file contains model weights and pool-level statistics only (site means/SDs, medians,
scaler moments), never participant-level rows or identifiers.

Needs the participant-level derivatives (make features); run on the SCC:
  python -m crossad.final.export_models --config configs/eegv2_config.yaml
"""
import argparse
import json
import os
import platform
from datetime import date

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import f1_score, roc_auc_score

from crossad.eegv2.common import BP26, Setup, load_cfg
from crossad.eegv2.features_train import FrozenLR, harmonise
from crossad.eegv2.interpret import EEG_MARKERS, MRI_MARKERS, fit_head_model, lr_parts
from crossad.final import predict as P
from crossad.pretrain.pretrain_train import Frozen

L = lambda a: np.asarray(a, dtype=float).tolist()


def site_stats(pool, cols):
    """The statistics harmonise(..., 'site_z') uses: per-site mean / SD of the pool rows."""
    out = {}
    for s, g in pool.groupby("site"):
        out[s] = {"n": int(len(g)), "mean": L(g[cols].mean()),
                  "std": L(g[cols].std().replace(0, 1))}
    return out


def frozen_params(f, mode):
    imp, sc = f.pre.named_steps["simpleimputer"], f.pre.named_steps["standardscaler"]
    enc = f.model.enc_eeg if mode == "eeg" else f.model.enc_mri
    return {"n_pool": int(f.n), "weight_decay": f.wd, "imputer_median": L(imp.statistics_),
            "scaler_mean": L(sc.mean_), "scaler_scale": L(sc.scale_),
            "state_dict": {k: v.detach().numpy().tolist() for k, v in enc.state_dict().items()}}


def lr_params(pipe, C):
    steps = pipe.named_steps
    mu, scl, coef, b = lr_parts(pipe)
    d = {"C": C, "scaler_mean": L(mu), "scaler_scale": L(scl), "coef": L(coef),
         "intercept": float(b)}
    if "simpleimputer" in steps:
        d["imputer_median"] = L(steps["simpleimputer"].statistics_)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eegv2_config.yaml")
    ap.add_argument("--out", default=P.DEFAULT_MODEL)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    S = Setup(cfg)
    seed = cfg["paired"]["cv"]["seed"]
    H = cfg["pretrain"]["pretrain"]
    hp = {k: H[k] for k in ("emb_dim", "hidden", "dropout", "lr", "epochs", "weight_decay",
                            "val_fraction")}
    Cs, lrC = cfg["pretrain"]["fusion"]["logreg_C"], cfg["features"]["lr_C"]
    inner_k = cfg["paired"]["cv"]["inner_folds"]
    cmap = {c: i for i, c in enumerate(S.classes)}
    sites = cfg["features"]["pools"]["all"]
    eeg = S.eeg[S.eeg["dx"].isin(S.classes) & S.eeg["site"].isin(sites)]
    ye, ym = eeg["dx"].map(cmap).to_numpy(), S.mri["dx"].map(cmap).to_numpy()
    y, groups, everyone = S.y, S.groups, np.arange(len(S.df))
    assert set(S.eeg_paired["site"]) <= set(sites)

    # ---- selected pretrain-then-fuse model
    Xp, Xq = harmonise(eeg, S.eeg_paired, BP26, "site_z")
    fe = Frozen(Xp, ye, "eeg", hp, seed)
    fm = Frozen(S.mri[S.mcols].to_numpy(float), ym, "mri", hp, seed)
    ze, _ = fe.embed(Xq)
    zm, _ = fm.embed(S.df[S.mcols].to_numpy(float))
    F = np.hstack([ze, zm])
    head = fit_head_model(F, y, everyone, groups, Cs, inner_k, seed)
    C_sel = head.named_steps["logisticregression"].C
    selected = {"eeg_variant": "all|site_z|bp26|mlp", "eeg_features": BP26,
                "mri_features": S.mcols, "eeg_site_stats": site_stats(eeg, BP26),
                "eeg_encoder": frozen_params(fe, "eeg"), "mri_encoder": frozen_params(fm, "mri"),
                "fusion_head": lr_params(head, C_sel)}

    # ---- seven-marker model (no paired fitting)
    Xp7, Xq7 = harmonise(eeg, S.eeg_paired, EEG_MARKERS, "site_z")
    be = FrozenLR(Xp7, ye, lrC, hp["val_fraction"], seed)
    bm = FrozenLR(S.mri[MRI_MARKERS].to_numpy(float), ym, lrC, hp["val_fraction"], seed)
    seven = {"eeg_markers": EEG_MARKERS, "mri_markers": MRI_MARKERS,
             "eeg_site_stats": site_stats(eeg, EEG_MARKERS),
             "eeg_lr": lr_params(be.model, be.wd), "mri_lr": lr_params(bm.model, bm.wd)}

    model = {"format": "crossad-final-v1", "classes": S.classes, "created": str(date.today()),
             "selected": selected, "seven_marker": seven,
             "training": {"seed": seed, "eeg_pool_by_site_dx": {
                              f"{s}/{d}": int(n) for (s, d), n in
                              eeg.groupby(["site", "dx"]).size().items()},
                          "mri_pool_n": int(len(S.mri)), "paired_n": int(len(S.df)),
                          "paired_AD": int(y.sum()), "fusion_C": C_sel,
                          "python": platform.python_version(), "torch": torch.__version__,
                          "sklearn": sklearn.__version__}}

    # ---- the JSON-only predictor must reproduce the fitted objects
    paired_in = pd.concat([S.eeg_paired[["site"] + BP26].reset_index(drop=True),
                           S.df[S.mcols].reset_index(drop=True)], axis=1)
    ref_sel = head.predict_proba(F)[:, 1]
    ref_7 = 1 / (1 + np.exp(-(be.model.decision_function(Xq7) +
                              bm.model.decision_function(S.df[MRI_MARKERS].to_numpy(float)))))
    got_sel, got_7 = P.predict_selected(paired_in, model), P.predict_seven_marker(paired_in, model)
    err = max(np.abs(ref_sel - got_sel).max(), np.abs(ref_7 - got_7).max())
    assert err < 1e-5, f"JSON predictor disagrees with the fitted models (max |diff| {err:.2e})"
    model["training"]["apparent_fit_on_training_pairs"] = {      # in-sample: NOT a CV estimate
        name: {"macro_f1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
               "roc_auc": float(roc_auc_score(y, p))}
        for name, p in (("selected", got_sel), ("seven_marker", got_7))}

    syn = P.synthetic_input(model)
    model["check"] = {"input": "crossad.final.predict.synthetic_input(model, n=8, seed=0)",
                      "p_AD_selected": L(P.predict_selected(syn, model)),
                      "p_AD_seven_marker": L(P.predict_seven_marker(syn, model))}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(model, f, indent=1)
    print(f"wrote {args.out}; JSON predictor max |diff| {err:.1e}")
    print(json.dumps(model["training"], indent=1))


if __name__ == "__main__":
    main()

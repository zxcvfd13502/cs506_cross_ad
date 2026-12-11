"""
CROSS-AD: score new participants with the released model parameters (models/crossad_final.json).

The released file holds every number the two final models need, as plain JSON (no pickles):
    selected      pretrain-then-fuse model, EEG variant all|site_z|bp26|mlp (README Table 1)
                  EEG features -> per-site z-score -> imputer/scaler -> MLP encoder (8-d)
                  MRI features ->                     imputer/scaler -> MLP encoder (8-d)
                  [EEG emb | MRI emb] -> scaler -> logistic regression (16 weights + bias)
    seven_marker  4 EEG markers (per-site z-scored) and 3 MRI markers, one pool-trained L2
                  logistic regression per modality; P(AD) = sigmoid(EEG log-odds + MRI log-odds)
Both were trained on the full pools and all 25 paired participants (export_models.py); the
cross-validated numbers in the README come from the per-fold models, not from these.

Input CSV: one row per participant with a `site` column (AR, CL or GR: the EEG sites whose
harmonisation statistics are stored), the 26 EEG features and the 16 MRI features named in
the model file. Missing values are imputed with the stored pool medians.

  python -m crossad.final.predict --example                      # synthetic demo, no data needed
  python -m crossad.final.predict --input features.csv --out predictions.csv
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from crossad.paired.paired_train import Encoder

DEFAULT_MODEL = "models/crossad_final.json"


def load(path=DEFAULT_MODEL):
    with open(path) as f:
        return json.load(f)


def _site_z(X, sites, stats):
    unknown = sorted(set(sites) - set(stats))
    if unknown:
        raise ValueError(f"no harmonisation statistics for site(s) {unknown}; "
                         f"known: {sorted(stats)}")
    out = np.empty_like(X)
    for i, s in enumerate(sites):
        out[i] = (X[i] - np.asarray(stats[s]["mean"])) / np.asarray(stats[s]["std"])
    return out


def _impute(X, p):
    return np.where(np.isnan(X), np.asarray(p["imputer_median"]), X)


def _impute_scale(X, p):
    return (_impute(X, p) - np.asarray(p["scaler_mean"])) / np.asarray(p["scaler_scale"])


def _encoder(p):
    sd = {k: torch.tensor(v, dtype=torch.float32) for k, v in p["state_dict"].items()}
    d_in, hidden = sd["net.0.weight"].shape[1], sd["net.0.weight"].shape[0]
    emb = sd["net.3.weight"].shape[0]
    enc = Encoder(d_in, hidden, emb, 0.0)
    enc.load_state_dict(sd)
    return enc.eval()


def _embed(X, p):
    with torch.no_grad():
        return _encoder(p)(torch.tensor(_impute_scale(X, p), dtype=torch.float32)).numpy()


def _logit_lr(X, p):
    Z = (X - np.asarray(p["scaler_mean"])) / np.asarray(p["scaler_scale"])
    return Z @ np.asarray(p["coef"]) + p["intercept"]


def _sigmoid(a):
    return 1 / (1 + np.exp(-a))


def predict_selected(df, model):
    m = model["selected"]
    Xe = _site_z(df[m["eeg_features"]].to_numpy(float), df["site"].tolist(), m["eeg_site_stats"])
    Xm = df[m["mri_features"]].to_numpy(float)
    z = np.hstack([_embed(Xe, m["eeg_encoder"]), _embed(Xm, m["mri_encoder"])])
    return _sigmoid(_logit_lr(z, m["fusion_head"]))


def predict_seven_marker(df, model):
    m = model["seven_marker"]
    Xe = _site_z(df[m["eeg_markers"]].to_numpy(float), df["site"].tolist(), m["eeg_site_stats"])
    Xm = df[m["mri_markers"]].to_numpy(float)
    le = _logit_lr(_impute(Xe, m["eeg_lr"]), m["eeg_lr"])
    lm = _logit_lr(_impute(Xm, m["mri_lr"]), m["mri_lr"])
    return _sigmoid(le + lm)


def predict(df, model):
    out = pd.DataFrame(index=df.index)
    if "participant" in df:
        out["participant"] = df["participant"]
    out["p_AD_selected"] = predict_selected(df, model)
    out["p_AD_seven_marker"] = predict_seven_marker(df, model)
    out["label_selected"] = np.where(out["p_AD_selected"] >= 0.5, "AD", "CN")
    out["label_seven_marker"] = np.where(out["p_AD_seven_marker"] >= 0.5, "AD", "CN")
    return out


def synthetic_input(model, n=8, seed=0):
    """Random feature rows drawn around the stored pool statistics (no real participants)."""
    rng = np.random.default_rng(seed)
    m = model["selected"]
    site = "CL"                                   # site of every paired participant
    st = m["eeg_site_stats"][site]
    E = np.asarray(st["mean"]) + rng.standard_normal((n, len(st["mean"]))) * np.asarray(st["std"])
    p = m["mri_encoder"]
    M = (np.asarray(p["scaler_mean"]) +
         rng.standard_normal((n, len(p["scaler_mean"]))) * np.asarray(p["scaler_scale"]))
    df = pd.DataFrame(np.hstack([E, M]), columns=m["eeg_features"] + m["mri_features"])
    df.insert(0, "site", site)
    df.insert(0, "participant", [f"synthetic-{i}" for i in range(n)])
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--input", help="CSV with site + EEG + MRI feature columns")
    ap.add_argument("--out", help="write predictions here (default: print)")
    ap.add_argument("--example", action="store_true", help="score 8 synthetic rows")
    args = ap.parse_args()
    model = load(args.model)
    if args.example:
        df = synthetic_input(model)
        out = predict(df, model)
        exp = model["check"]
        ok = (np.allclose(out["p_AD_selected"], exp["p_AD_selected"], atol=1e-5) and
              np.allclose(out["p_AD_seven_marker"], exp["p_AD_seven_marker"], atol=1e-5))
        print(out.round(4).to_string(index=False))
        print("matches the probabilities recorded at export time:", ok)
        if not ok:
            raise SystemExit(1)
    elif args.input:
        out = predict(pd.read_csv(args.input), model)
    else:
        ap.error("give --input or --example")
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"wrote {args.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()

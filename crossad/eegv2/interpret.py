"""
CROSS-AD EEG v2: biological interpretation.

Step 1  Transparent biomarker model + attribution of the best MLP fusion
        bio_*   pre-specified markers only
                  MRI: hippocampus, entorhinal, lateral ventricle (/ ICV)
                  EEG: theta/alpha temporal, theta/alpha posterior, posterior alpha power,
                       peak alpha frequency (per-site z-scored, pool "all")
                each modality: L2 logistic regression pretrained on its pool (test
                participants removed) -> 1 score; fusion = LR on [EEG score, MRI score] fitted
                on the paired training fold. The fitted model is a weighted sum of named
                markers; effective weights (log-odds per within-site SD) are reported.
        lin_*   same, with all 26 EEG and 16 MRI features (is the marker restriction costly?)
        MLP attribution: the exploratory best fusion all|site_z|bp26|mlp is rebuilt per split
                (checked against job 1's predictions) and attributed to its 26 + 16 input
                features by integrated gradients (baseline = pool mean), on test participants.
Step 2  Cross-site replicability (pools): AD-CN Cohen's d per feature and site, age-adjusted
        for MRI, random-effects meta-analysis (DerSimonian-Laird), I^2, sign consistency vs
        the expected AD direction; EEG site offsets among controls vs disease effect.
Step 3  Structure-function coupling (25 paired): partial Spearman correlations between EEG and
        MRI markers (age-adjusted; age+diagnosis-adjusted); EEG disease effect before and after
        removing what MRI atrophy explains; anonymised review of participants whose MRI-alone
        error is fixed by fusion.
Aggregate tables -> results/eegv2/interpret; anonymised case tables (cases_anonymised.csv,
case_groups.csv) -> <work>/interpret.

  python -m crossad.eegv2.interpret --config configs/eegv2_config.yaml [--jobs 8]
"""
import argparse
import json
import multiprocessing as mp
import os
import time
import zlib
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crossad.eegv2.common import BP26, EXT, Setup, evaluate, load_cfg
from crossad.eegv2.features_train import FrozenLR, harmonise
from crossad.paired.paired_train import inner_splits, macro_f1
from crossad.pretrain.pretrain_train import Frozen

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

MRI_MARKERS = ["vol_hippocampus", "vol_entorhinal", "vol_lateral_ventricle"]
EEG_MARKERS = ["theta_alpha_ratio_temporal", "theta_alpha_ratio_posterior",
               "relpow_alpha_posterior", "peak_alpha_freq"]
BEST = "all|site_z|bp26|mlp"


def expected_sign(f):
    """Expected sign of AD - CN from the AD literature (0 = no firm expectation)."""
    if f.startswith("vol_"):
        return 1 if "ventricle" in f else -1
    if f.startswith(("relpow_delta", "relpow_theta", "theta_alpha_ratio")):
        return 1
    if f.startswith(("relpow_alpha", "relpow_beta", "peak_alpha")):
        return -1
    if f.startswith("spectral_entropy"):
        return -1
    if f.startswith("aperiodic_exp"):
        return 0
    if f.startswith("wpli_alpha") or f.startswith("wpli_beta"):
        return -1
    return 0


def nice(f):
    return (f.replace("vol_", "").replace("relpow_", "").replace("theta_alpha_ratio", "θ/α")
            .replace("peak_alpha_freq", "peak α freq").replace("_", " "))


# ------------------------------------------------------------------ heads
def fit_head_model(F, y, tr, groups, Cs, inner_folds, seed):
    """Same tuning as pretrain_train.fit_head, but returns the fitted pipeline."""
    mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=5000, random_state=seed))
    if len(Cs) > 1:
        inner = inner_splits(y[tr], groups[tr], inner_folds, seed)
        sc = [np.mean([macro_f1(y[tr][ib], mk(C).fit(F[tr[ia]], y[tr[ia]])
                                .predict_proba(F[tr[ib]])) for ia, ib in inner]) for C in Cs]
        C = Cs[max(range(len(Cs)), key=lambda i: sc[i])]
    else:
        C = Cs[0]
    return mk(C).fit(F[tr], y[tr])


def lr_parts(pipe):
    """(mean, scale, coef, intercept) of a scaler + LR pipeline (or of FrozenLR.model)."""
    steps = list(pipe.named_steps.values())
    sc = [s for s in steps if isinstance(s, StandardScaler)][0]
    lr = steps[-1]
    return sc.mean_, sc.scale_, lr.coef_[0], lr.intercept_[0]


# ------------------------------------------------------------------ step 1 per split
def one_split(split, S, hp, lrC, Cs, inner_k):
    rep, k, tr, te = split
    seed = S.seed(rep, k)
    cmap = {c: i for i, c in enumerate(S.classes)}
    test_ids = set(S.df["mri_id"].iloc[te])
    y, groups = S.y, S.groups
    rows, weights, attr = [], [], []
    eeg = S.eeg[S.eeg["dx"].isin(S.classes) & S.eeg["site"].isin(["AR", "CL", "GR"]) &
                ~S.eeg["participant"].isin(test_ids)]
    mri = S.mri[~S.mri["mri_id"].isin(test_ids)]
    ye, ym = eeg["dx"].map(cmap).to_numpy(), mri["dx"].map(cmap).to_numpy()
    assert not test_ids & set(eeg["participant"]) and not test_ids & set(mri["mri_id"])
    head = lambda F: fit_head_model(F, y, tr, groups, Cs, inner_k, seed)

    # ---- transparent linear models
    for tag, ec, mc in (("bio", EEG_MARKERS, MRI_MARKERS), ("lin", BP26, S.mcols)):
        Xp, Xq = harmonise(eeg, S.eeg_paired, ec, "site_z")
        fe = FrozenLR(Xp, ye, lrC, hp["val_fraction"], seed)
        fm = FrozenLR(mri[mc].to_numpy(float), ym, lrC, hp["val_fraction"], seed)
        se = fe.model.decision_function(Xq)[:, None]
        sm = fm.model.decision_function(S.df[mc].to_numpy(float))[:, None]
        for name, F in ((f"{tag}_eeg", se), (f"{tag}_mri", sm),
                        (f"{tag}_fusion", np.hstack([se, sm]))):
            h = head(F)
            rows += S.rows(name, rep, k, te, h.predict_proba(F[te]))
            if name == f"{tag}_fusion" and tag == "bio":
                mu, scl, w, _ = lr_parts(h)
                for mod, f, cols, wj, s in (("EEG", fe, ec, w[0], scl[0]),
                                            ("MRI", fm, mc, w[1], scl[1])):
                    _, fsc, beta, _ = lr_parts(f.model)
                    for c, b in zip(cols, beta):
                        weights.append({"repeat": rep, "fold": k, "modality": mod,
                                        "feature": c, "pool_coef_per_sd": b,
                                        "modality_weight": wj / s,
                                        "effective_weight_per_sd": b * wj / s})
        for name, sc in ((f"{tag}_fusion_nofit", se + sm), (f"{tag}_eeg_nofit", se),
                         (f"{tag}_mri_nofit", sm)):      # pool log-odds, no paired fitting
            p1 = 1 / (1 + np.exp(-sc[te, 0]))
            rows += S.rows(name, rep, k, te, np.column_stack([1 - p1, p1]))

    # ---- best MLP fusion: rebuild + integrated gradients
    Xp, Xq = harmonise(eeg, S.eeg_paired, BP26, "site_z")
    fe = Frozen(Xp, ye, "eeg", hp, seed)
    ze, _ = fe.embed(Xq)
    zm, fm = S.mri_embedding(rep, k, te)
    F = np.hstack([ze, zm])
    h = head(F)
    p = h.predict_proba(F[te])
    rows += S.rows("mlp_best_rebuilt", rep, k, te, p)
    hm, hs, hw, hb = lr_parts(h)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    sce, scm = [fx.pre.named_steps["standardscaler"] for fx in (fe, fm)]

    def logit(xe_std, xm_std):
        a = fe._enc(fe.model)(xe_std)
        b = fm._enc(fm.model)(xm_std)
        z = (torch.cat([a, b], 1) - t(hm)) / t(hs)
        return z @ t(hw) + float(hb)

    Xe_std = t((Xq[te] - sce.mean_) / sce.scale_)
    Xm_std = t((S.df[S.mcols].to_numpy(float)[te] - scm.mean_) / scm.scale_)
    steps = 64
    ge, gm = torch.zeros_like(Xe_std), torch.zeros_like(Xm_std)
    for a in (np.arange(steps) + 0.5) / steps:
        xe = (a * Xe_std).requires_grad_(True)
        xm = (a * Xm_std).requires_grad_(True)
        logit(xe, xm).sum().backward()
        ge += xe.grad / steps
        gm += xm.grad / steps
    IGe, IGm = (Xe_std * ge).numpy(), (Xm_std * gm).numpy()
    base = float(logit(torch.zeros_like(Xe_std[:1]), torch.zeros_like(Xm_std[:1]))[0])
    full = logit(Xe_std, Xm_std).detach().numpy()
    comp = np.abs(IGe.sum(1) + IGm.sum(1) - (full - base)).max()
    for j, i in enumerate(te):
        for cols, IG, mod in ((BP26, IGe, "EEG"), (S.mcols, IGm, "MRI")):
            for c, v in zip(cols, IG[j]):
                attr.append({"repeat": rep, "fold": k, "row": i, "y": y[i], "modality": mod,
                             "feature": c, "ig": v})
    print(f"  repeat {rep} fold {k}: IG completeness error {comp:.2e}", flush=True)
    return rows, weights, attr


# ------------------------------------------------------------------ step 2
def cohen_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / sp


def d_age_adjusted(x, dx, age):
    """Standardised AD coefficient from OLS x ~ dx + age (age-adjusted Cohen's d)."""
    X = np.column_stack([np.ones(len(x)), dx, age])
    beta, *_ = np.linalg.lstsq(X, x, rcond=None)
    res = x - X @ beta
    return beta[1] / np.sqrt(res @ res / (len(x) - 3))


def boot_ci(fn, idx_ad, idx_cn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [fn(rng.choice(idx_ad, len(idx_ad)), rng.choice(idx_cn, len(idx_cn))) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5])


def meta(ds, ns):
    """DerSimonian-Laird random-effects pooled d. ns = [(n_ad, n_cn)]."""
    ds = np.asarray(ds)
    v = np.array([(a + c) / (a * c) + d ** 2 / (2 * (a + c)) for d, (a, c) in zip(ds, ns)])
    w = 1 / v
    fe = (w * ds).sum() / w.sum()
    Q = (w * (ds - fe) ** 2).sum()
    df = len(ds) - 1
    tau2 = max(0, (Q - df) / (w.sum() - (w ** 2).sum() / w.sum())) if df > 0 else 0
    wr = 1 / (v + tau2)
    d = (wr * ds).sum() / wr.sum()
    se = np.sqrt(1 / wr.sum())
    I2 = max(0, (Q - df) / Q) if df > 0 and Q > 0 else 0
    return d, d - 1.96 * se, d + 1.96 * se, I2


def site_effects(S):
    rows, metas, harm = [], [], []
    # EEG pools (labelled sites); age not available for BrainLat EEG -> unadjusted d
    E = S.eeg[S.eeg["dx"].isin(S.classes)]
    for f in EXT:
        dsite, nsite = [], []
        for s, g in E.groupby("site"):
            a, c = g.loc[g["dx"] == "AD", f].dropna().to_numpy(), g.loc[g["dx"] == "CN", f].dropna().to_numpy()
            d = cohen_d(a, c)
            lo, hi = boot_ci(lambda x, y_: cohen_d(x, y_), a, c, seed=zlib.crc32((f + s).encode()))
            rows.append({"modality": "EEG", "feature": f, "site": s, "n_AD": len(a),
                         "n_CN": len(c), "d": d, "ci_low": lo, "ci_high": hi, "age_adjusted": False})
            dsite.append(d)
            nsite.append((len(a), len(c)))
        md, lo, hi, I2 = meta(dsite, nsite)
        es = expected_sign(f)
        metas.append({"modality": "EEG", "feature": f, "n_sites": len(dsite), "pooled_d": md,
                      "ci_low": lo, "ci_high": hi, "I2": I2,
                      "sites_same_sign": int(sum(np.sign(dsite) == np.sign(md))),
                      "expected_sign": es,
                      "matches_expected": (np.sign(md) == es) if es else np.nan,
                      "marker": f in EEG_MARKERS})
        # harmonisation: site offsets among controls vs disease effect
        cn = E[E["dx"] == "CN"]
        sd = cn[f].std()
        means = cn.groupby("site")[f].mean()
        raw_d = cohen_d(E.loc[E["dx"] == "AD", f].to_numpy(), E.loc[E["dx"] == "CN", f].to_numpy())
        Z, _ = harmonise(E, E.iloc[:1], [f], "site_z")
        z = Z[:, 0]
        hz_d = cohen_d(z[(E["dx"] == "AD").to_numpy()], z[(E["dx"] == "CN").to_numpy()])
        harm.append({"feature": f, "cn_site_offset_sd": (means.max() - means.min()) / sd,
                     "pooled_d_raw": raw_d, "pooled_d_site_z": hz_d, "meta_d": md})
    # MRI pool: sites with both diagnoses and >= 5 per group; age-adjusted d
    M = S.mri
    for f in S.mcols:
        dsite, nsite = [], []
        for s, g in M.groupby("site"):
            a_ = g[g["dx"] == "AD"]
            c_ = g[g["dx"] == "CN"]
            if len(a_) < 5 or len(c_) < 5:
                continue
            x = g[f].to_numpy(float)
            dxv = (g["dx"] == "AD").to_numpy(float)
            age = g["age"].to_numpy(float)
            ok = np.isfinite(age)
            x, dxv, age = x[ok], dxv[ok], age[ok]
            ia, ic = np.where(dxv == 1)[0], np.where(dxv == 0)[0]
            d = d_age_adjusted(x, dxv, age)
            lo, hi = boot_ci(lambda A, C: d_age_adjusted(x[np.r_[A, C]], dxv[np.r_[A, C]],
                                                         age[np.r_[A, C]]),
                             ia, ic, seed=zlib.crc32((f + s).encode()))
            rows.append({"modality": "MRI", "feature": f, "site": s, "n_AD": len(ia),
                         "n_CN": len(ic), "d": d, "ci_low": lo, "ci_high": hi,
                         "age_adjusted": True})
            dsite.append(d)
            nsite.append((len(ia), len(ic)))
        md, lo, hi, I2 = meta(dsite, nsite)
        es = expected_sign(f)
        metas.append({"modality": "MRI", "feature": f, "n_sites": len(dsite), "pooled_d": md,
                      "ci_low": lo, "ci_high": hi, "I2": I2,
                      "sites_same_sign": int(sum(np.sign(dsite) == np.sign(md))),
                      "expected_sign": es, "matches_expected": np.sign(md) == es,
                      "marker": f in MRI_MARKERS})
    return pd.DataFrame(rows), pd.DataFrame(metas), pd.DataFrame(harm)


# ------------------------------------------------------------------ step 3
def partial_spearman(x, y, Z):
    r = lambda v: stats.rankdata(v)
    Zr = np.column_stack([np.ones(len(x))] + [r(z) for z in Z.T]) if Z.size else np.ones((len(x), 1))
    res = lambda v: r(v) - Zr @ np.linalg.lstsq(Zr, r(v), rcond=None)[0]
    return np.corrcoef(res(x), res(y))[0, 1]


def coupling(S, n_boot=2000):
    df = S.df
    E = S.eeg_paired
    age = df["age"].to_numpy(float)
    dx = (df["dx"] == "AD").to_numpy(float)
    mri_c = MRI_MARKERS + ["vol_amygdala", "vol_middle_temporal", "vol_precuneus"]
    eeg_c = EEG_MARKERS + ["relpow_theta_global", "relpow_delta_global"]
    rng = np.random.default_rng(7)
    B = [rng.choice(len(df), len(df)) for _ in range(n_boot)]
    out = []
    for e in eeg_c:
        for m in mri_c:
            x, yv = E[e].to_numpy(float), df[m].to_numpy(float)
            for adj, Z in (("age", age[:, None]), ("age + diagnosis", np.column_stack([age, dx]))):
                r = partial_spearman(x, yv, Z)
                bs = [partial_spearman(x[b], yv[b], Z[b]) for b in B[:1000]]
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                out.append({"eeg_feature": e, "mri_feature": m, "adjusted_for": adj,
                            "rho": r, "ci_low": lo, "ci_high": hi})
    coup = pd.DataFrame(out)
    # EEG disease effect before / after removing what MRI atrophy (+ age) explains
    Zm = np.column_stack([np.ones(len(df)), StandardScaler().fit_transform(df[MRI_MARKERS]), age])
    sign = {e: (1 if expected_sign(e) >= 0 else -1) for e in eeg_c}
    zE = pd.DataFrame(StandardScaler().fit_transform(E[eeg_c]), columns=eeg_c)
    zE["EEG marker composite"] = np.mean([sign[e] * zE[e] for e in EEG_MARKERS], axis=0)
    res_rows = []
    ia, ic = np.where(dx == 1)[0], np.where(dx == 0)[0]
    for e in zE.columns:
        x = zE[e].to_numpy()
        r = x - Zm @ np.linalg.lstsq(Zm, x, rcond=None)[0]
        r2 = 1 - (r @ r) / ((x - x.mean()) @ (x - x.mean()))
        def dd(A, C, v):
            return cohen_d(v[A], v[C])
        lo_r, hi_r = boot_ci(lambda A, C: dd(A, C, x), ia, ic, n=2000, seed=11)
        # residualise inside each bootstrap sample so the MRI regression is resampled too
        def dres(A, C):
            idx = np.r_[A, C]
            xx, ZZ = x[idx], Zm[idx]
            rr = xx - ZZ @ np.linalg.lstsq(ZZ, xx, rcond=None)[0]
            return cohen_d(rr[:len(A)], rr[len(A):])
        lo_s, hi_s = boot_ci(dres, ia, ic, n=2000, seed=12)
        res_rows.append({"eeg_feature": e, "r2_explained_by_mri_age": r2,
                         "d_raw": cohen_d(x[ia], x[ic]), "d_raw_ci_low": lo_r, "d_raw_ci_high": hi_r,
                         "d_residual": cohen_d(r[ia], r[ic]), "d_residual_ci_low": lo_s,
                         "d_residual_ci_high": hi_s})
    return coup, pd.DataFrame(res_rows), zE


def cases(S, preds, zE, best_model):
    """Participants whose MRI-alone error is fixed by fusion in >= half the repeats."""
    P = preds.copy()
    P["ok"] = (P["p1"] > P["p0"]).astype(int) == P["y"]
    piv = P.pivot_table(index="row", columns="model", values="ok", aggfunc="mean")
    pAD = P.pivot_table(index="row", columns="model", values="p1", aggfunc="mean")
    cn = S.mri[(S.mri["site"] == "CLB") & (S.mri["dx"] == "CN")]
    hz = lambda c: (S.df[c] - cn[c].mean()) / cn[c].std()
    E = S.eeg[(S.eeg["site"] == "CL") & (S.eeg["dx"] == "CN")]
    ez = lambda c: (S.eeg_paired[c] - E[c].mean()) / E[c].std()
    t = pd.DataFrame({"dx": S.df["dx"], "age": S.df["age"],
                      "MRI-alone correct (share of repeats)": piv["mri_lr"],
                      "best fusion correct": piv[best_model],
                      "bio fusion correct": piv["bio_fusion"],
                      "P(AD) MRI alone": pAD["mri_lr"], "P(AD) best fusion": pAD[best_model],
                      "hippocampus z": hz("vol_hippocampus"),
                      "entorhinal z": hz("vol_entorhinal"),
                      "lateral ventricle z": hz("vol_lateral_ventricle"),
                      "θ/α temporal z": ez("theta_alpha_ratio_temporal"),
                      "θ/α posterior z": ez("theta_alpha_ratio_posterior"),
                      "posterior α z": ez("relpow_alpha_posterior"),
                      "peak α freq z": ez("peak_alpha_freq")})
    t["group"] = np.where((t["MRI-alone correct (share of repeats)"] <= 0.5) &
                          (t["best fusion correct"] > 0.5), "fixed by EEG",
                          np.where(t["MRI-alone correct (share of repeats)"] <= 0.5,
                                   "MRI wrong, still wrong",
                                   np.where(t["best fusion correct"] <= 0.5, "broken by EEG",
                                            "both correct")))
    summary = t.groupby(["group", "dx"]).agg(
        n=("age", "size"), **{c: (c, "mean") for c in t.columns
                               if c.endswith(" z") or c.startswith("P(AD)")}).reset_index()
    t = t.sort_values(["group", "dx"]).reset_index(drop=True)
    t.insert(0, "case", [f"case {i + 1}" for i in range(len(t))])
    return t, summary


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eegv2_config.yaml")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=0)
    ap.add_argument("--results", default=None)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_cfg(args.config)
    S = Setup(cfg)
    res = args.results or os.path.join(cfg["paths"]["results"], "interpret")
    wk = os.path.join(cfg["paths"]["work"], "interpret")
    os.makedirs(res, exist_ok=True)
    os.makedirs(wk, exist_ok=True)
    reps = args.repeats or cfg["paired"]["cv"]["repeats"]
    splits = [s for s in S.splits if s[0] < reps]
    H = cfg["pretrain"]["pretrain"]
    hp = {k: H[k] for k in ("emb_dim", "hidden", "dropout", "lr", "epochs", "weight_decay",
                            "val_fraction")}
    f = partial(one_split, S=S, hp=hp, lrC=cfg["features"]["lr_C"],
                Cs=cfg["pretrain"]["fusion"]["logreg_C"],
                inner_k=cfg["paired"]["cv"]["inner_folds"])
    with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn")) as ex:
        out = list(ex.map(f, splits))
    preds = pd.DataFrame([r for o in out for r in o[0]])
    weights = pd.DataFrame([r for o in out for r in o[1]])
    attr = pd.DataFrame([r for o in out for r in o[2]])

    # rebuilt best MLP must equal job 1's predictions
    j1 = pd.read_csv(os.path.join(cfg["paths"]["work"], "features_oof_predictions.csv"))
    best = f"fusion[{BEST}]"
    j1b = j1[(j1["model"] == best) & (j1["repeat"] < reps)].set_index(["repeat", "row"])
    rb = preds[preds["model"] == "mlp_best_rebuilt"].set_index(["repeat", "row"]).loc[j1b.index]
    rebuild_diff = float((rb["p1"] - j1b["p1"]).abs().max())
    print(f"rebuilt best MLP vs job 1: max |Δp| = {rebuild_diff:.2e}")
    preds = preds[preds["model"] != "mlp_best_rebuilt"]
    preds = pd.concat([preds, j1[j1["model"].isin(["mri_lr", best]) & (j1["repeat"] < reps)]],
                      ignore_index=True)
    preds.to_csv(os.path.join(wk, "oof_predictions.csv"), index=False)

    comps = [("bio_fusion", "mri_lr"), ("bio_fusion", "bio_mri"), ("bio_fusion", best),
             ("bio_fusion", "m1:pt_fusion_concat"), ("bio_eeg", "m1:pt_eeg_lr"),
             ("lin_fusion", "mri_lr"), ("lin_fusion", best), ("bio_fusion", "lin_fusion"),
             ("bio_fusion_nofit", "bio_mri_nofit"), ("bio_fusion_nofit", "mri_lr"),
             ("bio_fusion_nofit", "m1:pt_fusion_concat"), ("bio_fusion_nofit", best),
             ("lin_fusion_nofit", "lin_mri_nofit")]
    summ, boot = evaluate(S, preds, comps, res, jobs=args.jobs, n_boot=args.n_boot or None)

    # weights of the transparent model
    w = weights.groupby(["modality", "feature"]).agg(
        effective_weight=("effective_weight_per_sd", "mean"),
        w_p2_5=("effective_weight_per_sd", lambda v: np.percentile(v, 2.5)),
        w_p97_5=("effective_weight_per_sd", lambda v: np.percentile(v, 97.5)),
        pool_coef=("pool_coef_per_sd", "mean"),
        modality_weight=("modality_weight", "mean")).reset_index()
    w["expected_sign"] = w["feature"].map(expected_sign)
    w["matches_expected"] = np.sign(w["effective_weight"]) == w["expected_sign"]
    w.to_csv(os.path.join(res, "bio_weights.csv"), index=False)

    # attribution of the best MLP fusion
    a = attr.assign(abs_ig=attr["ig"].abs())
    per_rep = a.groupby(["repeat", "modality", "feature"])["abs_ig"].mean().unstack([1, 2])
    imp = a.groupby(["modality", "feature"]).agg(mean_abs_ig=("abs_ig", "mean")).reset_index()
    imp["share"] = imp["mean_abs_ig"] / imp["mean_abs_ig"].sum()
    sg = a.groupby(["modality", "feature", "y"])["ig"].mean().unstack("y")
    imp = imp.merge(sg.rename(columns={0: "mean_ig_CN", 1: "mean_ig_AD"}).reset_index(),
                    on=["modality", "feature"])
    ranks = per_rep.rank(axis=1, ascending=False)
    imp["rank_sd_over_repeats"] = [ranks[(m, f_)].std() for m, f_ in zip(imp["modality"], imp["feature"])]
    imp = imp.sort_values("mean_abs_ig", ascending=False)
    rho = [stats.spearmanr(per_rep.iloc[i], per_rep.iloc[j])[0]
           for i in range(len(per_rep)) for j in range(i + 1, len(per_rep))]
    imp.to_csv(os.path.join(res, "mlp_attribution.csv"), index=False)
    share = imp.groupby("modality")["share"].sum().to_dict()

    # step 2
    sites, metas, harm = site_effects(S)
    sites.to_csv(os.path.join(res, "site_effects.csv"), index=False)
    metas.to_csv(os.path.join(res, "meta_effects.csv"), index=False)
    harm.to_csv(os.path.join(res, "eeg_harmonisation.csv"), index=False)

    # step 3
    coup, resid, zE = coupling(S)
    coup.to_csv(os.path.join(res, "coupling.csv"), index=False)
    resid.to_csv(os.path.join(res, "eeg_residual_effects.csv"), index=False)
    case_t, case_s = cases(S, preds, zE, best)
    case_t.drop(columns=["age"]).round(2).to_csv(os.path.join(wk, "cases_anonymised.csv"), index=False)
    # group means: groups of 1-2 people are per-participant values, so this stays in <work>
    case_s.round(3).to_csv(os.path.join(wk, "case_groups.csv"), index=False)

    info = {"repeats": reps, "rebuilt_best_mlp_max_abs_dp": rebuild_diff,
            "attribution_rank_stability_spearman_mean": float(np.mean(rho)),
            "attribution_modality_share": share,
            "mri_markers": MRI_MARKERS, "eeg_markers": EEG_MARKERS,
            "paired_age_by_dx": S.df.groupby("dx")["age"].mean().round(1).to_dict(),
            "runtime_s": round(time.time() - t0, 1)}
    with open(os.path.join(res, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=2, default=str)
    pd.set_option("display.width", 250)
    print(summ[["macro_f1_mean", "macro_f1_std", "roc_auc_mean"]].round(3).to_string())
    print(boot[boot["metric"] == "macro_f1"].round(3).to_string())
    print(w.round(3).to_string())
    print(imp.head(15).round(4).to_string())
    print(json.dumps(info, indent=1, default=str))
    print(metas[metas["marker"]].round(3).to_string())
    print(resid.round(3).to_string())
    print(case_s.round(2).to_string())


if __name__ == "__main__":
    main()

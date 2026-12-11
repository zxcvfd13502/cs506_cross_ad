"""
HTML report for the EEG v2 experiments (bigger EEG pool, site harmonisation, extended
features, CNN encoders) (self-contained HTML).
Reads only aggregate tables in results/eegv2/{features,cnn_sup,cnn_ssl}; writes
<report_dir>/eegv2_fusion_report.html.

  python -m crossad.reports.make_eegv2_report --config configs/eegv2_config.yaml [--findings findings.html]
"""
import argparse
import html
import json
import os

import numpy as np
import pandas as pd
import yaml

# ------------------------------------------------------------------ HTML helpers
CSS = """
:root{color-scheme:light;--surface:#fcfcfb;--panel:#f4f3ef;--border:#dedcd5;
--text-primary:#0b0b0b;--text-secondary:#52514e;--text-muted:#7a7873;--grid:#e6e4de;
--series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a;--accent:#2a78d6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;
--surface:#1a1a19;--panel:#232321;--border:#3a3936;--text-primary:#f0efec;
--text-secondary:#c3c2b7;--text-muted:#94928a;--grid:#302f2c;
--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--accent:#3987e5}}
:root[data-theme="dark"]{color-scheme:dark;--surface:#1a1a19;--panel:#232321;
--border:#3a3936;--text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#94928a;
--grid:#302f2c;--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--accent:#3987e5}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--text-primary);
font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:40px 0 10px;
padding-top:12px;border-top:1px solid var(--border)}h3{font-size:15px;margin:22px 0 6px}
p,li{color:var(--text-secondary)}.sub{color:var(--text-muted);margin:0 0 20px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:18px 0}
.kpi{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:12px}
.kpi b{display:block;font-size:24px;font-variant-numeric:tabular-nums}
.kpi span{font-size:12.5px;color:var(--text-muted)}
.box{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:14px 16px}
.tw{overflow-x:auto;margin:8px 0}table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:6px 9px;border-bottom:1px solid var(--border);text-align:right;
font-variant-numeric:tabular-nums;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--text-muted);font-weight:600}
tr.main td{font-weight:650}td.l,th.l{text-align:left;white-space:normal;min-width:120px}code{font-size:12.5px;background:var(--panel);padding:1px 4px;
border-radius:4px}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;
margin-right:6px;vertical-align:middle}.legend{display:flex;flex-wrap:wrap;gap:16px;
font-size:13px;color:var(--text-secondary);margin:6px 0}
svg text{fill:var(--text-secondary);font:12px system-ui,sans-serif}
svg .t{fill:var(--text-primary);font-weight:600}svg .m{fill:var(--text-muted);font-size:11px}
#tip{position:fixed;pointer-events:none;background:var(--panel);border:1px solid var(--border);
border-radius:6px;padding:6px 9px;font-size:12.5px;display:none;color:var(--text-primary);
box-shadow:0 2px 8px rgba(0,0,0,.15)}
.hit{fill:transparent;cursor:default}
"""


def esc(x):
    return html.escape(str(x))


def table(df, fmt=None, main_rows=()):
    fmt = fmt or {}
    txt = {c for c in df.columns if df[c].dtype == object and not
           df[c].astype(str).str.match(r"^[\s+\-−\d.,±\[\]%]*$").all()}
    h = "<div class='tw'><table><tr>" + "".join(
        f"<th{' class=l' if c in txt else ''}>{esc(c)}</th>" for c in df.columns)
    h += "</tr>"
    for _, r in df.iterrows():
        cls = " class='main'" if r.iloc[0] in main_rows else ""
        cells = []
        for c in df.columns:
            v = r[c]
            cells.append(f"<td{' class=l' if c in txt else ''}>{esc(fmt[c](v) if c in fmt and pd.notna(v) else ('' if pd.isna(v) else v))}</td>")
        h += f"<tr{cls}>" + "".join(cells) + "</tr>"
    return h + "</table></div>"


def f3(v):
    return f"{v:.3f}"



MIN_CELL = 2   # single-person groups would publish one participant's values: counts only

JOBS = ("features", "cnn_sup", "cnn_ssl")
SER = {"m1": "--series-2", "feat": "--series-1", "cnn": "--series-3", "mri": "--text-muted"}
SER_NAME = {"mri": "MRI alone (model-1 encoder)", "m1": "Model 1 (previous report)",
            "feat": "Job 1 · features, bigger pool", "cnn": "Jobs 2–3 · CNN on raw EEG"}


def label(m, main_v):
    if m == "mri_lr":
        return "mri", "MRI encoder → LR"
    if m.startswith("m1:"):
        return "m1", {"m1:pt_fusion_concat": "Model 1 fusion (EEG 72 + MRI)",
                      "m1:pt_eeg_lr": "Model 1 EEG encoder → LR",
                      "m1:pt_mri_lr": "Model 1 MRI encoder → LR",
                      "m1:pt_eeg_head": "Model 1 EEG head (no paired fit)"}[m]
    if m.startswith("cnn_"):
        kind = "supervised CNN" if m.startswith("cnn_sup") else "SSL-pretrained CNN"
        part = m.split("_", 2)[2]
        return "cnn", {"fusion": f"{kind}: EEG score + MRI → LR",
                       "fusion_emb": f"{kind}: EEG embedding + MRI → LR",
                       "eeg_lr": f"{kind}: EEG score → LR",
                       "eeg_head": f"{kind}: EEG alone (no paired fit)"}[part]
    kind, v = m.split("[", 1)
    v = v.rstrip("]")
    name = {"fusion": "fusion", "eeg_lr": "EEG → LR", "eeg_head": "EEG head (no paired fit)"}[kind]
    return "feat", f"{name} [{v}]" + ("  (main)" if v == main_v else "")


def dot_chart(rows, main_rows):
    W, L, R, rh, top = 920, 380, 30, 26, 30
    H = top + rh * len(rows) + 34
    x0, x1 = 0.3, 1.0
    X = lambda v: L + (min(max(v, x0), x1) - x0) / (x1 - x0) * (W - L - R)
    s = [f"<svg viewBox='0 0 {W} {H}' width='100%' role='img' aria-label='Macro-F1 by model'>"]
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        s.append(f"<line x1='{X(t):.1f}' x2='{X(t):.1f}' y1='{top - 8}' y2='{H - 30}' "
                 f"stroke='var(--grid)'/><text x='{X(t):.1f}' y='{H - 14}' "
                 f"text-anchor='middle' class='m'>{t:.1f}</text>")
    s.append(f"<text x='{L}' y='14' class='m'>macro-F1 (mean ± SD over repeats); "
             f"0.5 ≈ chance</text>")
    for i, (fam, lab, mu, sd, auc) in enumerate(rows):
        y = top + i * rh + rh / 2
        col = f"var({SER[fam]})"
        w = " class='t'" if lab in main_rows else ""
        s.append(f"<text x='{L - 10}' y='{y + 4:.1f}' text-anchor='end'{w}>{esc(lab)}</text>"
                 f"<line x1='{X(mu - sd):.1f}' x2='{X(mu + sd):.1f}' y1='{y:.1f}' y2='{y:.1f}' "
                 f"stroke='{col}' stroke-width='2' stroke-linecap='round'/>"
                 f"<circle cx='{X(mu):.1f}' cy='{y:.1f}' r='5' fill='{col}' "
                 f"stroke='var(--surface)' stroke-width='2'/>"
                 f"<rect class='hit' x='0' y='{y - rh / 2:.1f}' width='{W}' height='{rh}' "
                 f"data-tip='{esc(f'{lab}|macro-F1 {mu:.3f} ± {sd:.3f}|ROC AUC {auc:.3f}')}'/>")
    s.append("</svg>")
    leg = "<div class='legend'>" + "".join(
        f"<span><span class='dot' style='background:var({SER[f]})'></span>{esc(n)}</span>"
        for f, n in SER_NAME.items()) + "</div>"
    return leg + "".join(s)


# ------------------------------------------------------------------ biological interpretation
def nice(f):
    return (f.replace("vol_", "").replace("relpow_", "").replace("theta_alpha_ratio", "θ/α")
            .replace("peak_alpha_freq", "peak α freq").replace("spectral_entropy", "spectral entropy")
            .replace("aperiodic_exp", "1/f exponent").replace("_", " "))


def forest(rows, xlab, lim=None):
    """rows: (label, value, lo, hi, colour var). Symmetric axis around 0."""
    W, L, R, rh, top = 920, 300, 40, 24, 26
    H = top + rh * len(rows) + 36
    m = lim or max(1.0, max(max(abs(r[2]), abs(r[3])) for r in rows))
    m = float(np.ceil(m * 2) / 2)
    X = lambda v: L + (max(-m, min(m, v)) + m) / (2 * m) * (W - L - R)
    s = [f"<svg viewBox='0 0 {W} {H}' width='100%' role='img' aria-label='{esc(xlab)}'>"]
    ticks = np.arange(-m, m + 1e-9, 0.5 if m <= 2 else 1.0)
    for t in ticks:
        s.append(f"<line x1='{X(t):.1f}' x2='{X(t):.1f}' y1='{top - 6}' y2='{H - 30}' "
                 f"stroke='var({'--text-muted' if t == 0 else '--grid'})'/>"
                 f"<text x='{X(t):.1f}' y='{H - 14}' text-anchor='middle' class='m'>{t:g}</text>")
    s.append(f"<text x='{L}' y='12' class='m'>{esc(xlab)}</text>")
    for i, (lab, v, lo, hi, col) in enumerate(rows):
        y = top + i * rh + rh / 2
        s.append(f"<text x='{L - 10}' y='{y + 4:.1f}' text-anchor='end'>{esc(lab)}</text>"
                 f"<line x1='{X(lo):.1f}' x2='{X(hi):.1f}' y1='{y:.1f}' y2='{y:.1f}' "
                 f"stroke='var({col})' stroke-width='2' stroke-linecap='round'/>"
                 f"<circle cx='{X(v):.1f}' cy='{y:.1f}' r='5' fill='var({col})' "
                 f"stroke='var(--surface)' stroke-width='2'/>"
                 f"<rect class='hit' x='0' y='{y - rh / 2:.1f}' width='{W}' height='{rh}' "
                 f"data-tip='{esc(f'{lab}|{v:+.2f}  [{lo:+.2f}, {hi:+.2f}]')}'/>")
    s.append("</svg>")
    return "".join(s)


def interpretation(R, work):
    D = os.path.join(R, "interpret")
    if not os.path.exists(os.path.join(D, "metrics_summary.csv")):
        return ""
    info = json.load(open(os.path.join(D, "run_info.json")))
    sm = pd.read_csv(os.path.join(D, "metrics_summary.csv"), index_col=0)
    bt = pd.read_csv(os.path.join(D, "comparisons.csv"))
    bt = bt[bt["metric"] == "macro_f1"]
    w = pd.read_csv(os.path.join(D, "bio_weights.csv"))
    imp = pd.read_csv(os.path.join(D, "mlp_attribution.csv"))
    meta = pd.read_csv(os.path.join(D, "meta_effects.csv"))
    sites = pd.read_csv(os.path.join(D, "site_effects.csv"))
    harm = pd.read_csv(os.path.join(D, "eeg_harmonisation.csv"))
    coup = pd.read_csv(os.path.join(D, "coupling.csv"))
    resid = pd.read_csv(os.path.join(D, "eeg_residual_effects.csv"))
    cg_path = next((p for p in (os.path.join(work, "interpret", "case_groups.csv"),
                                os.path.join(D, "case_groups.csv")) if os.path.exists(p)), None)
    cg = pd.read_csv(cg_path) if cg_path else pd.DataFrame(columns=["group", "dx", "n"])
    best = "fusion[all|site_z|bp26|mlp]"
    LAB = {"bio_fusion": "Biomarker fusion: 4 EEG + 3 MRI markers → 2 scores → LR",
           "bio_fusion_nofit": "Biomarker fusion, no paired fitting (sum of pool log-odds)",
           "bio_mri": "Biomarker MRI score → LR", "bio_eeg": "Biomarker EEG score → LR",
           "lin_fusion": "Linear fusion, all 26 EEG + 16 MRI features",
           "lin_fusion_nofit": "Linear fusion, all features, no paired fitting",
           "lin_mri": "Linear MRI score (16 features) → LR",
           "bio_mri_nofit": "Biomarker MRI score alone, no paired fitting",
           "bio_eeg_nofit": "Biomarker EEG score alone, no paired fitting",
           "lin_mri_nofit": "Linear MRI score alone, no paired fitting",
           "lin_eeg_nofit": "Linear EEG score alone, no paired fitting",
           "lin_eeg": "Linear EEG score (26 features) → LR",
           "mri_lr": "MRI encoder → LR (MRI alone)",
           best: "Best MLP fusion [all|site_z|bp26|mlp] (exploratory)",
           "m1:pt_fusion_concat": "Model 1 fusion", "m1:pt_eeg_lr": "Model 1 EEG → LR",
           "m1:pt_mri_lr": "Model 1 MRI → LR", "m1:pt_eeg_head": "Model 1 EEG head"}
    order = ["bio_fusion_nofit", "bio_mri_nofit", "bio_eeg_nofit", "bio_fusion", "bio_mri",
             "bio_eeg", "lin_fusion_nofit", "lin_mri_nofit", "lin_eeg_nofit", "lin_fusion",
             "lin_mri", "lin_eeg", "mri_lr", best, "m1:pt_fusion_concat"]
    mt = pd.DataFrame({"Model": [LAB[m] for m in order if m in sm.index],
                       "macro-F1": [f"{sm.loc[m, 'macro_f1_mean']:.3f} ± {sm.loc[m, 'macro_f1_std']:.3f}"
                                    for m in order if m in sm.index],
                       "bal. acc": [f"{sm.loc[m, 'balanced_accuracy_mean']:.3f}" for m in order if m in sm.index],
                       "sens. CN": [f"{sm.loc[m, 'sensitivity_CN_mean']:.2f}" for m in order if m in sm.index],
                       "sens. AD": [f"{sm.loc[m, 'sensitivity_AD_mean']:.2f}" for m in order if m in sm.index],
                       "ROC AUC": [f"{sm.loc[m, 'roc_auc_mean']:.3f}" for m in order if m in sm.index]})
    ct = pd.DataFrame({"A": bt["model_a"].map(lambda m: LAB.get(m, m)),
                       "B": bt["model_b"].map(lambda m: LAB.get(m, m)),
                       "Δ macro-F1": bt["diff_a_minus_b"].map(lambda v: f"{v:+.3f}"),
                       "95% CI": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(bt["ci95_low"], bt["ci95_high"])],
                       "P(Δ>0)": bt["boot_frac_gt0"].map(lambda v: f"{v:.2f}")})
    exp = lambda s: {1: "↑ in AD", -1: "↓ in AD", 0: "—"}[int(s)]
    w = w.sort_values(["modality", "effective_weight"])
    wf = forest([(f"{r.modality}: {nice(r.feature)}", r.effective_weight, r.w_p2_5, r.w_p97_5,
                  "--series-1" if r.modality == "EEG" else "--series-2") for r in w.itertuples()],
                "effective weight in the fused model, log-odds of AD per within-site SD "
                "(mean and 2.5–97.5% range over the 50 outer splits)")
    wt = pd.DataFrame({"Marker": [f"{r.modality}: {nice(r.feature)}" for r in w.itertuples()],
                       "weight / SD": w["effective_weight"].map(lambda v: f"{v:+.3f}"),
                       "range over splits": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(w["w_p2_5"], w["w_p97_5"])],
                       "pool coefficient / SD": w["pool_coef"].map(lambda v: f"{v:+.3f}"),
                       "expected in AD": w["expected_sign"].map(exp),
                       "direction as expected": w["matches_expected"].map({True: "yes", False: "no"})})
    top = imp.head(15)
    it = pd.DataFrame({"Feature": [f"{m}: {nice(f)}" for m, f in zip(top["modality"], top["feature"])],
                       "share of |attribution|": top["share"].map(lambda v: f"{100 * v:.1f}%"),
                       "mean IG, AD": top["mean_ig_AD"].map(lambda v: f"{v:+.3f}"),
                       "mean IG, CN": top["mean_ig_CN"].map(lambda v: f"{v:+.3f}"),
                       "rank SD over repeats": top["rank_sd_over_repeats"].map(lambda v: f"{v:.1f}")})
    msh = info["attribution_modality_share"]
    # replicability
    mk = meta[meta["marker"]].sort_values(["modality", "pooled_d"])
    ff = forest([(f"{r.modality}: {nice(r.feature)}", r.pooled_d, r.ci_low, r.ci_high,
                  "--series-1" if r.modality == "EEG" else "--series-2") for r in mk.itertuples()],
                "pooled AD − CN Cohen's d across sites (random effects, 95% CI); MRI age-adjusted")
    sw = sites.pivot_table(index=["modality", "feature"], columns="site", values="d").round(2)
    meta_t = meta.copy()
    meta_t = meta_t.merge(sw.reset_index(), on=["modality", "feature"], how="left")
    site_cols = [c for c in sw.columns]
    mtab = pd.DataFrame({"Feature": [f"{m}: {nice(f)}" + (" ★" if k else "") for m, f, k in
                                     zip(meta_t["modality"], meta_t["feature"], meta_t["marker"])],
                         **{f"d {c}": meta_t[c].map(lambda v: "" if pd.isna(v) else f"{v:+.2f}") for c in site_cols},
                         "pooled d [95% CI]": [f"{d:+.2f} [{a:+.2f}, {b:+.2f}]" for d, a, b in
                                               zip(meta_t["pooled_d"], meta_t["ci_low"], meta_t["ci_high"])],
                         "I²": meta_t["I2"].map(lambda v: f"{100 * v:.0f}%"),
                         "same sign": [f"{a}/{b}" for a, b in zip(meta_t["sites_same_sign"], meta_t["n_sites"])],
                         "expected": meta_t["expected_sign"].map(exp),
                         "as expected": [("—" if e == 0 else ("yes" if np.sign(d) == e else "no"))
                                         for d, e in zip(meta_t["pooled_d"], meta_t["expected_sign"])]})
    n_exp = meta_t[meta_t["expected_sign"] != 0]
    n_ok = int(sum(np.sign(n_exp["pooled_d"]) == n_exp["expected_sign"]))
    n_sig = int(sum((np.sign(n_exp["pooled_d"]) == n_exp["expected_sign"]) &
                    ((n_exp["ci_low"] > 0) | (n_exp["ci_high"] < 0))))
    hk = harm[harm["feature"].isin(mk.loc[mk["modality"] == "EEG", "feature"])]
    ht = pd.DataFrame({"EEG marker": hk["feature"].map(nice),
                       "spread of control means across sites (SD units)": hk["cn_site_offset_sd"].map(lambda v: f"{v:.2f}"),
                       "pooled d, raw": hk["pooled_d_raw"].map(lambda v: f"{v:+.2f}"),
                       "pooled d, per-site z": hk["pooled_d_site_z"].map(lambda v: f"{v:+.2f}"),
                       "meta-analytic d": hk["meta_d"].map(lambda v: f"{v:+.2f}")})
    # coupling
    def ctab(adj):
        c = coup[coup["adjusted_for"] == adj]
        p = c.pivot_table(index="eeg_feature", columns="mri_feature", values="rho", sort=False)
        lo = c.pivot_table(index="eeg_feature", columns="mri_feature", values="ci_low", sort=False)
        hi = c.pivot_table(index="eeg_feature", columns="mri_feature", values="ci_high", sort=False)
        out = pd.DataFrame({"EEG \\ MRI": [nice(i) for i in p.index]})
        for col in p.columns:
            out[nice(col)] = [f"{p.loc[i, col]:+.2f}{'*' if (lo.loc[i, col] > 0 or hi.loc[i, col] < 0) else ''}"
                              for i in p.index]
        return out
    rt = pd.DataFrame({"EEG feature": resid["eeg_feature"].map(nice),
                       "variance explained by atrophy + age": resid["r2_explained_by_mri_age"].map(lambda v: f"{100 * v:.0f}%"),
                       "AD − CN d, raw": [f"{d:+.2f} [{a:+.2f}, {b:+.2f}]" for d, a, b in
                                          zip(resid["d_raw"], resid["d_raw_ci_low"], resid["d_raw_ci_high"])],
                       "AD − CN d, after removing atrophy": [f"{d:+.2f} [{a:+.2f}, {b:+.2f}]" for d, a, b in
                                                             zip(resid["d_residual"], resid["d_residual_ci_low"],
                                                                 resid["d_residual_ci_high"])]})
    zc = [c for c in cg.columns if c.endswith(" z") or c.startswith("P(AD)")]
    cgt = cg[["group", "dx", "n"] + zc].copy()
    for c in zc:
        cgt[c] = cgt[c].map(lambda v: f"{v:+.2f}" if not c.startswith("P(") else f"{v:.2f}")
    # groups of fewer than MIN_CELL people would publish one person's values: show counts only
    cgt.loc[cgt["n"] < MIN_CELL, zc] = "–"
    g = lambda m, c="macro_f1_mean": sm.loc[m, c]
    return f"""
<h2>6. Biological interpretation</h2>
<p>Three questions: which known AD markers drive the prediction (6.1–6.2), whether those markers
behave the same at every site (6.3), and how structure and function relate in the people who
have both scans (6.4). Steps 6.1 and 6.3 rest on the large pools. Step 6.4 uses only the 25 paired
participants and is descriptive.</p>

<h3>6.1 A transparent biomarker model</h3>
<p>Markers fixed in advance from the AD literature. <b>MRI:</b> hippocampus, entorhinal cortex and
lateral ventricle volume (/ ICV). <b>EEG:</b> theta/alpha ratio (temporal, posterior), posterior
relative alpha power and peak alpha frequency, z-scored within site. Each modality gets an L2
logistic regression pretrained on its pool (test participants removed per split), giving one score
per modality. The fusion is a logistic regression on the two scores, fitted on the paired training
fold. The fitted model is therefore a weighted sum of the 7 named markers. The same pipeline with
all 26 EEG + 16 MRI features (<i>linear fusion</i>) shows what the marker restriction costs.</p>
{table(mt, main_rows=(LAB['bio_fusion'],))}
{table(ct)}
<p>The 7-marker model scores {g('bio_fusion'):.3f} (ROC AUC {g('bio_fusion', 'roc_auc_mean'):.3f}),
against {g('mri_lr'):.3f} for MRI alone and {g(best):.3f} for the exploratory best MLP fusion.
Without any paired fitting, simply adding the two pool-trained log-odds, it scores
<b>{g('bio_fusion_nofit'):.3f}</b> (ROC AUC {g('bio_fusion_nofit', 'roc_auc_mean'):.3f}). This version
touches no paired label at all: markers fixed in advance, both scores trained on the pools. The
fair test of EEG's contribution is this model against its own MRI half
(<i>biomarker MRI score alone, no paired fitting</i>, {g('bio_mri_nofit'):.3f}).</p>
<h3>What the fused biomarker model weighs</h3>
<div class="box">{wf}</div>
{table(wt)}
<p>Effective weights are on the log-odds of AD per within-site standard deviation of each marker,
as applied by the paired-fitted fusion; the strong L2 penalty chosen on 20 people shrinks them, so
read their direction and ratio rather than their size. The pool coefficient is the marker's weight
inside its own modality's pool model. The modality weights come from the paired training fold; the
within-modality weights come from the pools.</p>

<h3>6.2 What drives the best MLP fusion</h3>
<p>The exploratory best fusion (<code>all|site_z|bp26|mlp</code>) is rebuilt for every split
(max |Δp| vs job 1 = {info['rebuilt_best_mlp_max_abs_dp']:.0e}). Its log-odds are attributed to the
26 EEG + 16 MRI inputs by integrated gradients from the pool mean, over all test predictions.
EEG carries <b>{100 * msh['EEG']:.0f}%</b> of the total absolute attribution and MRI
<b>{100 * msh['MRI']:.0f}%</b>. The feature ranking is fairly stable across repeats (mean Spearman
between repeats {info['attribution_rank_stability_spearman_mean']:.2f}). Top 15 features:</p>
{table(it)}
<p>Positive IG pushes towards AD. "Mean IG, AD/CN" averages over test participants of each group,
so a feature that separates the groups well has opposite signs in the two columns.</p>

<h3>6.3 Do the markers replicate across sites?</h3>
<p>AD − CN effect sizes computed separately within each site, then pooled by random-effects
meta-analysis. EEG sites: AR, CL (BrainLat) and GR (ds004504). MRI sites with ≥ 5 per group:
CLB, COB and PE, with d adjusted for age (OLS). I² is the share of variation between sites
beyond chance. Of the {len(n_exp)} features with an expected direction, <b>{n_ok}</b> have a pooled
effect in that direction, and <b>{n_sig}</b> of those have a 95% CI excluding 0.</p>
<div class="box">{ff}</div>
<h3>Why per-site normalisation is needed</h3>
{table(ht)}
<p>Within-site effect sizes are unchanged by per-site z-scoring. What it removes is the spread of
the site means. When that spread is comparable to the disease effect, pooling raw values mixes
site with diagnosis.</p>
<h3>All features</h3>
{table(mtab)}
<p>★ = pre-specified marker. EEG d is unadjusted, because BrainLat EEG ages are not linked here.</p>

<h3>6.4 Structure–function coupling in the 25 paired participants</h3>
<p>Partial Spearman correlations between EEG and MRI features. * = bootstrap 95% CI excludes 0
({int((coup['adjusted_for'] == 'age').sum())} pairs per table, no multiplicity correction).</p>
<p><b>Adjusted for age</b> (includes the shared disease effect):</p>
{table(ctab('age'))}
<p><b>Adjusted for age and diagnosis</b> (coupling within groups):</p>
{table(ctab('age + diagnosis'))}
<h3>Does EEG carry disease information beyond atrophy?</h3>
<p>Each EEG feature is regressed on hippocampus, entorhinal and ventricle volume plus age; the AD −
CN effect of the residual is compared with the raw effect. Bootstrap CIs re-fit the regression in
every resample. The composite is the mean of the 4 EEG markers, signed so that higher = more
AD-like.</p>
{table(rt)}
<h3>Who does EEG rescue?</h3>
<p>Groups of paired participants by whether MRI alone and the best fusion classify them correctly
(majority over 10 repeats). Mean z-scores against the paired site's controls in the pools:
MRI vs CLB controls, EEG vs CL controls. Negative volume z means atrophy; positive θ/α z
means EEG slowing.</p>
{table(cgt)}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eegv2_config.yaml")
    ap.add_argument("--findings", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    R = cfg["paths"]["results"]
    main_v = cfg["features"]["main_variant"]
    S, B, I = {}, [], {}
    for j in JOBS:
        d = os.path.join(R, j)
        if not os.path.exists(os.path.join(d, "metrics_summary.csv")):
            continue
        S[j] = pd.read_csv(os.path.join(d, "metrics_summary.csv"), index_col=0)
        b = pd.read_csv(os.path.join(d, "comparisons.csv"))
        B.append(b.assign(job=j))
        I[j] = json.load(open(os.path.join(d, "run_info.json")))
    allS = pd.concat([s for s in S.values()])
    allS = allS[~allS.index.duplicated()]
    boot = pd.concat(B, ignore_index=True)
    boot = boot[boot["metric"] == "macro_f1"].drop_duplicates(["model_a", "model_b"])
    lab = lambda m: label(m, main_v)[1]
    inv = pd.read_csv(os.path.join(R, "inventory_counts.csv"))
    fi = I["features"]

    key = ["m1:pt_fusion_concat", "m1:pt_eeg_lr", "mri_lr", f"fusion[{main_v}]",
           f"eeg_lr[{main_v}]", f"eeg_head[{main_v}]"]
    for t in ("cnn_sup", "cnn_ssl"):
        key += [f"{t}_fusion", f"{t}_fusion_emb", f"{t}_eeg_lr", f"{t}_eeg_head"]
    # best feature-variant fusion (exploratory, selected on the test folds)
    fus = allS[allS.index.str.startswith("fusion[")]
    best_v = fus["macro_f1_mean"].idxmax()
    if best_v not in key:
        key.insert(4, best_v)
    rows = [(*label(m, main_v), allS.loc[m, "macro_f1_mean"], allS.loc[m, "macro_f1_std"],
             allS.loc[m, "roc_auc_mean"]) for m in key if m in allS.index]
    main_rows = {lab(f"fusion[{main_v}]"), lab("cnn_sup_fusion"), lab("cnn_ssl_fusion")}

    g = lambda m, c="macro_f1_mean": allS.loc[m, c] if m in allS.index else float("nan")
    kpis = [(f"{g('m1:pt_fusion_concat'):.3f}", "Model 1 fusion (previous best)"),
            (f"{g(f'fusion[{main_v}]'):.3f}", "Job 1 main fusion (pre-specified)"),
            (f"{g(best_v):.3f}", "best feature fusion (exploratory, best of 24)"),
            (f"{max(g(m) for m in ('cnn_sup_fusion', 'cnn_sup_fusion_emb', 'cnn_ssl_fusion', 'cnn_ssl_fusion_emb')):.3f}",
             "best CNN fusion"),
            (f"{g('mri_lr'):.3f}", "MRI alone (same encoder)"),
            (f"{sum(v for k, v in fi['eeg_pool_by_site_dx'].items())}",
             "labelled EEG pool (was 72)")]

    # tables
    def mtab(models):
        models = [m for m in models if m in allS.index]
        return pd.DataFrame({
            "Model": [lab(m) for m in models],
            "macro-F1": [f"{g(m):.3f} ± {g(m, 'macro_f1_std'):.3f}" for m in models],
            "bal. acc": [f"{g(m, 'balanced_accuracy_mean'):.3f}" for m in models],
            "sens. CN": [f"{g(m, 'sensitivity_CN_mean'):.2f}" for m in models],
            "sens. AD": [f"{g(m, 'sensitivity_AD_mean'):.2f}" for m in models],
            "ROC AUC": [f"{g(m, 'roc_auc_mean'):.3f}" for m in models]})

    enc = pd.read_csv(os.path.join(R, "features", "eeg_encoders.csv"))
    grid = []
    for v in enc["variant"]:
        p, h, fs, e = v.split("|")
        grid.append({"pool": p, "harmonisation": h, "features": fs, "encoder": e,
                     "pool n": int(enc.set_index("variant").loc[v, "n_pool"]),
                     "pool val F1": enc.set_index("variant").loc[v, "val_f1_mean"],
                     "EEG head F1": g(f"eeg_head[{v}]"), "EEG→LR F1": g(f"eeg_lr[{v}]"),
                     "fusion F1": g(f"fusion[{v}]"), "fusion AUC": g(f"fusion[{v}]", "roc_auc_mean")})
    grid = pd.DataFrame(grid).sort_values(["pool", "harmonisation", "features", "encoder"])
    ct = pd.DataFrame({"A": boot["model_a"].map(lab), "B": boot["model_b"].map(lab),
                       "Δ macro-F1 (A − B)": boot["diff_a_minus_b"].map(lambda v: f"{v:+.3f}"),
                       "95% CI": [f"[{a:+.3f}, {b:+.3f}]" for a, b in
                                  zip(boot["ci95_low"], boot["ci95_high"])],
                       "P(Δ>0)": boot["boot_frac_gt0"].map(lambda v: f"{v:.2f}")})
    key_cmp = boot["model_b"].isin(["mri_lr", "m1:pt_fusion_concat", "m1:pt_eeg_lr",
                                    "m1:pt_eeg_head", "m1:pt_mri_lr"]) & \
        ~(boot["model_a"].str.startswith("fusion[") &
          ~boot["model_a"].isin([f"fusion[{main_v}]", best_v]))
    cnn_val = []
    for t in ("cnn_sup", "cnn_ssl"):
        if t in I:
            v = pd.read_csv(os.path.join(R, t, "cnn_validation.csv"))
            cnn_val.append({"CNN": "supervised" if t == "cnn_sup" else "SSL-pretrained + fine-tuned",
                            "ensemble size": len(v), "train / val recordings":
                            f"{int(v['n_train'].iat[0])} / {int(v['n_val'].iat[0])}",
                            "best epoch (median)": int(v["epoch"].median()),
                            "pool val AUC": f"{v['val_auc'].mean():.3f} ± {v['val_auc'].std():.3f}",
                            "pool val macro-F1": f"{v['val_macro_f1'].mean():.3f}",
                            "AUC on the 25 paired (EEG only)": f"{I[t]['paired25_auc_ensemble_score']:.3f}",
                            "runtime (min)": f"{I[t]['runtime_s'] / 60:.0f}"})
    cnn_val = pd.DataFrame(cnn_val)
    ssl_txt = ""
    if "cnn_ssl" in I and os.path.exists(os.path.join(R, "cnn_ssl", "ssl_log.csv")):
        sl = pd.read_csv(os.path.join(R, "cnn_ssl", "ssl_log.csv"))
        ssl_txt = (f"<p>Contrastive pretraining: {I['cnn_ssl']['ssl_pool_n']} recordings "
                   f"({', '.join(f'{k} {v}' for k, v in I['cnn_ssl']['ssl_pool_by_dx'].items())}), "
                   f"{int(sl['step'].max()) + 1} steps. Loss {sl['loss'].iat[0]:.2f} → "
                   f"{sl['loss'].iat[-1]:.2f}; the share of epochs whose nearest neighbour in the "
                   f"batch is the other epoch of the same recording went from "
                   f"{sl['pair_acc'].iat[0]:.2f} to {sl['pair_acc'].iat[-1]:.2f} "
                   f"(chance ≈ {1 / 255:.3f}).</p>")
    params = I.get("cnn_sup", I.get("cnn_ssl", {})).get("params", "")
    invp = inv.rename(columns={"files": "recordings", "excluded_before": "no signal / duplicate",
                               "processed_ok": "processed"})
    invp["used for"] = ["AD vs CN pools + SSL" if d in ("AD", "CN") else "SSL only"
                        for d in invp["dx"]]
    findings = open(args.findings).read() if args.findings else ""
    interp_html = interpretation(R, cfg["paths"]["work"])
    C = cfg["cnn"]
    cp = os.path.join(R, "complementarity.csv")
    comp_html = ""
    if os.path.exists(cp):
        cc = pd.read_csv(cp)
        cc = pd.DataFrame({"Fusion model": cc["model"].map(lab),
                           "MRI-alone errors": cc["mri_errors"], "fusion errors": cc["fusion_errors"],
                           "MRI errors fixed": cc["fixed"], "new errors (broken)": cc["broken"]})
        comp_html = table(cc, fmt={c: (lambda v: f"{v:.1f}") for c in cc.columns[1:]})

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EEG v2 Fusion Report</title><style>{CSS}</style></head><body><main>
<h1>Making EEG pull its weight: bigger EEG pool, harmonisation and CNN encoders</h1>
<p class="sub">CROSS-AD · BrainLat + OpenNeuro ds004504 · CN vs AD · pretrain-then-fuse, follow-up to
model 1 · {fi['repeats']} repeats × {fi['outer_folds']}-fold CV on the 25 paired participants
(identical folds)</p>
<div class="kpis">{''.join(f"<div class='kpi'><b>{a}</b><span>{esc(b)}</span></div>" for a, b in kpis)}</div>
{findings}

<h2>1. What changed since model 1</h2>
<ul>
<li><b>EEG pool:</b> OpenNeuro ds004504 (36 AD, 29 CN; 19-channel clinical EEG, Greece, site
<code>GR</code>) added to BrainLat AR + CL. The labelled EEG pool grows from 72 to
{kpis[-1][0]} recordings and from 2 to 3 sites.</li>
<li><b>Common montage:</b> every recording is cleaned as before, then mapped onto the 19 ds004504
channels (BrainLat BioSemi-128: inverse-angle weighting of the 3 nearest good electrodes) and
re-referenced to their average. All EEG features, including the paired participants', are now
computed on this montage, so model-1 EEG numbers are not identical inputs.</li>
<li><b>Site harmonisation:</b> <code>site_z</code> z-scores each site with its own pool rows;
<code>site_cn</code> with its own healthy controls only (deviation from the site's norm). Statistics
come from pool rows only, never from a test participant.</li>
<li><b>Extended features (<code>ext</code>):</b> the 26 band-power features plus aperiodic (1/f)
exponent and spectral entropy in each of 5 regions and global wPLI in 4 bands (40 total).</li>
<li><b>Encoders:</b> the model-1 MLP, an L2 logistic regression (1-D score), and a CNN on raw 2 s
epochs, trained either supervised or after self-supervised pretraining on every recording,
including FTD, PD and MS.</li>
<li><b>MRI side unchanged:</b> same model-1 MRI encoder, pool and seeds. <code>MRI encoder → LR</code>
reproduces model 1's MRI result exactly (Δ = 0).</li>
</ul>

<h2>2. Cohorts</h2>
{table(invp)}
<p>{fi['mri_pool_n']} MRI scans in the MRI pool, as in model 1. In the CNN jobs, all 25 paired
participants are removed from training, so the CNN pool is {I.get('cnn_sup', {}).get('cnn_pool_n', '—')}
labelled recordings (CL keeps only its 12 unpaired recordings).</p>

<h2>3. Models</h2>
<h3>Job 1: feature encoders (CPU)</h3>
<p>Grid of 2 pools × 3 harmonisations × 2 feature sets × 2 encoders = {fi['n_variants']} EEG
variants. For each outer split the test participants are removed from every pool, the EEG
encoder is pretrained on the pool and frozen, then three models are scored:
EEG head (no paired fitting), EEG embedding → LR, and [EEG embedding | MRI embedding] → LR.
The main variant <code>{esc(main_v)}</code> was fixed before running. Every other variant is
exploratory, and picking the best of {fi['n_variants']} on the same 25 participants is optimistic.</p>
<h3>Jobs 2–3: CNN on raw EEG (GPU)</h3>
<p>EEGNet-style network ({params:,} parameters): temporal conv (16 filters, 250 ms) → depthwise
spatial conv over 19 channels (×2) → ELU · avg-pool · dropout → separable conv (32) → ELU ·
pool → linear {C['emb_dim']}-dim embedding → linear head. Inputs: clean 2 s epochs (19 × 512),
normalised per recording. Augmentation: amplitude scaling, polarity flip, channel dropout, noise,
time shift. Training: AdamW (lr {C['lr']}, weight decay {C['weight_decay']}), class-balanced
cross-entropy over epochs, early stopping on a participant-level {int(C['val_fraction'] * 100)}%
validation split (balanced log-loss of the participant's mean logit). An ensemble of
{C['n_seeds']} CNNs (different seeds and validation splits). Participant EEG score = mean epoch
logit, averaged over the ensemble.</p>
<p><b>SSL variant:</b> before fine-tuning, the network is pretrained by contrastive learning:
two random epochs of the same recording form a positive pair, the other recordings in the batch
are negatives (NT-Xent, τ = {C['ssl']['temperature']}, {C['ssl']['batch_recordings']} recordings per
batch). It is then fine-tuned like the supervised CNN with lr {C['ssl']['finetune_lr']}.</p>
{ssl_txt}

<h2>4. Leakage control</h2>
<ol>
<li>Same 10 × 5 outer splits as the paired-only and model-1 runs (verified fold by fold).</li>
<li>Job 1: test participants are removed from both pools before any scaler, harmonisation
statistic, encoder or head is fitted.</li>
<li>Jobs 2–3: the CNNs and the SSL pretraining never see any of the 25 paired participants, so one
ensemble serves all splits. Its EEG scores are out-of-sample for both the paired training and
test folds.</li>
<li>ds004504 and BrainLat participants are different people. Duplicate screening of BrainLat
recordings against paired recordings is the same as in model 1.</li>
</ol>

<h2>5. Results</h2>
{dot_chart(rows, main_rows)}
<h3>Key models</h3>
{table(mtab(key), main_rows=main_rows)}
<h3>Pairwise comparisons (macro-F1, participant-level bootstrap)</h3>
{table(ct[key_cmp.to_numpy()])}
<p>A 95% interval that includes 0 means the 25 paired participants cannot tell the two models apart.</p>
<h3>Does EEG fix MRI's mistakes?</h3>
{comp_html}
<p>Mean per repeat over the 25 paired participants. "Fixed" = MRI alone wrong and fusion right;
"broken" = MRI alone right and fusion wrong.</p>
<h3>Job 1: all EEG variants</h3>
{table(grid, fmt={c: f3 for c in ('pool val F1', 'EEG head F1', 'EEG→LR F1', 'fusion F1', 'fusion AUC')})}
<p>"pool val F1" is the EEG encoder's macro-F1 on a 20% validation split of its own pool (mixed
sites). The other columns are on the 25 paired participants.</p>
<h3>Jobs 2–3: CNN ensembles</h3>
{table(cnn_val)}
<h3>All fusion variants vs MRI alone</h3>
{table(ct[boot["model_b"].eq("mri_lr").to_numpy()])}

{interp_html}
<h2>7. Limitations</h2>
<ul>
<li>Every final number still comes from 25 participants (15 AD, 10 CN) at one site.
The confidence intervals on differences are wide.</li>
<li>ds004504 is a different population, cap and protocol. Harmonisation reduces but cannot remove
site effects, and a pooled encoder can partly learn site.</li>
<li>The CNN pool keeps only 12 recordings from CL, the paired site, because the paired
participants are excluded from CNN training.</li>
<li>BrainLat high-density EEG is mapped to 19 channels, which smooths the signal spatially. Model-1
EEG features were computed on the native montage, so EEG inputs differ between the reports.</li>
<li>Exploratory variants and both CNNs are compared on the same 25 test participants. Treat the
best of them as a hypothesis for the next cohort, not a result.</li>
</ul>
<p class="sub">Generated by <code>make_eegv2_report.py</code> from aggregate tables in
<code>{esc(R)}</code>. Job runtimes: {', '.join(f"{j} {I[j]['runtime_s'] / 60:.0f} min" for j in I)}.
Python {fi['python']}, torch {fi['torch']}.</p>
</main><div id="tip"></div>
<script>
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{{
 el.addEventListener('mousemove',e=>{{const p=el.dataset.tip.split('|');
  tip.innerHTML='<b>'+p[0]+'</b><br>'+p.slice(1).join('<br>');tip.style.display='block';
  tip.style.left=Math.min(e.clientX+14,innerWidth-260)+'px';tip.style.top=(e.clientY+14)+'px';}});
 el.addEventListener('mouseleave',()=>tip.style.display='none');}});
</script></body></html>"""
    out = os.path.join(cfg["paths"]["report_dir"], "eegv2_fusion_report.html")
    with open(out, "w") as f:
        f.write(page)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

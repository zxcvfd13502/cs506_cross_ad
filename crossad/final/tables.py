"""
CROSS-AD: rebuild the README's result tables, headline numbers and result figures from the
committed aggregate results in results/ (no data access needed).

Outputs
  results/final/table1_main_results.csv     README Table 1 (9 methods)
  results/final/table2_ablations.csv        README Table 2 (selected model + 10 ablations)
  results/final/headline_numbers.json       every other number quoted in README Sec. 6
  results/final/tables.md                   both tables as Markdown
  reports/final/generated/*.png             model comparison, error analysis, biomarker effects

  python -m crossad.final.tables
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt     # noqa: E402
import pandas as pd                 # noqa: E402

SELECTED = "fusion[all|site_z|bp26|mlp]"
# (README label, input, results file, model name)
TABLE1 = [
    ("Demographics only", "Age + sex", "paired", "logreg_age_sex"),
    ("MRI only (pretrained encoder + LR)", "MRI", "eegv2/features", "mri_lr"),
    ("EEG only (raw EEG CNN)", "EEG", "eegv2/cnn_sup", "cnn_sup_eeg_head"),
    ("Early fusion (paired-only MLP)", "EEG + MRI", "paired", "fusion_concat"),
    ("Linear feature fusion", "EEG + MRI", "eegv2/interpret", "lin_fusion"),
    ("Score-level fusion", "EEG + MRI", "eegv2/features", "fusion[all|site_z|bp26|lr]"),
    ("CNN-embedding fusion", "EEG + MRI", "eegv2/cnn_sup", "cnn_sup_fusion_emb"),
    ("CROSS-AD (selected pretrain-then-fuse)", "EEG + MRI", "eegv2/features", SELECTED),
    ("CROSS-AD (seven-marker variant)", "EEG + MRI", "eegv2/interpret", "bio_fusion_nofit"),
]
TABLE2 = [
    ("Selected CROSS-AD", "eegv2/features", SELECTED),
    ("Without EEG stream", "eegv2/features", "mri_lr"),
    ("Without MRI stream", "eegv2/features", "eeg_lr[all|site_z|bp26|mlp]"),
    ("Without pool pretraining (paired MLP)", "paired", "fusion_concat"),
    ("Without external EEG site", "eegv2/features", "fusion[brainlat|site_z|bp26|mlp]"),
    ("BrainLat-only, native montage", "pretrain", "pt_fusion_concat"),
    ("Without per-site normalization", "eegv2/features", "fusion[all|none|bp26|mlp]"),
    ("Extended EEG features (+14)", "eegv2/features", "fusion[all|site_z|ext|mlp]"),
    ("Linear EEG encoder (1-D score)", "eegv2/features", "fusion[all|site_z|bp26|lr]"),
    ("CNN EEG encoder", "eegv2/cnn_sup", "cnn_sup_fusion_emb"),
    ("CNN + contrastive SSL", "eegv2/cnn_ssl", "cnn_ssl_fusion_emb"),
]
MARKERS = [("vol_hippocampus", "Hippocampus (MRI)"), ("vol_lateral_ventricle", "Lat. ventricles (MRI)"),
           ("vol_entorhinal", "Entorhinal (MRI)"), ("theta_alpha_ratio_temporal", "θ/α temporal (EEG)"),
           ("theta_alpha_ratio_posterior", "θ/α posterior (EEG)"),
           ("relpow_alpha_posterior", "α posterior (EEG)"), ("peak_alpha_freq", "Peak α freq (EEG)")]


def metrics(results, sub):
    return pd.read_csv(os.path.join(results, sub, "metrics_summary.csv"), index_col=0)


def row(results, sub, model):
    r = metrics(results, sub).loc[model]
    return {"macro_f1": r["macro_f1_mean"], "macro_f1_sd": r["macro_f1_std"],
            "roc_auc": r["roc_auc_mean"], "source": f"results/{sub}/metrics_summary.csv",
            "model_id": model}


def comparison(results, sub, a, b):
    c = pd.read_csv(os.path.join(results, sub, "comparisons.csv"))
    r = c[(c.model_a == a) & (c.model_b == b) & (c.metric == "macro_f1")].iloc[0]
    return {"diff": r["diff_a_minus_b"], "ci95": [r["ci95_low"], r["ci95_high"]],
            "frac_favoring_a": r["boot_frac_gt0"]}


def build(results="results"):
    t1 = pd.DataFrame([{"method": m, "input": i, **row(results, s, k)} for m, i, s, k in TABLE1])
    t2 = pd.DataFrame([{"variant": v, **row(results, s, k)} for v, s, k in TABLE2])
    t2["delta_f1_vs_full"] = t2["macro_f1"] - t2["macro_f1"].iloc[0]
    feat = metrics(results, "eegv2/features")
    grid = feat[feat.index.str.startswith("fusion[")]
    comp = pd.read_csv(os.path.join(results, "eegv2/complementarity.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(results, "eegv2/interpret/meta_effects.csv"))
    exp = meta[meta["expected_sign"] != 0]
    attr = pd.read_csv(os.path.join(results, "eegv2/interpret/mlp_attribution.csv"))
    res = pd.read_csv(os.path.join(results, "eegv2/interpret/eeg_residual_effects.csv"))
    head = {
        "n_grid_configurations": int(len(grid)),
        "selected_vs_mri": comparison(results, "eegv2/features", SELECTED, "mri_lr"),
        "selected_vs_brainlat_only": comparison(results, "eegv2/features", SELECTED,
                                                "m1:pt_fusion_concat"),
        "seven_marker_vs_its_mri": comparison(results, "eegv2/interpret", "bio_fusion_nofit",
                                              "bio_mri_nofit"),
        "seven_marker_mri_baseline_f1": metrics(results, "eegv2/interpret")
                                        .loc["bio_mri_nofit", "macro_f1_mean"],
        "grid_mean_f1_8d_mlp_embedding": grid[grid.index.str.endswith("mlp]")].macro_f1_mean.mean(),
        "grid_mean_f1_1d_lr_score": grid[grid.index.str.endswith("lr]")].macro_f1_mean.mean(),
        "mri_errors_per_repeat": comp.loc[SELECTED, "mri_errors"],
        "errors_fixed_per_repeat": comp.loc[SELECTED, "fixed"],
        "errors_introduced_per_repeat": comp.loc[SELECTED, "broken"],
        "biomarkers_with_expected_direction": int(len(exp)),
        "biomarkers_matching_direction": int(exp["matches_expected"].sum()),
        "biomarkers_ci_excluding_zero": int(((exp.ci_low > 0) | (exp.ci_high < 0)).sum()),
        "pooled_d": {f: meta.set_index("feature").loc[f, "pooled_d"] for f, _ in MARKERS},
        "attribution_share_eeg": attr[attr.modality == "EEG"]["share"].sum(),
        "attribution_share_hippocampus": attr.set_index("feature").loc["vol_hippocampus", "share"],
        "eeg_residual_effects": res.to_dict(orient="records"),
    }
    return t1, t2, head, comp, meta


def fmt(x, sd=None):
    return f"{x:.3f}" + (f" ± {sd:.3f}" if sd is not None else "")


def markdown(t1, t2):
    out = ["| Method | Input | Macro-F1 | ROC AUC |", "|---|---|---:|---:|"]
    for _, r in t1.iterrows():
        out.append(f"| {r.method} | {r.input} | {fmt(r.macro_f1, r.macro_f1_sd)} | {r.roc_auc:.3f} |")
    out += ["", "| Variant | Macro-F1 | ROC AUC | Δ F1 vs. full |", "|---|---:|---:|---:|"]
    for i, r in t2.iterrows():
        d = "—" if i == 0 else f"{r.delta_f1_vs_full:+.3f}"
        out.append(f"| {r.variant} | {r.macro_f1:.3f} | {r.roc_auc:.3f} | {d} |")
    return "\n".join(out) + "\n"


def figures(t1, comp, meta, out):
    os.makedirs(out, exist_ok=True)
    # 1. model comparison
    fig, ax = plt.subplots(figsize=(7.5, 4))
    d = t1.iloc[::-1]
    colors = ["#c44e52" if m.startswith("CROSS-AD") else "#8c8c8c" for m in d.method]
    ax.barh(d.method, d.macro_f1, xerr=d.macro_f1_sd, color=colors, capsize=3)
    for y, v in enumerate(d.macro_f1):
        ax.text(v + 0.04, y, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Macro-F1 (mean ± SD over 10 repeats of 5-fold CV, n = 25)")
    ax.set_title("Baselines vs. CROSS-AD")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "model_comparison.png"), dpi=150)
    plt.close(fig)
    # 2. error analysis vs MRI-only
    labels = {SELECTED: "CROSS-AD (selected)", "m1:pt_fusion_concat": "BrainLat-only fusion",
              "fusion[all|none|bp26|mlp]": "No site normalization",
              "cnn_sup_fusion_emb": "CNN-embedding fusion",
              "cnn_ssl_fusion_emb": "CNN + SSL fusion"}
    c = comp.loc[[m for m in labels if m in comp.index]]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    yy = range(len(c))
    ax.barh([y + 0.2 for y in yy], c.fixed, height=0.4, color="#4c72b0",
            label="MRI errors corrected")
    ax.barh([y - 0.2 for y in yy], c.broken, height=0.4, color="#dd8452",
            label="new errors introduced")
    ax.set_yticks(list(yy), [labels[m] for m in c.index])
    ax.invert_yaxis()
    ax.set_xlabel(f"participants per repeat (MRI-only baseline: "
                  f"{c.mri_errors.iloc[0]:.1f} errors)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("What adding EEG changes relative to MRI alone")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "error_analysis.png"), dpi=150)
    plt.close(fig)
    # 3. pooled biomarker effects
    m = meta.set_index("feature").loc[[f for f, _ in MARKERS]]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    yy = list(range(len(m)))[::-1]
    ax.errorbar(m.pooled_d, yy, xerr=[m.pooled_d - m.ci_low, m.ci_high - m.pooled_d],
                fmt="o", color="#333333", capsize=3)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(yy, [n for _, n in MARKERS])
    ax.set_xlabel("pooled AD − CN Cohen's d (random effects, 95% CI)")
    ax.set_title("Pre-specified markers across sites")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "biomarker_effects.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/final")
    ap.add_argument("--fig-dir", default="reports/final/generated")
    args = ap.parse_args()
    t1, t2, head, comp, meta = build(args.results)
    os.makedirs(args.out, exist_ok=True)
    t1.to_csv(os.path.join(args.out, "table1_main_results.csv"), index=False)
    t2.to_csv(os.path.join(args.out, "table2_ablations.csv"), index=False)
    with open(os.path.join(args.out, "headline_numbers.json"), "w") as f:
        json.dump(head, f, indent=1, default=float)
    md = markdown(t1, t2)
    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write(md)
    figures(t1, comp, meta, args.fig_dir)
    print(md)
    print(f"wrote {args.out}/ and {args.fig_dir}/")


if __name__ == "__main__":
    main()

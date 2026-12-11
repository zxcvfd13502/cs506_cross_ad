"""
CROSS-AD EEG v2: does adding EEG fix MRI's mistakes? For each fusion model and each repeat,
count paired participants that MRI alone (mri_lr) misclassifies but the fusion gets right
("fixed") and the reverse ("broken"); report the mean over repeats. Aggregate only.

  python -m crossad.eegv2.complementarity --config configs/eegv2_config.yaml
"""
import argparse
import os

import pandas as pd
import yaml

MODELS = ["m1:pt_fusion_concat", "fusion[{main}]", "fusion[all|site_z|bp26|mlp]",
          "fusion[all|none|bp26|mlp]", "fusion[brainlat|none|bp26|mlp]",
          "cnn_sup_fusion", "cnn_sup_fusion_emb", "cnn_ssl_fusion", "cnn_ssl_fusion_emb"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eegv2_config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    with open(cfg["pretrain_config"]) as f:
        m1work = yaml.safe_load(f)["paths"]["work"]
    W = cfg["paths"]["work"]
    P = pd.concat([pd.read_csv(os.path.join(W, "features_oof_predictions.csv")),
                   pd.read_csv(os.path.join(W, "cnn_sup", "oof_predictions.csv")),
                   pd.read_csv(os.path.join(W, "cnn_ssl", "oof_predictions.csv")),
                   pd.read_csv(os.path.join(m1work, "oof_predictions.csv"))
                     .query("model == 'pt_fusion_concat'").assign(model="m1:pt_fusion_concat")])
    P = P.drop_duplicates(["model", "repeat", "row"])
    P["ok"] = (P["p1"] > P["p0"]).astype(int) == P["y"]
    ref = P[P["model"] == "mri_lr"].set_index(["repeat", "row"])["ok"]
    out = []
    for m in [x.format(main=cfg["features"]["main_variant"]) for x in MODELS]:
        q = P[P["model"] == m].set_index(["repeat", "row"])["ok"].reindex(ref.index)
        d = pd.DataFrame({"mri": ref, "fus": q}).reset_index()
        per = d.groupby("repeat").apply(lambda g: pd.Series({
            "mri_errors": (~g["mri"]).sum(), "fusion_errors": (~g["fus"]).sum(),
            "fixed": (~g["mri"] & g["fus"]).sum(), "broken": (g["mri"] & ~g["fus"]).sum()}))
        out.append({"model": m, **per.mean().round(2).to_dict()})
    out = pd.DataFrame(out)
    os.makedirs(cfg["paths"]["results"], exist_ok=True)
    out.to_csv(os.path.join(cfg["paths"]["results"], "complementarity.csv"), index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()

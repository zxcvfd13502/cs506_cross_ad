"""
CROSS-AD EEG v2, jobs 2 and 3 (GPU): a small CNN (EEGNet-style) on raw 2 s EEG epochs on
the common 19-channel montage, as the EEG encoder of the pretrain-then-fuse model.

  --mode supervised   train the CNN on CN/AD recordings of BrainLat (AR, CL) + ds004504 (GR)
  --mode ssl          first pretrain the CNN without labels on *every* recording (AD, CN,
                      FTD, PD, MS) by contrastive learning (two epochs of the same recording
                      = positive pair, NT-Xent), then fine-tune it on the CN/AD recordings

Leakage control: all 25 paired participants are excluded from CNN training and from SSL, so
the CNN never sees a paired participant and one set of CNNs serves every outer split (their
EEG embeddings are out-of-sample for both the paired training and test folds). Recordings
are normalised per recording (channel means removed, divided by one recording-level SD),
which needs no labels and no other participant. Early stopping uses a participant-level
validation split of the CNN pool (stratified by site x diagnosis), different per seed.

An ensemble of n_seeds CNNs is trained. For each paired participant: mean epoch logit per
CNN -> mean over CNNs = EEG score; 8-dim embedding of the first CNN. Then on the same
10 x 5 outer splits as before (model-1 MRI encoder per split):
  <tag>_eeg_head     CNN ensemble probability, no paired fitting
  <tag>_eeg_lr       EEG score -> logistic regression on paired train
  <tag>_fusion       [EEG score | MRI embedding] -> logistic regression       (main)
  <tag>_fusion_emb   [CNN embedding (8) | MRI embedding] -> logistic regression
  mri_lr             model-1 MRI encoder -> LR (reference)

  python -m crossad.eegv2.cnn --config configs/eegv2_config.yaml --mode supervised --device cuda:0
  python -m crossad.eegv2.cnn --config configs/eegv2_config.yaml --mode ssl --device cuda:1
  add --smoke for a quick end-to-end check (2 CNNs, few epochs, 1 repeat)
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from crossad.eegv2.common import Setup, evaluate, load_cfg
from crossad.paired.paired_train import macro_f1


# ------------------------------------------------------------------ model
class EEGNet(nn.Module):
    def __init__(self, n_ch=19, emb=8, F1=16, D=2, F2=32, drop=0.25):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D),
            nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 16)), nn.Dropout(drop), nn.Flatten())
        self.emb = nn.Linear(F2 * 16, emb)
        self.head = nn.Linear(emb, 2)
        self.proj = nn.Sequential(nn.Linear(F2 * 16, 128), nn.ReLU(), nn.Linear(128, 64))

    def forward(self, x):
        h = self.body(x.unsqueeze(1))
        e = self.emb(h)
        return e, self.head(e), h


def augment(x, g):
    B = x.shape[0]
    x = x * (0.7 + 0.6 * torch.rand(B, 1, 1, device=x.device, generator=g))
    x = x * torch.where(torch.rand(B, 1, 1, device=x.device, generator=g) < 0.5, -1.0, 1.0)
    x = x * (torch.rand(B, x.shape[1], 1, device=x.device, generator=g) > 0.1)
    x = x + 0.1 * torch.randn(x.shape, device=x.device, generator=g)
    shift = int(torch.randint(-64, 65, (1,), generator=g, device=x.device))
    return torch.roll(x, shift, dims=2)


# ------------------------------------------------------------------ data
class EpochBank:
    """All epochs of all processed recordings on the GPU (float16), one row per epoch."""

    def __init__(self, work, participants, device):
        X, rec = [], []
        for i, p in enumerate(participants):
            x = np.load(os.path.join(work, "epochs", f"{p}.npz"))["X"].astype(np.float32)
            x -= x.mean(axis=(0, 2), keepdims=True)
            x /= x.std() + 1e-6
            X.append(x.astype(np.float16))
            rec.append(np.full(len(x), i))
        self.X = torch.tensor(np.concatenate(X), device=device)
        self.rec = np.concatenate(rec)
        self.ids = list(participants)
        self.rows = {p: np.where(self.rec == i)[0] for i, p in enumerate(participants)}
        self.device = device

    def batch(self, idx):
        return self.X[torch.as_tensor(idx, device=self.device)].float()

    @torch.no_grad()
    def summarise(self, model, parts, bs=1024):
        """participant -> (mean embedding, mean logit difference AD-CN)."""
        model.eval()
        out = {}
        for p in parts:
            r = self.rows[p]
            E, L = [], []
            for i in range(0, len(r), bs):
                e, l, _ = model(self.batch(r[i:i + bs]))
                E.append(e)
                L.append(l[:, 1] - l[:, 0])
            out[p] = (torch.cat(E).mean(0).cpu().numpy(), float(torch.cat(L).mean()))
        return out


# ------------------------------------------------------------------ training
def balanced_logloss(y, s):
    p = 1 / (1 + np.exp(-np.clip(s, -30, 30)))
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.mean([-np.mean(np.log(p[y == 1])), -np.mean(np.log(1 - p[y == 0]))]))


def train_supervised(bank, tr, va, labels, C, lr, seed, init=None, log=None, tag=""):
    torch.manual_seed(seed)
    g = torch.Generator(device=bank.device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EEGNet(emb=C["emb_dim"]).to(bank.device)
    if init is not None:
        model.load_state_dict(init)
    idx = np.concatenate([bank.rows[p] for p in tr])
    ye = np.concatenate([np.full(len(bank.rows[p]), labels[p]) for p in tr])
    cnt = np.bincount(ye, minlength=2)
    w = torch.tensor(len(ye) / (2 * cnt), dtype=torch.float32, device=bank.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=C["weight_decay"])
    yva = np.array([labels[p] for p in va])
    best, best_state, wait, hist = np.inf, None, 0, []
    for ep in range(C["max_epochs"]):
        model.train()
        perm = rng.permutation(len(idx))
        tot = 0.0
        for i in range(0, len(perm), C["batch_size"]):
            b = perm[i:i + C["batch_size"]]
            x = augment(bank.batch(idx[b]), g)
            yt = torch.as_tensor(ye[b], device=bank.device)
            _, l, _ = model(x)
            loss = Fn.cross_entropy(l, yt, weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        s = bank.summarise(model, va)
        sv = np.array([s[p][1] for p in va])
        vl = balanced_logloss(yva, sv)
        auc = roc_auc_score(yva, sv) if len(set(yva)) == 2 else np.nan
        f1 = macro_f1(yva, np.column_stack([-sv, sv]))
        hist.append({"tag": tag, "seed": seed, "epoch": ep, "train_loss": tot / len(idx),
                     "val_logloss": vl, "val_auc": auc, "val_macro_f1": f1})
        if vl < best - 1e-4:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= C["patience"]:
                break
    model.load_state_dict(best_state)
    if log is not None:
        log += hist
    b = min(hist, key=lambda h: h["val_logloss"])
    print(f"    {tag} seed {seed}: best epoch {b['epoch']} val logloss {b['val_logloss']:.3f} "
          f"AUC {b['val_auc']:.3f} F1 {b['val_macro_f1']:.3f} ({len(hist)} epochs)", flush=True)
    return model, b


def train_ssl(bank, parts, C, seed, log):
    S = C["ssl"]
    torch.manual_seed(seed)
    g = torch.Generator(device=bank.device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EEGNet(emb=C["emb_dim"]).to(bank.device)
    opt = torch.optim.AdamW(model.parameters(), lr=S["lr"], weight_decay=C["weight_decay"])
    B = min(S["batch_recordings"], len(parts))
    t0 = time.time()
    for step in range(S["steps"]):
        model.train()
        ps = rng.choice(len(parts), B, replace=False)
        a, b = [], []
        for j in ps:
            r = bank.rows[parts[j]]
            i1, i2 = rng.choice(len(r), 2, replace=False)
            a.append(r[i1])
            b.append(r[i2])
        x = augment(bank.batch(np.concatenate([a, b])), g)
        _, _, h = model(x)
        z = Fn.normalize(model.proj(h), dim=1)
        sim = z @ z.T / S["temperature"]
        sim.fill_diagonal_(-1e9)
        tgt = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(bank.device)
        loss = Fn.cross_entropy(sim, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == S["steps"] - 1:
            acc = float((sim.argmax(1) == tgt).float().mean())
            log.append({"step": step, "loss": float(loss), "pair_acc": acc})
            print(f"    ssl step {step}: loss {float(loss):.3f} pair acc {acc:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eegv2_config.yaml")
    ap.add_argument("--mode", choices=["supervised", "ssl"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=2, help="CPU processes for the bootstrap")
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_cfg(args.config)
    C = dict(cfg["cnn"])
    C["ssl"] = dict(C["ssl"])
    tag = "cnn_sup" if args.mode == "supervised" else "cnn_ssl"
    reps = C["repeats"]
    out_work = os.path.join(cfg["paths"]["work"], tag)
    res = os.path.join(cfg["paths"]["results"], tag)
    n_boot = None
    if args.smoke:
        C.update(n_seeds=2, max_epochs=3, patience=2)
        C["ssl"]["steps"] = 30
        reps, n_boot = 1, 50
        out_work += "_smoke"
        res = os.path.join(cfg["paths"]["work"], f"{tag}_smoke_results")
    os.makedirs(out_work, exist_ok=True)
    S = Setup(cfg)
    torch.backends.cudnn.benchmark = True

    E = S.eeg
    paired_ids = set(S.df["mri_id"])
    lab_sites = cfg["features"]["pools"]["all"]
    pool = E[E["dx"].isin(S.classes) & E["site"].isin(lab_sites) &
             ~E["participant"].isin(paired_ids)].reset_index(drop=True)
    ssl_parts = E.loc[~E["participant"].isin(paired_ids), "participant"].tolist()
    assert not paired_ids & set(pool["participant"]) and not paired_ids & set(ssl_parts)
    cmap = {c: i for i, c in enumerate(S.classes)}
    labels = dict(zip(pool["participant"], pool["dx"].map(cmap)))
    bank = EpochBank(cfg["paths"]["work"], E["participant"].tolist(), args.device)
    print(f"{tag}: {bank.X.shape[0]} epochs from {len(bank.ids)} recordings on {args.device}; "
          f"CNN pool {len(pool)} ({pool.groupby(['site', 'dx']).size().to_dict()}); "
          f"SSL pool {len(ssl_parts)}", flush=True)

    log, ssl_log, val_rows = [], [], []
    init = None
    if args.mode == "ssl":
        init = train_ssl(bank, ssl_parts, C, cfg["paired"]["cv"]["seed"], ssl_log)
        pd.DataFrame(ssl_log).to_csv(os.path.join(out_work, "ssl_log.csv"), index=False)
    lr = C["ssl"]["finetune_lr"] if args.mode == "ssl" else C["lr"]
    strat = pool["site"] + "_" + pool["dx"]
    paired_out = []
    for s in range(C["n_seeds"]):
        seed = cfg["paired"]["cv"]["seed"] + 1000 + s
        sss = StratifiedShuffleSplit(1, test_size=C["val_fraction"], random_state=seed)
        tri, vai = next(sss.split(pool, strat))
        tr, va = pool["participant"].iloc[tri].tolist(), pool["participant"].iloc[vai].tolist()
        model, best = train_supervised(bank, tr, va, labels, C, lr, seed, init, log, tag)
        val_rows.append({"seed": s, **{k: best[k] for k in ("epoch", "val_logloss", "val_auc",
                                                             "val_macro_f1")},
                         "n_train": len(tr), "n_val": len(va)})
        summ = bank.summarise(model, S.df["mri_id"].tolist())
        for p, (e, l) in summ.items():
            paired_out.append({"participant": p, "seed": s, "score": l,
                               **{f"emb{j}": v for j, v in enumerate(e)}})
    pd.DataFrame(log).to_csv(os.path.join(out_work, "train_log.csv"), index=False)
    po = pd.DataFrame(paired_out)
    po.to_csv(os.path.join(out_work, "paired_eeg_outputs.csv"), index=False)

    # ---- paired stage on the outer splits
    score = po.groupby("participant")["score"].mean().loc[S.df["mri_id"]].to_numpy()[:, None]
    emb0 = po[po["seed"] == 0].set_index("participant").loc[S.df["mri_id"],
                                                             [f"emb{j}" for j in range(C["emb_dim"])]]
    emb0 = emb0.to_numpy()
    prob = 1 / (1 + np.exp(-score))
    prob = np.hstack([1 - prob, prob])
    rows = []
    for rep, k, tr, te in [s_ for s_ in S.splits if s_[0] < reps]:
        zm, _ = S.mri_embedding(rep, k, te)
        rows += S.rows("mri_lr", rep, k, te, S.head(zm, tr, te, rep, k)[0])
        rows += S.rows(f"{tag}_eeg_head", rep, k, te, prob[te])
        rows += S.rows(f"{tag}_eeg_lr", rep, k, te, S.head(score, tr, te, rep, k)[0])
        rows += S.rows(f"{tag}_fusion", rep, k, te,
                       S.head(np.hstack([score, zm]), tr, te, rep, k)[0])
        rows += S.rows(f"{tag}_fusion_emb", rep, k, te,
                       S.head(np.hstack([emb0, zm]), tr, te, rep, k)[0])
        print(f"  paired head repeat {rep} fold {k} done", flush=True)
    preds = pd.DataFrame(rows)
    preds.to_csv(os.path.join(out_work, "oof_predictions.csv"), index=False)
    comps = [(f"{tag}_fusion", "mri_lr"), (f"{tag}_fusion", "m1:pt_fusion_concat"),
             (f"{tag}_eeg_lr", "m1:pt_eeg_lr"), (f"{tag}_eeg_head", "m1:pt_eeg_head"),
             (f"{tag}_fusion_emb", "mri_lr"), (f"{tag}_fusion", f"{tag}_eeg_lr")]
    vr = pd.DataFrame(val_rows)
    os.makedirs(res, exist_ok=True)
    vr.to_csv(os.path.join(res, "cnn_validation.csv"), index=False)
    if ssl_log:
        pd.DataFrame(ssl_log).to_csv(os.path.join(res, "ssl_log.csv"), index=False)
    yv = S.y
    info = {"job": tag, "repeats": reps, "n_seeds": C["n_seeds"], "smoke": args.smoke,
            "cnn_pool_n": len(pool),
            "cnn_pool_by_site_dx": {f"{a}/{b}": int(n) for (a, b), n in
                                    pool.groupby(["site", "dx"]).size().items()},
            "ssl_pool_n": len(ssl_parts) if args.mode == "ssl" else 0,
            "ssl_pool_by_dx": E[E["participant"].isin(ssl_parts)]["dx"].value_counts().to_dict()
                              if args.mode == "ssl" else {},
            "n_epochs_bank": int(bank.X.shape[0]),
            "paired_in_cnn_training": 0,
            "val_auc_mean": float(vr["val_auc"].mean()),
            "val_macro_f1_mean": float(vr["val_macro_f1"].mean()),
            "paired25_auc_ensemble_score": float(roc_auc_score(yv, score[:, 0])),
            "params": sum(p.numel() for p in EEGNet(emb=C["emb_dim"]).parameters()),
            "config": C, "device": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else args.device,
            "python": platform.python_version(), "torch": torch.__version__}
    summ, boot = evaluate(S, preds, comps, res, jobs=args.jobs, n_boot=n_boot)
    info["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(res, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    pd.set_option("display.width", 250)
    print(vr.round(3).to_string())
    print(summ[["macro_f1_mean", "macro_f1_std", "roc_auc_mean"]].round(3).to_string())
    print(boot[boot["metric"] == "macro_f1"].round(3).to_string())
    print(f"paired-25 AUC of the ensemble EEG score: {info['paired25_auc_ensemble_score']:.3f}; "
          f"runtime {info['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()

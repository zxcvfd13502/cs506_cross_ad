"""
CROSS-AD EEG v2, step 1: build the extended EEG inventory and put every recording on a
common 19-channel 10-20 montage.

Inventory  every resting-state recording in the BrainLat EEG tree (AD, bvFTD, PD, MS, HC)
           plus every OpenNeuro ds004504 recording (AD, FTD, CN; site "GR").
           Paired participants (paired_cohort.csv) use the exact file of the paired run and
           are keyed by their MRI_ID. Recordings with the same sample count / channel count /
           sampling rate as a paired recording under another ID are dropped (CLB00008/09 trap).
Per recording (cleaning identical to crossad/paired/paired_eeg_features.py)
           EEG channels, average reference, 1-30 Hz, 256 Hz, <= 300 s, 2 s epochs, bad-channel
           and bad-epoch rejection on the native montage
           -> map onto the 19 ds004504 channels (BrainLat: inverse-angle weighting of the 3
              nearest good BioSemi electrodes; ds004504: the channel itself, neighbours only
              if it was rejected) -> re-reference to the 19-channel average
           -> features per epoch, median over epochs:
              bp26  relative delta/theta/alpha/beta + theta/alpha in 4 regions + global, PAF
              ext   bp26 + aperiodic (1/f) exponent per region (5) + spectral entropy per
                    region (5) + global wPLI in delta/theta/alpha/beta (4)
Outputs (participant-level, local): <work>/eeg_all.csv, eeg_all_features.csv, eeg_all_qc.csv,
                                    epochs/<participant>.npz  (float16 uV, n_ep x 19 x 512)
Aggregate (git-safe):               <results>/inventory_counts.csv

  python -m crossad.eegv2.prepare --config configs/eegv2_config.yaml [--jobs 8] [--limit 6]
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import mne
import numpy as np
import pandas as pd
import yaml

from crossad.paired.paired_audit import eeg_index
from crossad.paired.paired_eeg_features import clean_epochs
from crossad.preprocess.prepare_brainlat_eeg import BANDS, data_status, ensure_positions, harmonize, \
    load_continuous, subject_key
from crossad.pretrain.pretrain_cohorts import eeg_header

mne.set_log_level("ERROR")
USABLE = ("embedded", "fdt present", "v7.3 (unchecked)")


def load_cfg(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["paired_config"]) as f:
        cfg["paired"] = yaml.safe_load(f)
    return cfg


# ------------------------------------------------------------------ inventory
def build_inventory(cfg):
    P, D = cfg["paired"], cfg["data"]
    paired = pd.read_csv(os.path.join(P["paths"]["work"], "paired_cohort.csv"))
    key2pair = {subject_key(e): (m, p) for e, m, p in
                zip(paired["eeg_id"], paired["mri_id"], paired["eeg_path"])}
    root = os.path.join(P["data"]["root"], P["data"]["eeg_dir"])
    rows = []
    for key, files in eeg_index(root, P["eeg"]["exclude_name_parts"]).items():
        for p in files:
            rel = os.path.relpath(p, root).split(os.sep)
            if rel[0] not in D["brainlat_groups"]:
                continue
            mid, ppath = key2pair.get(key, ("", None))
            rows.append({"dataset": "BrainLat", "eeg_key": key, "eeg_id": f"sub-{key}",
                         "dx": D["brainlat_groups"][rel[0]], "site": rel[1],
                         "eeg_path": ppath or p, "mri_id": mid, "paired": bool(mid)})
    bl = pd.DataFrame(rows)
    bl["eeg_status"] = [data_status(p)[0] for p in bl["eeg_path"]]
    bl["usable"] = bl["eeg_status"].isin(USABLE)
    # one recording per EEG ID: the usable one (paired ones already point at the paired file)
    bl = bl.sort_values(["eeg_key", "usable"], ascending=[True, False])
    n_multi = int(bl.duplicated("eeg_key").sum())
    bl = bl.drop_duplicates("eeg_key")
    sig = ["n_samples", "n_chan", "srate"]
    for i in bl.index[bl["usable"]]:
        try:
            bl.loc[i, sig] = eeg_header(bl.at[i, "eeg_path"])
        except Exception as e:
            bl.loc[i, ["usable", "eeg_status"]] = [False, f"header error: {type(e).__name__}"]
    ref = bl[bl["paired"]][sig + ["eeg_id"]].rename(columns={"eeg_id": "dup_of_paired"})
    cand = bl[~bl["paired"] & bl["usable"]].merge(ref, on=sig)
    bl["dup_of_paired"] = bl["eeg_id"].map(dict(zip(cand["eeg_id"], cand["dup_of_paired"])))
    bl["participant"] = bl["mri_id"].where(bl["paired"], bl["eeg_id"])

    ds_root = D["ds004504_root"]
    part = pd.read_csv(os.path.join(ds_root, "participants.tsv"), sep="\t")
    ds = []
    for r in part.itertuples():
        f = glob.glob(os.path.join(ds_root, r.participant_id, "eeg", "*_eeg.set"))
        ds.append({"dataset": "ds004504", "eeg_key": r.participant_id,
                   "eeg_id": r.participant_id, "dx": D["ds004504_groups"][r.Group],
                   "site": "GR", "eeg_path": f[0] if f else None, "mri_id": "",
                   "paired": False, "eeg_status": "embedded" if f else "missing",
                   "usable": bool(f), "dup_of_paired": np.nan,
                   "participant": f"ds004504-{r.participant_id}",
                   "age": r.Age, "sex": r.Gender, "mmse": r.MMSE})
    inv = pd.concat([bl, pd.DataFrame(ds)], ignore_index=True)
    inv["exclusion_reason"] = ""
    inv.loc[~inv["usable"], "exclusion_reason"] = "no signal (" + inv["eeg_status"] + ")"
    inv.loc[inv["usable"] & inv["dup_of_paired"].notna(), "exclusion_reason"] = \
        "same length/channels/srate as a paired recording"
    assert inv["participant"].is_unique
    missing = set(paired["mri_id"]) - set(inv.loc[inv["exclusion_reason"] == "", "participant"])
    assert not missing, f"paired participants without usable EEG: {missing}"
    return inv, n_multi


# ------------------------------------------------------------------ montage mapping
def mapping_matrix(raw, names, targets):
    """(19, n_kept) weights: inverse-angle weighting of the 3 nearest kept electrodes;
    a kept channel that *is* the target (same name) is used alone."""
    std = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    pos = raw.get_montage().get_positions()["ch_pos"]
    P = np.array([pos[c] for c in names], float)
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    W = np.zeros((len(targets), len(names)))
    for i, t in enumerate(targets):
        if t in names:
            W[i, names.index(t)] = 1
            continue
        u = std[t] / np.linalg.norm(std[t])
        ang = np.arccos(np.clip(P @ u, -1, 1))
        nn_ = np.argsort(ang)[:3]
        w = 1 / np.maximum(ang[nn_], 1e-3)
        W[i, nn_] = w / w.sum()
    return W


# ------------------------------------------------------------------ features
def features(X, sfreq, chans, regions, E):
    """X: (n_ep, 19, n_t) uV. Returns per-epoch bp feature matrix + recording-level extras."""
    n_fft = X.shape[2]
    win = np.hanning(n_fft)
    S = np.fft.rfft(X * win, axis=2)                                   # (n_ep, ch, f)
    f = np.fft.rfftfreq(n_fft, 1 / sfreq)
    keep = (f >= E["l_freq"]) & (f <= E["h_freq"])
    p = (np.abs(S) ** 2)[:, :, keep]
    fk = f[keep]
    tot = p.sum(axis=2)
    rel = {b: p[:, :, (fk >= lo) & (fk < hi)].sum(axis=2) / tot for b, (lo, hi) in BANDS.items()}
    ix = {"global": np.arange(len(chans)),
          **{r: np.array([chans.index(c) for c in cs]) for r, cs in regions.items()}}
    cols, F = [], []
    for r, i in ix.items():
        for b in BANDS:
            cols.append(f"relpow_{b}_{r}")
            F.append(rel[b][:, i].mean(axis=1))
        cols.append(f"theta_alpha_ratio_{r}")
        F.append(rel["theta"][:, i].mean(axis=1) / rel["alpha"][:, i].mean(axis=1))
    F = np.stack(F, axis=1)
    vec = dict(zip(cols, np.median(F, axis=0)))
    med = np.median(p, axis=0)                                         # (ch, f)
    a = (fk >= 7) & (fk <= 13)
    gspec = med.mean(axis=0)
    vec["peak_alpha_freq"] = float(fk[a][np.argmax(gspec[a])])
    # ---- extended
    ext = {}
    fit = ((fk >= 2) & (fk < 7)) | ((fk > 14) & (fk <= 30))           # alpha peak excluded
    pn = p / tot[..., None]
    ent = -(pn * np.log(pn + 1e-20)).sum(axis=2) / np.log(pn.shape[2])  # (n_ep, ch)
    for r, i in ix.items():
        spec = med[i].mean(axis=0)
        slope = np.polyfit(np.log10(fk[fit]), np.log10(spec[fit]), 1)[0]
        ext[f"aperiodic_exp_{r}"] = float(-slope)
        ext[f"spectral_entropy_{r}"] = float(np.median(ent[:, i].mean(axis=1)))
    iu = np.triu_indices(len(chans), 1)
    Sk = S[:, :, keep]
    for b, (lo, hi) in BANDS.items():
        bi = (fk >= lo) & (fk < hi)
        Z = Sk[:, :, bi]                                               # (n_ep, ch, fb)
        im = np.imag(Z[:, iu[0]] * np.conj(Z[:, iu[1]]))               # (n_ep, pairs, fb)
        wpli = np.abs(im.sum(0)) / np.maximum(np.abs(im).sum(0), 1e-20)
        ext[f"wpli_{b}_global"] = float(wpli.mean())
    return F, cols, vec, ext


def process(args):
    row, E, D, work = args
    q = {"participant": row["participant"], "dx": row["dx"], "site": row["site"]}
    try:
        raw, kind = load_continuous(row["eeg_path"])
        q.update(orig_sfreq=raw.info["sfreq"], orig_nchan=len(raw.ch_names),
                 orig_seconds=round(raw.times[-1], 1), kind=kind)
        raw = harmonize(raw, E["max_seconds"])
        if raw.info["sfreq"] != E["sfreq"]:
            raw.resample(E["sfreq"])
        if not ensure_positions(raw):
            raise RuntimeError("no channel positions")
        X, names, cq = clean_epochs(raw, E)
        q.update(cq)
        if cq["n_clean_epochs"] < E["min_clean_epochs"]:
            q["status"] = f"excluded: {cq['n_clean_epochs']} clean epochs"
            return None, q
        W = mapping_matrix(raw, names, D["channels"])
        X = np.einsum("tc,ecs->ets", W, X)
        X -= X.mean(axis=1, keepdims=True)                             # 19-channel average ref
        F, cols, vec, ext = features(X, E["sfreq"], D["channels"], D["regions"], E)
        np.savez_compressed(os.path.join(work, "epochs", f"{row['participant']}.npz"),
                            X=X.astype(np.float16), bp=F.astype(np.float32),
                            bp_cols=np.array(cols))
        q["status"] = "ok"
        return {"participant": row["participant"], "dx": row["dx"], "site": row["site"],
                **vec, **ext}, q
    except Exception as e:
        q["status"] = f"error: {type(e).__name__}: {str(e)[:120]}"
        return None, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eegv2_config.yaml")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N per dataset x dx (smoke)")
    ap.add_argument("--work", default=None, help="override paths.work (smoke test)")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    E, D = cfg["paired"]["eeg"], cfg["data"]
    work = args.work or cfg["paths"]["work"]
    res = cfg["paths"]["results"] if not args.work else os.path.join(work, "results")
    os.makedirs(os.path.join(work, "epochs"), exist_ok=True)
    os.makedirs(res, exist_ok=True)

    inv, n_multi = build_inventory(cfg)
    inv.to_csv(os.path.join(work, "eeg_all.csv"), index=False)
    todo = inv[inv["exclusion_reason"] == ""]
    if args.limit:
        todo = pd.concat([todo[todo["paired"]].head(2),
                          todo.groupby(["dataset", "dx"]).head(args.limit // 2)]) \
                 .drop_duplicates("participant")
    print(f"inventory: {len(inv)} recordings ({n_multi} extra files per ID dropped), "
          f"{len(todo)} to process", flush=True)
    os.environ["OMP_NUM_THREADS"] = "1"
    tasks = [(r, E, D, work) for r in todo.to_dict("records")]
    feats, qc = [], []
    with ProcessPoolExecutor(args.jobs) as ex:
        for f, q in ex.map(process, tasks, chunksize=1):
            qc.append(q)
            if f:
                feats.append(f)
            print(f"  {q['participant']} {q['dx']} {q['site']}: {q['status']} "
                  f"({q.get('n_clean_epochs', '?')}/{q.get('n_epochs', '?')} ep, "
                  f"{q.get('n_bad_channels', '?')} bad ch)", flush=True)
    feats, qc = pd.DataFrame(feats), pd.DataFrame(qc)
    feats.to_csv(os.path.join(work, "eeg_all_features.csv"), index=False)
    qc.to_csv(os.path.join(work, "eeg_all_qc.csv"), index=False)
    inv = inv.merge(qc[["participant", "status"]], on="participant", how="left")
    inv["processed"] = inv["status"].eq("ok")
    counts = inv.groupby(["dataset", "site", "dx"]).agg(
        files=("participant", "size"), excluded_before=("exclusion_reason", lambda s: (s != "").sum()),
        processed_ok=("processed", "sum")).reset_index()
    counts.to_csv(os.path.join(res, "inventory_counts.csv"), index=False)
    print(counts.to_string())
    print(f"wrote {len(feats)} feature rows")


if __name__ == "__main__":
    main()

"""
Shared BrainLat EEG helpers used by the paired, pretrain and EEG v2 pipelines: subject IDs
from file names, signal-presence check (.set header vs .fdt), loading, electrode positions,
scalp regions and the common harmonisation (EEG channels only, average reference, 1-30 Hz
band-pass, 256 Hz, at most max_seconds).
"""
import os
import re

import mne
import numpy as np
import scipy.io

mne.set_log_level("ERROR")

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def subject_key(s):
    """Canonical subject key from an ID or filename: sub-30011 / s6_sub-30011_rs-HEP_eeg -> 30011,
    sub_509 / suj_509_rs_eeg / Suj_502_extero -> 509, s40001_AR_PD_reject -> 40001."""
    s = str(s)
    m = re.search(r"(?:sub|suj)[-_](\d+)", s, re.I) or re.match(r"s(\d{4,})", s, re.I)
    return str(int(m.group(1))) if m else None



def data_status(path):
    """'embedded', 'fdt present' or 'fdt missing' -- read from the .set header only."""
    try:
        m = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False,
                             variable_names=["EEG", "data"])
    except NotImplementedError:          # MATLAB v7.3 (HDF5): let MNE handle it
        return "v7.3 (unchecked)", None
    d = getattr(m["EEG"], "data", None) if "EEG" in m else m.get("data")
    if not isinstance(d, str):
        return "embedded", None
    folder = os.path.dirname(path)
    candidates = [os.path.join(folder, d), os.path.splitext(path)[0] + ".fdt"]
    return ("fdt present" if any(os.path.exists(c) for c in candidates) else "fdt missing"), d



def load_continuous(path):
    """Load an EEGLAB .set file as Raw; epoched files are concatenated."""
    try:
        return mne.io.read_raw_eeglab(path, preload=True), "continuous"
    except Exception as raw_err:
        try:
            ep = mne.read_epochs_eeglab(path)
        except Exception:
            raise raw_err                # the continuous-reader error is the informative one
        data = np.concatenate(list(ep.get_data()), axis=-1)
        raw = mne.io.RawArray(data, ep.info)
        return raw, f"epoched({len(ep)})"



def ensure_positions(raw):
    """Make sure channels have 3-D positions (needed for region features)."""
    mont = raw.get_montage()
    if mont is not None:
        pos = np.array(list(mont.get_positions()["ch_pos"].values()))
        valid = np.isfinite(pos).all(axis=1) & (np.abs(pos).sum(axis=1) > 0)
        if valid.sum() >= 0.8 * len(raw.ch_names):
            return True
    for name in ("biosemi128", "standard_1005"):
        std = mne.channels.make_standard_montage(name)
        if sum(ch in std.ch_names for ch in raw.ch_names) >= 0.8 * len(raw.ch_names):
            raw.set_montage(std, on_missing="ignore")
            return True
    return False



def region_of(pos):
    """Coarse scalp region from head coordinates (meters, +y = nose, +x = right)."""
    x, y, _ = pos
    if y > 0.03:
        return "frontal"
    if y < -0.04:
        return "posterior"
    if abs(x) > 0.05:
        return "temporal"
    return "central"



def harmonize(raw, max_seconds):
    raw.pick("eeg")
    drop = [ch for ch in raw.ch_names if re.match(r"(EXG|EOG|ECG|EMG|M[12]$)", ch, re.I)]
    raw.drop_channels(drop)
    raw.set_eeg_reference("average", verbose=False)
    raw.filter(1.0, 30.0, verbose=False)
    if raw.info["sfreq"] != 256:
        raw.resample(256, verbose=False)
    if raw.times[-1] > max_seconds:
        raw.crop(0, max_seconds)
    return raw

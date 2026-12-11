"""EEG spectral features on synthetic signals with a known answer."""
import numpy as np
import pytest

from crossad.eegv2.prepare import features

SFREQ, N_T = 256, 512                                  # 2-s epochs, as in configs/paired_config.yaml
E = {"l_freq": 1.0, "h_freq": 30.0}
CHANS = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
         "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
REGIONS = {"frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"], "central": ["C3", "C4", "Cz"],
           "temporal": ["T3", "T4", "T5", "T6"], "posterior": ["P3", "P4", "Pz", "O1", "O2"]}


def signal(freq, n_ep=12, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(N_T) / SFREQ
    X = np.sin(2 * np.pi * freq * t)[None, None, :] * np.ones((n_ep, len(CHANS), 1))
    return 10 * (X + noise * rng.normal(size=X.shape))          # microvolts


def test_relative_band_powers_sum_to_one():
    _, cols, vec, _ = features(signal(10), SFREQ, CHANS, REGIONS, E)
    for r in ("global", *REGIONS):
        tot = sum(vec[f"relpow_{b}_{r}"] for b in ("delta", "theta", "alpha", "beta"))
        assert tot == pytest.approx(1.0, abs=0.02)
    assert len(cols) == 25 and len(vec) == 26               # 25 band features + peak alpha = bp26


@pytest.mark.parametrize("freq", [8.5, 10.0, 11.5])
def test_peak_alpha_frequency(freq):
    _, _, vec, _ = features(signal(freq), SFREQ, CHANS, REGIONS, E)
    assert vec["peak_alpha_freq"] == pytest.approx(freq, abs=0.5)


def test_eeg_slowing_raises_theta_alpha_ratio():
    """A 6 Hz-dominated ('slowed') recording has a far higher theta/alpha ratio than a 10 Hz one."""
    slow = features(signal(6), SFREQ, CHANS, REGIONS, E)[2]["theta_alpha_ratio_posterior"]
    fast = features(signal(10), SFREQ, CHANS, REGIONS, E)[2]["theta_alpha_ratio_posterior"]
    assert slow > 10 * fast


def test_extended_features_are_finite():
    _, _, _, ext = features(signal(10, seed=1), SFREQ, CHANS, REGIONS, E)
    assert len(ext) == 14 and all(np.isfinite(v) for v in ext.values())

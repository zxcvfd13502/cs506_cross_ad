| Method | Input | Macro-F1 | ROC AUC |
|---|---|---:|---:|
| Demographics only | Age + sex | 0.475 ± 0.044 | 0.493 |
| MRI only (pretrained encoder + LR) | MRI | 0.784 ± 0.048 | 0.849 |
| EEG only (raw EEG CNN) | EEG | 0.756 ± 0.000 | 0.860 |
| Early fusion (paired-only MLP) | EEG + MRI | 0.777 ± 0.036 | 0.862 |
| Linear feature fusion | EEG + MRI | 0.803 ± 0.039 | 0.883 |
| Score-level fusion | EEG + MRI | 0.799 ± 0.060 | 0.893 |
| CNN-embedding fusion | EEG + MRI | 0.816 ± 0.047 | 0.913 |
| CROSS-AD (selected pretrain-then-fuse) | EEG + MRI | 0.908 ± 0.026 | 0.970 |
| CROSS-AD (seven-marker variant) | EEG + MRI | 0.913 ± 0.023 | 0.937 |

| Variant | Macro-F1 | ROC AUC | Δ F1 vs. full |
|---|---:|---:|---:|
| Selected CROSS-AD | 0.908 | 0.970 | — |
| Without EEG stream | 0.784 | 0.849 | -0.124 |
| Without MRI stream | 0.728 | 0.768 | -0.180 |
| Without pool pretraining (paired MLP) | 0.777 | 0.862 | -0.131 |
| Without external EEG site | 0.869 | 0.948 | -0.039 |
| BrainLat-only, native montage | 0.840 | 0.905 | -0.068 |
| Without per-site normalization | 0.873 | 0.951 | -0.035 |
| Extended EEG features (+14) | 0.800 | 0.882 | -0.108 |
| Linear EEG encoder (1-D score) | 0.799 | 0.893 | -0.109 |
| CNN EEG encoder | 0.816 | 0.913 | -0.092 |
| CNN + contrastive SSL | 0.814 | 0.910 | -0.094 |

"""Model output shapes for every encoder / fusion mode, and the gate's weights."""
import pytest
import torch

from crossad.paired.paired_train import CrossAD


@pytest.mark.parametrize("mode", ["eeg", "mri", "concat", "gate"])
def test_output_shape(mode, small_cfg):
    model = CrossAD(mode, d_eeg=26, d_mri=16, n_cls=2, hp=small_cfg).eval()
    xe, xm = torch.randn(7, 26), torch.randn(7, 16)
    out = model(xe if mode != "mri" else None, xm if mode != "eeg" else None)
    assert out.shape == (7, 2)


def test_gate_weights_sum_to_one(small_cfg):
    model = CrossAD("gate", 26, 16, 2, small_cfg).eval()
    model(torch.randn(5, 26), torch.randn(5, 16))
    assert torch.allclose(model.last_gate.sum(1), torch.ones(5))


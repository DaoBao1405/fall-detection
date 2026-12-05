"""Behavioral checks for v2 networks, serialization and causal blocks."""
import numpy as np
import pytest
import torch

from falldet.metrics import predicted_labels
from falldet.models import (PoseTransformer, RecurrentClassifier, ResidualTemporalBlock,
                            build_model, load_checkpoint, save_checkpoint)
from scripts.compare_architectures import calibrate_threshold, configurations


@pytest.mark.parametrize("name", ["rnn", "lstm", "gru", "stacked_lstm", "transformer", "tcn"])
@pytest.mark.parametrize("variant", ["architecture", "tuned"])
def test_v2_forward_backward_and_checkpoint(name, variant, tmp_path):
    cfg = configurations(name, 3, 2)[variant]
    model = build_model(name, 36, 2, 100, **cfg["model"][name])
    x = torch.randn(3, 31, 36, requires_grad=True)
    logits = model(x)
    assert logits.shape == (3, 2) and torch.isfinite(logits).all()
    logits.square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    expected = model(x.detach()).detach()
    dest = tmp_path / "model.pt"
    save_checkpoint(dest, model, dict(model_name=name, model_kwargs=cfg["model"][name],
        classes=["fall", "no_fall"], preprocess={"seq_len": 100}, in_dim=36,
        architecture_version=2, decision_threshold=0.73))
    loaded, meta = load_checkpoint(dest)
    torch.testing.assert_close(loaded(x.detach()), expected, rtol=0, atol=0)
    assert meta["architecture_version"] == 2 and meta["decision_threshold"] == 0.73


def test_causal_block_cannot_read_future():
    block = ResidualTemporalBlock(6, 8, 5, 2, 0.0, norm="layer", causal=True).eval()
    a = torch.randn(2, 6, 30)
    b = a.clone()
    b[..., 12:] += 10 * torch.randn_like(b[..., 12:])
    torch.testing.assert_close(block(a)[..., :12], block(b)[..., :12], rtol=0, atol=0)


def test_transformer_layers_have_independent_weights():
    model = PoseTransformer(36, 2, 100, d_model=32, nhead=2, num_layers=2, independent_init=True)
    assert not torch.equal(model.encoder.layers[0].self_attn.in_proj_weight,
                           model.encoder.layers[1].self_attn.in_proj_weight)


def test_forget_bias_is_one_not_two():
    model = RecurrentClassifier(36, 2, hidden=8, layers=2, init_weights=True)
    for layer in range(2):
        ih = getattr(model.rnn, f"bias_ih_l{layer}").chunk(4)[1]
        hh = getattr(model.rnn, f"bias_hh_l{layer}").chunk(4)[1]
        torch.testing.assert_close(ih + hh, torch.ones(8))


def test_threshold_is_selected_from_validation():
    y = np.array([0, 0, 1, 1])
    p = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.1, 0.9]])
    result = calibrate_threshold(y, p)
    assert 0.7 < result["threshold"] <= 0.8
    assert result["calibrated"]["per_class"]["fall"]["f1"] == 1.0
    np.testing.assert_array_equal(predicted_labels(p, ["fall", "no_fall"], result["threshold"]), y)


def test_threshold_respects_class_order():
    p = np.array([[0.2, 0.8], [0.4, 0.6]])
    np.testing.assert_array_equal(predicted_labels(p, ["no_fall", "fall"], 0.7), [1, 0])

"""Checkpoint selection must use validation and respect early-stopping patience."""
import numpy as np
import pytest

from falldet.config import load_config
from falldet.dataset import Sample
from falldet.train import run_training


def small_run(tmp_path):
    cfg = load_config("configs/default.yaml", ["train.device=cpu", "train.epochs=8",
        "model.lstm.hidden=4", "preprocess.seq_len=4", "preprocess.norm_mode=minmax",
        "train.selection_metric=balanced_accuracy", "train.early_stopping_patience=2"])
    samples = []
    for i in range(8):
        kpts = np.ones((4, 17, 3), dtype=np.float32)
        kpts[..., 0] = np.arange(17)
        path = tmp_path / f"clip{i}.npz"
        np.savez(path, keypoints=kpts, size=[640, 480])
        samples.append(Sample(str(path), i % 2, str(i)))
    return cfg, {"train": samples[:4], "val": samples[4:], "test": []}


def test_balanced_accuracy_checkpoint_and_patience(tmp_path, monkeypatch):
    cfg, splits = small_run(tmp_path)
    predictions = iter([[0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]])

    def scripted_validation(model, loader, device):
        return np.array([0, 0, 1, 1]), np.eye(2)[next(predictions)]

    monkeypatch.setattr("falldet.train.predict", scripted_validation)
    result = run_training(cfg, tmp_path / "run", splits)
    assert result["selection"] == {"metric": "balanced_accuracy", "best_epoch": 2,
                                   "best_score": 1.0, "epochs_completed": 4}
    assert result["history"][1]["val_balanced_accuracy"] == 1.0
    assert "test" not in result  # search trials do not evaluate held-out test data


def test_early_stopping_requires_validation(tmp_path):
    cfg, splits = small_run(tmp_path)
    splits["val"] = []
    with pytest.raises(ValueError, match="non-empty validation"):
        run_training(cfg, tmp_path / "run", splits)


def test_default_selection_still_uses_weighted_f1(tmp_path, monkeypatch):
    cfg, splits = small_run(tmp_path)
    cfg["train"].pop("selection_metric")
    cfg["train"].pop("early_stopping_patience")
    cfg["train"]["epochs"] = 3
    predictions = iter([[0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]])
    monkeypatch.setattr("falldet.train.predict", lambda *args:
        (np.array([0, 0, 1, 1]), np.eye(2)[next(predictions)]))
    result = run_training(cfg, tmp_path / "run", splits)
    assert result["selection"] == {"metric": "f1", "best_epoch": 2,
                                   "best_score": 1.0, "epochs_completed": 3}


def test_fall_f1_loss_tiebreak_does_not_reset_patience(tmp_path, monkeypatch):
    cfg, splits = small_run(tmp_path)
    cfg["train"].update(selection_metric="fall_f1", selection_tiebreak="loss")
    confidences = iter([0.6, 0.7, 0.8])

    def validation(*args):
        confidence = next(confidences)
        y = np.array([0, 0, 1, 1])
        probs = np.full((4, 2), 1 - confidence)
        probs[np.arange(4), y] = confidence
        return y, probs

    monkeypatch.setattr("falldet.train.predict", validation)
    result = run_training(cfg, tmp_path / "run", splits)
    assert result["selection"] == {"metric": "fall_f1", "best_epoch": 3,
                                   "best_score": 1.0, "epochs_completed": 3}


@pytest.mark.parametrize("key,value", [("selection_metric", "loss"), ("early_stopping_patience", 0)])
def test_invalid_selection_settings(tmp_path, key, value):
    cfg, splits = small_run(tmp_path)
    cfg["train"][key] = value
    with pytest.raises(ValueError):
        run_training(cfg, tmp_path / "run", splits)

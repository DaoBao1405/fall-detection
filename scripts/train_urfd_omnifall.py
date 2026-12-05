"""Train and compare LSTM, Transformer, TCN, and Ensemble on URFD + OmniFall (3 datasets).

Leak-free split:
  - train: URFD fold-0 train+val (484 clips) + OmniFall train (1,161 clips) = 1,645 clips
  - val  : OmniFall val (295 clips, cross-subject)
  - test : OmniFall test (378 clips, cross-subject) + URFD fold-0 test (126 clips, video-grouped)
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from falldet.dataset import PoseSequenceDataset, samples_from_json, scan_pose_dir
from falldet.models import load_checkpoint
from falldet.train import predict, run_training


def eval_probs(y_true, probs, thr: float = 0.5) -> dict:
    yt = (np.asarray(y_true) == 0).astype(int)
    yp = (probs[:, 0] >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    acc = accuracy_score(yt, yp)
    return dict(P=round(p * 100, 2), R=round(r * 100, 2), F1=round(f1 * 100, 2), Acc=round(acc * 100, 2))


def eval_checkpoints(ckpt_paths: list[Path], samples, pre: dict) -> dict:
    ds = PoseSequenceDataset(samples, pre)
    loader = DataLoader(ds, batch_size=256)
    all_probs = []
    y_true = None
    for cp in ckpt_paths:
        m, _ = load_checkpoint(cp, "cpu")
        yt, pr = predict(m, loader, torch.device("cpu"))
        y_true = yt
        all_probs.append(pr)
    avg = np.mean(all_probs, axis=0)
    return eval_probs(y_true, avg, 0.5)


def main() -> None:
    classes = ["fall", "no_fall"]
    of_root = ROOT / "data/poses/omnifall/staged_3ds"
    of_train = scan_pose_dir(of_root / "train", classes)
    of_val = scan_pose_dir(of_root / "val", classes)
    of_test = scan_pose_dir(of_root / "test", classes)

    urfd_split = json.loads((ROOT / "webcam_ready/20261202_improved/models/lstm/split.json").read_text(encoding="utf-8"))

    def fix_paths(items):
        out = []
        for s in items:
            p = Path(s["path"])
            if not p.exists():
                p = ROOT / "data/poses/urfd_all_s10" / ("fall" if s["label"] == 0 else "no_fall") / p.name
            out.append({**s, "path": str(p)})
        return samples_from_json(out)

    urfd_train = fix_paths(urfd_split["train"]) + fix_paths(urfd_split["val"])
    urfd_test = fix_paths(urfd_split["test"])
    assert not ({s.group for s in urfd_train} & {s.group for s in urfd_test}), "URFD train/test leakage!"

    combined_splits = {"train": urfd_train + of_train, "val": of_val, "test": of_test}
    n_tr = len(combined_splits["train"])
    print(f"Combined train: {n_tr} (URFD {len(urfd_train)} + OmniFall {len(of_train)}) "
          f"| val: {len(of_val)} | OmniFall test: {len(of_test)} | URFD test: {len(urfd_test)}", flush=True)

    base_pre = {
        "seq_len": 100, "joints": "body15", "interpolate": False, "max_missing": 0.67,
        "norm_mode": "rp", "rp_size": [640, 480], "rp_scale": True, "use_conf": False,
        "extra": ["hip_y", "hip_vy", "neck_vy", "aspect", "torso"], "conf_thr": 0.3,
    }

    report = {"before": {}, "after": {}}
    print("\n=== BEFORE: OLD URFD-ONLY MODELS (THR=0.5) ===", flush=True)
    old_dir = ROOT / "webcam_ready/20261202_improved/models"
    for name, cps in [
        ("old_lstm", [old_dir / "lstm/best.pt"]),
        ("old_transformer", [old_dir / "transformer/best.pt"]),
        ("old_tcn", [old_dir / "tcn/best.pt"]),
        ("old_ensemble", [old_dir / "lstm/best.pt", old_dir / "transformer/best.pt"]),
    ]:
        m_of = eval_checkpoints(cps, of_test, base_pre)
        m_ur = eval_checkpoints(cps, urfd_test, base_pre)
        report["before"][name] = {"omnifall_test": m_of, "urfd_test": m_ur}
        print(f"  {name:16s} | OmniFall_test(378): {m_of} | URFD_test(126): {m_ur}", flush=True)

    out_root = ROOT / "runs/urfd_plus_omnifall_20261202"
    specs = [
        ("lstm", {"hidden": 64, "dropout": 0.25, "pooling": "meanmax", "layer_norm": True, "init_weights": True}, 2,
         {"lr": 0.001, "class_weights": True}),
        ("transformer", {"d_model": 64, "nhead": 4, "num_layers": 2, "dim_ff": 128, "dropout": 0.25, "pooling": "mean", "independent_init": True}, 2,
         {"lr": 0.0008, "class_weights": True}),
        ("tcn", {"channels": 48, "kernel": 5, "layers": 3, "dropout": 0.2, "residual": True, "norm": "layer"}, 2,
         {"lr": 0.001, "class_weights": True}),
    ]

    for name, mkw, av, tr_extra in specs:
        print(f"\n=== TRAINING NEW {name.upper()} ON URFD + OMNIFALL ===", flush=True)
        cfg = {
            "classes": classes,
            "data": {"real_dir": str(of_root), "split": "predefined", "seed": 42, "cache_preprocess": False},
            "preprocess": copy.deepcopy(base_pre),
            "augment": {"enabled": True, "flip_prob": 0.5, "crop_min": 0.9, "noise_std": 0.01},
            "model": {"name": name, name: mkw, "architecture_version": av},
            "train": {
                "epochs": 80, "batch_size": 64, "weight_decay": 0.0005, "grad_clip": 1.0,
                "device": "cpu", "optimizer": "adamw", "selection_metric": "fall_f1",
                "selection_tiebreak": "loss", "early_stopping_patience": 18, "log_every": 10,
                "decision_threshold": 0.5, **tr_extra,
            },
        }
        run_training(cfg, out_root / name, splits=combined_splits)

    print("\n=== AFTER: NEW URFD + OMNIFALL MODELS (THR=0.5) ===", flush=True)
    for name, cps in [
        ("new_lstm", [out_root / "lstm/best.pt"]),
        ("new_transformer", [out_root / "transformer/best.pt"]),
        ("new_tcn", [out_root / "tcn/best.pt"]),
        ("new_ensemble_LT", [out_root / "lstm/best.pt", out_root / "transformer/best.pt"]),
        ("new_ensemble_3", [out_root / "lstm/best.pt", out_root / "transformer/best.pt", out_root / "tcn/best.pt"]),
    ]:
        m_of = eval_checkpoints(cps, of_test, base_pre)
        m_ur = eval_checkpoints(cps, urfd_test, base_pre)
        report["after"][name] = {"omnifall_test": m_of, "urfd_test": m_ur}
        print(f"  {name:16s} | OmniFall_test(378): {m_of} | URFD_test(126): {m_ur}", flush=True)

    (out_root / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

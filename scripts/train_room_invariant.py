"""Train room-invariant models (torso normalization + relative motion + domain randomization)
on balanced URFD (2x) + OmniFall (GMDCSA24 + caucafall + le2i) and benchmark new-room invariance.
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

from falldet.dataset import PoseSequenceDataset, load_clip, samples_from_json, scan_pose_dir
from falldet.models import load_checkpoint
from falldet.preprocess import prepare_sequence
from falldet.train import predict, run_training


def eval_probs(y_true, probs, thr: float = 0.5) -> dict:
    yt = (np.asarray(y_true) == 0).astype(int)
    yp = (probs[:, 0] >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    acc = accuracy_score(yt, yp)
    return dict(P=round(p * 100, 2), R=round(r * 100, 2), F1=round(f1 * 100, 2), Acc=round(acc * 100, 2))


def eval_checkpoints(ckpt_paths: list[Path], samples, pre: dict, stress_new_room: bool = False) -> dict:
    if not stress_new_room:
        ds = PoseSequenceDataset(samples, pre)
        loader = DataLoader(ds, batch_size=256)
        all_probs, y_true = [], None
        for cp in ckpt_paths:
            m, _ = load_checkpoint(cp, "cpu")
            yt, pr = predict(m, loader, torch.device("cpu"))
            y_true = yt
            all_probs.append(pr)
        return eval_probs(y_true, np.mean(all_probs, axis=0), 0.5)

    # Simulate a very different room: 16:9 1280x720 camera, person 0.65x smaller (farther), shifted down +140px
    xs, ys = [], []
    for s in samples:
        kpts, size = load_clip(s.path)
        k = kpts.copy()
        vis = k[..., 2] > 0
        k[..., 0] = np.where(vis, k[..., 0] * 0.65 + 260.0, 0.0)
        k[..., 1] = np.where(vis, k[..., 1] * 0.65 + 140.0, 0.0)
        xs.append(prepare_sequence(k, pre, frame_size=(1280, 720)))
        ys.append(s.label)
    X = torch.from_numpy(np.stack(xs))
    all_probs = []
    for cp in ckpt_paths:
        m, _ = load_checkpoint(cp, "cpu")
        with torch.no_grad():
            all_probs.append(torch.softmax(m(X), dim=1).numpy())
    return eval_probs(np.array(ys), np.mean(all_probs, axis=0), 0.5)


def main() -> None:
    classes = ["fall", "no_fall"]
    of_root = ROOT / "data/poses/omnifall/staged_3ds"
    of_train = scan_pose_dir(of_root / "train", classes)
    of_val = scan_pose_dir(of_root / "val", classes)
    of_test = scan_pose_dir(of_root / "test", classes)

    urfd_split = json.loads((ROOT / "webcam_ready/20261202_improved/models_urfd_backup/lstm/split.json").read_text(encoding="utf-8"))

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
    assert not ({s.group for s in urfd_train} & {s.group for s in urfd_test})

    # Oversample URFD 2x in training so URFD + OmniFall are balanced across domains
    combined_splits = {"train": urfd_train + urfd_train + of_train, "val": of_val, "test": of_test}
    print(f"Balanced train: {len(combined_splits['train'])} (URFD 2x={len(urfd_train)*2} + OmniFall={len(of_train)}) "
          f"| val: {len(of_val)} | OmniFall test: {len(of_test)} | URFD test: {len(urfd_test)}", flush=True)

    inv_pre = {
        "seq_len": 100, "joints": "body15", "interpolate": False, "max_missing": 0.67,
        "norm_mode": "torso", "rp_size": [640, 480], "rp_scale": True, "use_conf": False,
        "extra": ["hip_dy", "hip_vy_norm", "neck_vy_norm", "aspect_iso", "torso_iso"], "conf_thr": 0.3,
    }
    old_pre = {
        "seq_len": 100, "joints": "body15", "interpolate": False, "max_missing": 0.67,
        "norm_mode": "rp", "rp_size": [640, 480], "rp_scale": True, "use_conf": False,
        "extra": ["hip_y", "hip_vy", "neck_vy", "aspect", "torso"], "conf_thr": 0.3,
    }

    out_root = ROOT / "runs/room_invariant_20261202"
    specs = [
        ("lstm", {"hidden": 64, "dropout": 0.25, "pooling": "meanmax", "layer_norm": True, "init_weights": True}, 2,
         {"lr": 0.001, "class_weights": True}),
        ("transformer", {"d_model": 64, "nhead": 4, "num_layers": 2, "dim_ff": 128, "dropout": 0.25, "pooling": "mean", "independent_init": True}, 2,
         {"lr": 0.0008, "class_weights": True}),
        ("tcn", {"channels": 48, "kernel": 5, "layers": 3, "dropout": 0.2, "residual": True, "norm": "layer"}, 2,
         {"lr": 0.001, "class_weights": True}),
    ]

    for name, mkw, av, tr_extra in specs:
        print(f"\n=== TRAINING ROOM-INVARIANT {name.upper()} ===", flush=True)
        cfg = {
            "classes": classes,
            "data": {"real_dir": str(of_root), "split": "predefined", "seed": 42, "cache_preprocess": False},
            "preprocess": copy.deepcopy(inv_pre),
            "augment": {
                "enabled": True, "flip_prob": 0.5, "crop_min": 0.85,
                "noise_std": 0.015, "joint_drop_prob": 0.08, "scale_range": [0.8, 1.25],
            },
            "model": {"name": name, name: mkw, "architecture_version": av},
            "train": {
                "epochs": 80, "batch_size": 64, "weight_decay": 0.0005, "grad_clip": 1.0,
                "device": "cpu", "optimizer": "adamw", "selection_metric": "fall_f1",
                "selection_tiebreak": "loss", "early_stopping_patience": 18, "log_every": 10,
                "decision_threshold": 0.5, **tr_extra,
            },
        }
        run_training(cfg, out_root / name, splits=combined_splits)

    prev_root = ROOT / "runs/urfd_plus_omnifall_20261202"
    summary = {"prev_rp": {}, "new_room_invariant": {}}

    print("\n=== COMPARISON: PREVIOUS RP vs NEW ROOM-INVARIANT (THR=0.5) ===", flush=True)
    for tag, root_d, pre_d, bucket in [
        ("PREV_RP", prev_root, old_pre, "prev_rp"),
        ("NEW_INV", out_root, inv_pre, "new_room_invariant"),
    ]:
        for name, cps in [
            ("lstm", [root_d / "lstm/best.pt"]),
            ("transformer", [root_d / "transformer/best.pt"]),
            ("tcn", [root_d / "tcn/best.pt"]),
            ("ensemble_3", [root_d / "lstm/best.pt", root_d / "transformer/best.pt", root_d / "tcn/best.pt"]),
        ]:
            m_of = eval_checkpoints(cps, of_test, pre_d, stress_new_room=False)
            m_st = eval_checkpoints(cps, of_test, pre_d, stress_new_room=True)
            m_ur = eval_checkpoints(cps, urfd_test, pre_d, stress_new_room=False)
            summary[bucket][name] = {"omnifall_test": m_of, "new_room_stress": m_st, "urfd_test": m_ur}
            print(f"  {tag} {name:11s} | OmniFall: {m_of} | NewRoomStress(16:9,0.65x,+140y): {m_st} | URFD: {m_ur}", flush=True)

    (out_root / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

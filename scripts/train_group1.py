"""Train Group 1 improved models:
  1) use_conf=True (visibility/confidence of BODY15 joints -> 45 dims)
  2) torso_ratio + torso_ratio_v (foreshortening features for along-axis falls -> 8 extra dims, total 53)
  3) class_weights='sqrt' + threshold calibration on the 295-clip OmniFall validation set
Evaluates cold on OmniFall test (378), New-Room Stress Test (16:9, 0.65x, +140y), and URFD test (126).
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
    tp = int(((yt == 1) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    return dict(P=round(p * 100, 2), R=round(r * 100, 2), F1=round(f1 * 100, 2),
                Acc=round(acc * 100, 2), TP=tp, FN=fn, FP=fp)


def get_probs(ckpt_paths: list[Path], samples, pre: dict, stress_new_room: bool = False):
    if not stress_new_room:
        ds = PoseSequenceDataset(samples, pre)
        loader = DataLoader(ds, batch_size=256)
        all_probs, y_true = [], None
        for cp in ckpt_paths:
            m, _ = load_checkpoint(cp, "cpu")
            yt, pr = predict(m, loader, torch.device("cpu"))
            y_true = yt
            all_probs.append(pr)
        return y_true, np.mean(all_probs, axis=0)

    xs, ys = [], []
    for s in samples:
        kpts, _ = load_clip(s.path)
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
    return np.array(ys), np.mean(all_probs, axis=0)


def calibrate_on_val(y_val, probs_val, min_recall: float = 0.85) -> tuple[float, dict]:
    best = None
    for thr in np.linspace(0.35, 0.75, 41):
        m = eval_probs(y_val, probs_val, float(thr))
        ok = m["R"] >= min_recall * 100.0
        key = (ok, m["F1"], m["P"], -abs(thr - 0.5))
        if best is None or key > best[0]:
            best = (key, round(float(thr), 3), m)
    return best[1], best[2]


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

    combined_splits = {"train": urfd_train + urfd_train + of_train, "val": of_val, "test": of_test}
    print(f"Group 1 train: {len(combined_splits['train'])} | val: {len(of_val)} | OmniFall test: {len(of_test)} | URFD test: {len(urfd_test)}", flush=True)

    g1_pre = {
        "seq_len": 100, "joints": "body15", "interpolate": False, "max_missing": 0.67,
        "norm_mode": "torso", "rp_size": [640, 480], "rp_scale": True, "use_conf": True,
        "extra": ["hip_dy", "hip_vy_norm", "neck_vy_norm", "aspect_iso", "torso_iso",
                  "torso_ratio", "torso_ratio_v"],
        "conf_thr": 0.3,
    }

    out_root = ROOT / "runs/group1_20261203"
    specs = [
        ("lstm", {"hidden": 64, "dropout": 0.25, "pooling": "meanmax", "layer_norm": True, "init_weights": True}, 2,
         {"lr": 0.001, "class_weights": "sqrt"}),
        ("transformer", {"d_model": 64, "nhead": 4, "num_layers": 2, "dim_ff": 128, "dropout": 0.25, "pooling": "mean", "independent_init": True}, 2,
         {"lr": 0.0008, "class_weights": "sqrt"}),
        ("tcn", {"channels": 48, "kernel": 5, "layers": 3, "dropout": 0.2, "residual": True, "norm": "layer"}, 2,
         {"lr": 0.001, "class_weights": "sqrt"}),
    ]

    for name, mkw, av, tr_extra in specs:
        print(f"\n=== TRAINING GROUP-1 {name.upper()} (53 dims, sqrt weights) ===", flush=True)
        cfg = {
            "classes": classes,
            "data": {"real_dir": str(of_root), "split": "predefined", "seed": 42, "cache_preprocess": False},
            "preprocess": copy.deepcopy(g1_pre),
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

    summary = {"models": {}}
    print("\n=== GROUP-1 EVALUATION (THR=0.5 AND VAL-CALIBRATED THR) ===", flush=True)
    for name, cps in [
        ("lstm", [out_root / "lstm/best.pt"]),
        ("transformer", [out_root / "transformer/best.pt"]),
        ("tcn", [out_root / "tcn/best.pt"]),
        ("ensemble_3", [out_root / "lstm/best.pt", out_root / "transformer/best.pt", out_root / "tcn/best.pt"]),
    ]:
        yv, pv = get_probs(cps, of_val, g1_pre, False)
        cal_thr, val_m = calibrate_on_val(yv, pv, min_recall=0.85)
        yo, po = get_probs(cps, of_test, g1_pre, False)
        ys, ps = get_probs(cps, of_test, g1_pre, True)
        yu, pu = get_probs(cps, urfd_test, g1_pre, False)

        rec = {
            "thr_0.5": {
                "omnifall_test": eval_probs(yo, po, 0.5),
                "new_room_stress": eval_probs(ys, ps, 0.5),
                "urfd_test": eval_probs(yu, pu, 0.5),
            },
            "val_calibrated": {
                "threshold": cal_thr,
                "val_metrics": val_m,
                "omnifall_test": eval_probs(yo, po, cal_thr),
                "new_room_stress": eval_probs(ys, ps, cal_thr),
                "urfd_test": eval_probs(yu, pu, cal_thr),
            },
        }
        summary["models"][name] = rec
        print(f"  {name:11s} [thr=0.50] | OmniFall: {rec['thr_0.5']['omnifall_test']} | Stress: {rec['thr_0.5']['new_room_stress']} | URFD: {rec['thr_0.5']['urfd_test']}", flush=True)
        print(f"  {name:11s} [thr={cal_thr:.2f}] | OmniFall: {rec['val_calibrated']['omnifall_test']} | Stress: {rec['val_calibrated']['new_room_stress']} | URFD: {rec['val_calibrated']['urfd_test']}", flush=True)

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

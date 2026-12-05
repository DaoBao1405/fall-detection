"""Train a fall classifier on extracted pose sequences.

    python -m falldet.train --out runs/lstm                       # configs/default.yaml: Lin et al. 2021
    python -m falldet.train --out runs/gru model.name=gru model.gru.hidden=256
    python -m falldet.train --out runs/lstm_minmax preprocess.norm_mode=minmax
    python -m falldet.train --config configs/juraev2022.yaml --out runs/transformer
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import load_config, save_config
from .dataset import (PoseSequenceDataset, samples_to_json, scan_pose_dir, split_samples,
                      subsample_per_class)
from .metrics import FALL_CLASSES, classification_metrics, format_metrics, predicted_labels
from .models import build_model, count_parameters, save_checkpoint
from .preprocess import PREPROCESS_DEFAULTS


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels, probs = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu())
        labels.append(y)
    return torch.cat(labels).numpy(), torch.cat(probs).numpy()


def run_training(cfg: dict, out_dir: str | Path, splits: dict | None = None) -> dict:
    """Train one model; ``splits`` ({"train", "val", "test"} sample lists) overrides the config's split."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = list(cfg["classes"])
    data, tr = cfg["data"], cfg["train"]
    pre = {**PREPROCESS_DEFAULTS, **cfg["preprocess"]}
    selection_metric = tr.get("selection_metric", "f1")
    if selection_metric not in ("f1", "accuracy", "balanced_accuracy", "fall_f1"):
        raise ValueError(f"Unsupported selection_metric {selection_metric!r}")
    patience = tr.get("early_stopping_patience")
    if patience is not None and (not isinstance(patience, int) or patience < 1):
        raise ValueError("early_stopping_patience must be a positive integer or null")
    fall_class = next((c for c in FALL_CLASSES if c in classes), None)
    if selection_metric in ("balanced_accuracy", "fall_f1") and fall_class is None:
        raise ValueError(f"{selection_metric} selection requires a fall class")
    optimizer_name = tr.get("optimizer", "adam")
    if optimizer_name not in ("adam", "adamw"):
        raise ValueError("optimizer must be adam or adamw")
    tiebreak = tr.get("selection_tiebreak")
    if tiebreak not in (None, "loss"):
        raise ValueError("selection_tiebreak must be null or loss")
    torch.manual_seed(data["seed"])

    real = Path(data["real_dir"])
    if splits is not None:
        splits = {k: list(v) for k, v in splits.items()}
    elif data.get("split", "random") == "predefined":  # <real_dir>/{train,val,test}/<class>/*.npz
        splits = {part: scan_pose_dir(real / part, classes) if (real / part).is_dir() else []
                  for part in ("train", "val", "test")}
    else:
        splits = split_samples(scan_pose_dir(real, classes), data["test_size"], data["val_size"], data["seed"],
                               data.get("group_split", True))
    if data.get("synthetic_dir") and "train" in splits:
        synth = Path(data["synthetic_dir"])
        synth = synth / "train" if (synth / "train").is_dir() else synth
        synthetic = subsample_per_class(scan_pose_dir(synth, classes),
                                        data.get("synthetic_per_class"), data["seed"])
        splits["train"] = (splits["train"] if data.get("real_train", True) else []) + synthetic
    with open(out_dir / "split.json", "w", encoding="utf-8") as f:
        json.dump({k: samples_to_json(v) for k, v in splits.items()}, f, indent=1)
    save_config(cfg, out_dir / "config.yaml")

    augment = cfg["augment"] if cfg["augment"].get("enabled") else None
    cache_preprocess = data.get("cache_preprocess", False)
    train_ds = PoseSequenceDataset(splits["train"], pre, augment=augment, seed=data["seed"],
                                   cache_preprocess=cache_preprocess)
    eval_sets = {k: PoseSequenceDataset(v, pre, cache_preprocess=cache_preprocess)
                 for k, v in splits.items() if k != "train" and v}
    batch_size = tr.get("batch_size") or len(train_ds)  # null = full batch, as in the paper
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    eval_loaders = {k: DataLoader(v, batch_size=256) for k, v in eval_sets.items()}
    counts = np.bincount([s.label for s in splits["train"]], minlength=len(classes))
    print("samples:", {k: len(v) for k, v in splits.items()}, "| train per class:",
          dict(zip(classes, counts.tolist())))

    device = resolve_device(tr["device"])
    name = cfg["model"]["name"]
    model_kwargs = dict(cfg["model"][name])
    in_dim = train_ds[0][0].shape[1]
    model = build_model(name, in_dim, len(classes), pre["seq_len"], **model_kwargs).to(device)
    print(f"model {name}: {count_parameters(model) / 1e6:.3f}M parameters, device {device}")

    weight = None
    cw = tr.get("class_weights")
    if cw:
        raw_w = counts.sum() / np.maximum(counts, 1) / len(classes)
        if cw == "sqrt":
            raw_w = np.sqrt(raw_w)
            raw_w = raw_w / raw_w.mean()
        weight = torch.tensor(raw_w, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weight.to(device) if weight is not None else None)
    optimizer_class = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])

    meta = {"model_name": name, "model_kwargs": model_kwargs, "in_dim": in_dim,
            "classes": classes, "preprocess": pre,
            "architecture_version": cfg["model"].get("architecture_version", 1)}
    if "decision_threshold" in tr:
        meta["decision_threshold"] = float(tr["decision_threshold"])
    select_on = "val" if "val" in eval_loaders else None
    if patience is not None and select_on is None:
        raise ValueError("Early stopping requires a non-empty validation split")
    best_score, best_epoch, stale_epochs, history = -1.0, 0, 0, []
    best_quality = (-float("inf"), -float("inf"))
    for epoch in range(1, tr["epochs"] + 1):
        model.train()
        t0, total_loss, correct, seen = time.time(), 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            if tr.get("grad_clip"):
                nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        record = {"epoch": epoch, "loss": total_loss / seen, "train_acc": correct / seen}
        if select_on:
            y_true, probs = predict(model, eval_loaders[select_on], device)
            m = classification_metrics(y_true, probs.argmax(1), classes)
            record.update(val_acc=m["accuracy"], val_f1=m["f1"])
            record["val_loss"] = float(-np.log(np.maximum(probs[np.arange(len(y_true)), y_true], 1e-8)).mean())
            if fall_class is not None:
                record["val_fall_f1"] = m["per_class"][fall_class]["f1"]
            if "sensitivity" in m:
                record["val_balanced_accuracy"] = (m["sensitivity"] + m["specificity"]) / 2
            score = (record["val_balanced_accuracy"] if selection_metric == "balanced_accuracy"
                     else record["val_fall_f1"] if selection_metric == "fall_f1" else m[selection_metric])
        else:
            score = epoch  # no validation split: keep the last epoch
        history.append(record)
        quality = (score, -record["val_loss"] if select_on and tiebreak == "loss" else 0.0)
        stale_epochs = 0 if score > best_score else stale_epochs + 1
        if quality > best_quality:
            best_score, best_epoch, best_quality = score, epoch, quality
            save_checkpoint(out_dir / "best.pt", model, meta)
        log_every = tr.get("log_every", 1)
        if epoch % log_every == 0 or epoch == tr["epochs"]:
            print(f"epoch {epoch:3d}  loss {record['loss']:.4f}  train_acc {record['train_acc']:.3f}"
                  + (f"  val_acc {record['val_acc']:.3f}  val_f1 {record['val_f1']:.3f}" if select_on else "")
                  + (f"  val_ba {record['val_balanced_accuracy']:.3f}" if "val_balanced_accuracy" in record else "")
                  + (f"  fall_f1 {record['val_fall_f1']:.3f}" if selection_metric == "fall_f1" and select_on else "")
                  + f"  ({time.time() - t0:.1f}s)", flush=True)
        if patience is not None and stale_epochs >= patience:
            print(f"early stop at epoch {epoch}; best epoch {best_epoch}, "
                  f"val {selection_metric} {best_score:.4f}", flush=True)
            break
    save_checkpoint(out_dir / "last.pt", model, meta)

    results = {"history": history, "selection": {
        "metric": selection_metric if select_on else "epoch", "best_epoch": best_epoch,
        "best_score": best_score, "epochs_completed": len(history)}}
    if "test" in eval_loaders:
        model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device,
                                         weights_only=True)["state_dict"])
        y_true, probs = predict(model, eval_loaders["test"], device)
        results["test"] = classification_metrics(y_true, predicted_labels(probs, classes,
                                                   meta.get("decision_threshold")), classes)
        print("\nTEST (best checkpoint)\n" + format_metrics(results["test"], classes))
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", required=True, help="run directory for checkpoints and metrics")
    ap.add_argument("overrides", nargs="*", help="config overrides, e.g. train.epochs=50")
    args = ap.parse_args()
    run_training(load_config(args.config, args.overrides), args.out)


if __name__ == "__main__":
    main()

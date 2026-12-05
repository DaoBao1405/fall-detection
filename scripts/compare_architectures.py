"""Paired grouped outer CV: current model, architecture-only change, tuned v2.

    python -u scripts/compare_architectures.py
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from falldet.config import load_config, save_config
from falldet.cv import folds_of
from falldet.dataset import PoseSequenceDataset, _holdout, samples_to_json, scan_pose_dir, split_samples
from falldet.metrics import classification_metrics, predicted_labels
from falldet.models import count_parameters, load_checkpoint
from falldet.train import predict, run_training

NAMES = ("rnn", "lstm", "gru", "stacked_lstm", "transformer", "tcn")
ARMS = ("baseline_raw", "architecture_raw", "selected_raw", "baseline_calibrated", "selected_calibrated")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def metrics(y, probs, threshold=None) -> dict:
    result = classification_metrics(y, predicted_labels(probs, ["fall", "no_fall"], threshold), ["fall", "no_fall"])
    result["balanced_accuracy"] = (result["sensitivity"] + result["specificity"]) / 2
    return result


def calibrate_threshold(y, probs, minimum_recall=0.9) -> dict:
    """Optimize fall F1 using validation only, with a recall floor if feasible."""
    y, probs = np.asarray(y), np.asarray(probs)
    if len(np.unique(y)) != 2 or not np.isfinite(probs).all():
        raise ValueError("Calibration requires finite predictions and both classes")
    scores, positive = probs[:, 0], y == 0
    thresholds = np.unique(np.r_[0.0, 0.5, np.linspace(0.05, 0.95, 19), scores])
    predicted = scores[:, None] >= thresholds[None, :]
    tp = (predicted & positive[:, None]).sum(0)
    fp = (predicted & ~positive[:, None]).sum(0)
    fn = positive.sum() - tp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positive.sum()
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    eligible = np.flatnonzero(recall >= minimum_recall)
    met = len(eligible) > 0
    if not met:
        eligible = np.arange(len(thresholds))
    index = max(eligible, key=lambda i: (f1[i], precision[i], thresholds[i]))
    threshold = float(thresholds[index])
    loss = float(-np.log(np.maximum(probs[np.arange(len(y)), y], 1e-8)).mean())
    return dict(threshold=threshold, constraint_met=met, loss=loss,
                raw=metrics(y, probs), calibrated=metrics(y, probs, threshold))


def configurations(name: str, epochs: int, patience: int) -> dict:
    base = load_config(PROJECT / "configs/optimized" / f"{name}.yaml")
    base["data"].update(cache_preprocess=True, group_split=True)
    base["train"].update(epochs=epochs, early_stopping_patience=patience, selection_metric="fall_f1",
                         selection_tiebreak="loss", optimizer="adam", log_every=20, device="cpu")
    architecture = copy.deepcopy(base)
    architecture["model"]["architecture_version"] = 2
    kw = architecture["model"][name]
    if name in ("rnn", "lstm", "gru"):
        kw.update(pooling={"rnn": "last_meanmax", "lstm": "meanmax", "gru": "attention"}[name],
                  layer_norm=True, init_weights=True)
    elif name == "stacked_lstm":
        kw.update(residual=True, layer_norm=True, pooling="meanmax", init_weights=True)
    elif name == "transformer":
        kw.update(pooling="mean", independent_init=True)
    else:
        kw.update(residual=True, norm="layer")
    tuned = copy.deepcopy(architecture)
    tuned["train"].update(optimizer="adamw", lr=0.0003, weight_decay=0.001)
    kw = tuned["model"][name]
    if name == "rnn":
        kw.update(hidden=128, dropout=0.2)
    elif name == "lstm":
        kw.update(hidden=64, layers=2, dropout=0.2)
    elif name == "gru":
        kw.update(hidden=64, bidirectional=True, dropout=0.2)
    elif name == "stacked_lstm":
        kw.update(hidden=[64, 64], dense=[32], dropout=0.2)
    elif name == "transformer":
        kw.update(d_model=64, nhead=4, dim_ff=128)
    else:
        kw.update(channels=32, layers=4, dropout=0.2)
        tuned["train"]["lr"] = 0.001
    return {"baseline": base, "architecture": architecture, "tuned": tuned}


def predictions(checkpoint: Path, samples) -> tuple[np.ndarray, np.ndarray, dict, int]:
    model, meta = load_checkpoint(checkpoint)
    loader = DataLoader(PoseSequenceDataset(samples, meta["preprocess"], cache_preprocess=True), batch_size=64)
    y, probs = predict(model, loader, torch.device("cpu"))
    if not np.isfinite(probs).all():
        raise ValueError(f"Invalid probabilities: {checkpoint}")
    return y, probs, meta, count_parameters(model)


def rank(candidate: dict) -> tuple:
    return (candidate["validation"]["calibrated"]["per_class"]["fall"]["f1"],
            -candidate["validation"]["loss"], -candidate["parameters"])


def train_trial(cfg: dict, dest: Path, train, val, minimum_recall: float) -> dict:
    cache = dest / "candidate.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    result = run_training(cfg, dest, {"train": train, "val": val, "test": []})
    if not all(np.isfinite(h["loss"]) for h in result["history"]):
        raise RuntimeError(f"Non-finite training loss: {dest}")
    y, probs, _, count = predictions(dest / "best.pt", val)
    calibration = calibrate_threshold(y, probs, minimum_recall)
    np.savez_compressed(dest / "validation_predictions.npz", y=y, probs=probs)
    record = dict(parameters=count, selection=result["selection"], validation=calibration)
    write_json(cache, record)
    return record


def fold_summary(out: Path, folds: int) -> dict:
    result = {}
    for name in NAMES:
        records = sorted((out / "folds").glob(f"*/{name}/evaluation.json"))
        if not records:
            continue
        all_records = [json.loads(p.read_text(encoding="utf-8")) for p in records]
        pooled = {}
        for arm in ARMS:
            arrays = [np.load(p.parent / "test_predictions.npz") for p in records]
            y = np.concatenate([a["y"] for a in arrays])
            pred = np.concatenate([a[arm] for a in arrays])
            m = classification_metrics(y, pred, ["fall", "no_fall"])
            m["balanced_accuracy"] = (m["sensitivity"] + m["specificity"]) / 2
            pooled[arm] = m
            for a in arrays:
                a.close()
        result[name] = dict(completed_folds=len(records), total_folds=folds, pooled=pooled,
            folds=all_records, fall_f1_sd={arm: float(np.std([r[arm]["per_class"]["fall"]["f1"]
                for r in all_records], ddof=1)) if len(records) > 1 else 0.0 for arm in ARMS})
    return result


def make_report(out: Path, manifest: dict, summary: dict, final: dict, target: Path) -> None:
    completed = sum(v["completed_folds"] for v in summary.values())
    lines = ["# So sánh kiến trúc hiện tại và kiến trúc V2 sau huấn luyện lại", "",
        f"Ngày bắt đầu: {manifest['date']}. Hoàn tất {completed}/{6*manifest['folds']} cặp model/fold; "
        f"checkpoint cuối {len(final)}/6.", "",
        "## Giao thức so sánh", "",
        "- Cùng 610 cửa sổ URFD camera 0 (66 fall, 544 no_fall), input 100 × 36; "
        "pose YOLO11n và đặc trưng giữ nguyên so với đợt trước.",
        f"- {manifest['folds']} outer folds StratifiedGroupKFold theo video, seed {manifest['seed']}. "
        "Mỗi cửa sổ làm test một lần. Trong từng outer-train, giữ lại khoảng 20% theo group làm validation.",
        "- Baseline là kiến trúc/cấu hình đã chọn ở đợt trước trong configs/optimized, được train lại từ đầu "
        "với cùng split và tiêu chí checkpoint với V2. Không tái sử dụng trọng số cũ để so sánh.",
        "- Mỗi model/fold train 3 nhánh: baseline; chỉ đổi kiến trúc (architecture); "
        "kiến trúc + một cấu hình tham số/AdamW khác (tuned). Tổng 90 lượt nếu chạy 5 folds, cộng 6 lượt tạo checkpoint cuối.",
        f"- Tối đa {manifest['epochs']} epoch/lượt; patience {manifest['patience']} tính theo F1 fall. "
        "Khi F1 bằng nhau, lưu checkpoint có validation cross-entropy không trọng số thấp hơn; "
        "việc giảm loss khi F1 không đổi không kéo dài patience.",
        "- V2 được chọn giữa architecture/tuned bằng F1 fall sau hiệu chỉnh ngưỡng trên validation, "
        "hòa thì loss thấp hơn rồi ít tham số hơn. Lựa chọn được lưu trước khi chạy outer-test.",
        f"- Ngưỡng chỉ tìm trên validation: tối đa F1 fall trong các ngưỡng có recall ≥ {manifest['minimum_recall']:.0%}. "
        "Baseline được hiệu chỉnh bằng cùng quy tắc. Recall trên test không được bảo đảm đạt mức validation.",
        "- Giữ nguyên bảng ngưỡng 0.5 để tách hiệu ứng kiến trúc/tham số khỏi hiệu ứng hiệu chỉnh ngưỡng.",
        "- P/R/F1 dưới đây là riêng lớp fall, không phải weighted average; đơn vị %; cộng gộp dự đoán outer-test.", "",
        "## So sánh trực tiếp tại ngưỡng 0.5", "",
        "| Model | Folds | Baseline P / R / F1 | Chỉ đổi kiến trúc P / R / F1 | V2 được chọn P / R / F1 | Δ F1 V2 (điểm %) |",
        "|---|---:|---:|---:|---:|---:|"]
    def triple(m):
        c = m["per_class"]["fall"]
        return " / ".join(f"{c[k]*100:.2f}" for k in ("precision", "recall", "f1"))
    for name, r in summary.items():
        p = r["pooled"]
        delta = 100 * (p["selected_raw"]["per_class"]["fall"]["f1"] - p["baseline_raw"]["per_class"]["fall"]["f1"])
        lines.append(f"| {name} | {r['completed_folds']} | {triple(p['baseline_raw'])} | "
                     f"{triple(p['architecture_raw'])} | {triple(p['selected_raw'])} | {delta:+.2f} |")
    lines += ["", "## Sau hiệu chỉnh ngưỡng bằng validation", "",
        "| Model | Baseline P / R / F1 | V2 P / R / F1 | Δ F1 (điểm %) | V2 bỏ sót / báo nhầm |",
        "|---|---:|---:|---:|---:|"]
    for name, r in summary.items():
        p = r["pooled"]
        delta = 100 * (p["selected_calibrated"]["per_class"]["fall"]["f1"] - p["baseline_calibrated"]["per_class"]["fall"]["f1"])
        cm = p["selected_calibrated"]["confusion_matrix"]
        lines.append(f"| {name} | {triple(p['baseline_calibrated'])} | {triple(p['selected_calibrated'])} | "
                     f"{delta:+.2f} | {cm[0][1]} / {cm[1][0]} |")
    lines += ["", "Δ dương là tăng, âm là giảm. Không loại những kết quả V2 kém hơn baseline. "
        "Các ô của một model chỉ dùng các fold đã hoàn tất của chính model đó; đợi đủ 5 folds mới kết luận.", "",
        "## Chỉ số weighted sau hiệu chỉnh ngưỡng", "",
        "Trung bình theo số mẫu của hai lớp; không thay thế P/R/F1 riêng lớp fall ở trên.", "",
        "| Model | Baseline precision / recall / F1 | V2 precision / recall / F1 |",
        "|---|---:|---:|"]
    for name, r in summary.items():
        def weighted(m):
            return " / ".join(f"{m[key]*100:.2f}" for key in ("precision", "recall", "f1"))
        p = r["pooled"]
        lines.append(f"| {name} | {weighted(p['baseline_calibrated'])} | {weighted(p['selected_calibrated'])} |")
    lines += ["",
        "## Các thay đổi kiến trúc", "",
        "| Model | Architecture | Tuned bổ sung |", "|---|---|---|",
        "| RNN | Last + mean + max pooling, LayerNorm, khởi tạo recurrent orthogonal | Hidden 128, dropout 0.2, AdamW |",
        "| LSTM | Mean/max pooling, LayerNorm, khởi tạo cổng quên bias=1 | Hai tầng 64, AdamW |",
        "| GRU | Attention theo thời gian, LayerNorm, khởi tạo recurrent orthogonal | BiGRU-64, dropout 0.2, AdamW |",
        "| Stacked LSTM | Residual có projection, LayerNorm, mean/max pooling | [64,64], dense [32], AdamW |",
        "| Transformer | Mean pooling, khởi tạo riêng các encoder layers | d_model=64, 4 heads, FF=128, AdamW |",
        "| TCN | Residual hai convolution/block, LayerNorm theo kênh, 3 block | 4 block dilation 1/2/4/8, AdamW |", "",
        "TCN tuned kernel=5 có receptive field 121 khung; baseline 3 convolution có receptive field 29 khung. "
        "Đây là phạm vi của đặc trưng cục bộ, cả hai mạng đều pooling trên toàn cửa sổ. "
        "Có tùy chọn causal với LayerNorm theo từng khung, nhưng đợt này dùng phân loại toàn cửa sổ, causal=false.", "",
        "## Cấu hình và checkpoint cuối", "",
        "Chọn architecture/tuned theo validation trung bình qua 5 folds, không theo outer-test. "
        "Sau đó train lại với một split train/validation theo video trên 610 cửa sổ, seed 31415; "
        "hiệu chỉnh ngưỡng từ validation của chính checkpoint đó. Checkpoint cuối không có test độc lập; "
        "các chỉ số so sánh ở trên thuộc outer CV, không phải điểm số đo lại của checkpoint cuối.", "",
        "| Model | Nhánh | Kiến trúc | LR / optimizer / WD | Tham số | Epoch tốt nhất | Ngưỡng |",
        "|---|---|---|---|---:|---:|---:|"]
    for name, r in final.items():
        cfg = r["config"]
        lines.append(f"| {name} | {r['variant']} | `{json.dumps(cfg['model'][name])}` | "
                     f"{cfg['train']['lr']} / {cfg['train']['optimizer']} / {cfg['train']['weight_decay']} | "
                     f"{r['parameters']:,} | {r['selection']['best_epoch']} | {r['validation']['threshold']:.4f} |")
    lines += ["", "Các cấu hình đầy đủ lưu tại `configs/architecture_v2/`; checkpoint cuối tại "
              f"`{out.as_posix()}/final/<model>/best.pt`. Khi evaluate, metadata decision_threshold được dùng tự động. "
              "Đánh giá ngoài cần --pose-dir vì checkpoint cuối không có tập test riêng.", "",
              "```powershell", ".\\.venv\\Scripts\\python.exe -u scripts/compare_architectures.py",
              f".\\.venv\\Scripts\\python.exe -m falldet.evaluate --run {out.as_posix()}/folds/f0/tcn/selected",
              "```", "", "## Kiểm chứng và giới hạn", "",
              "- Manifest chứa hashes mã/dữ liệu, phiên bản thư viện, cấu hình và toàn bộ split. Resume chỉ khi manifest khớp.",
              "- Mỗi trial training có test=[]; outer-test chỉ dùng sau khi ghi lựa chọn và ngưỡng validation.",
              "- Checkpoint cũ đã được kiểm tra cho logits giống từng giá trị sau cập nhật models.py.",
              "- Chỉ có một bộ dữ liệu dàn dựng, 70 chuỗi video; cửa sổ chồng nhau không phải 610 sự kiện độc lập. "
              "Không chia theo người do thiếu ID người trong pipeline URFD này.",
              "- Dữ liệu này đã được xem ở các đợt nghiên cứu trước. CV là đối chiếu thực nghiệm nội bộ; "
              "cần một bộ ngoài độc lập để xác nhận khả năng tổng quát hóa.",
              "- Không khẳng định mọi thay đổi kiến trúc sẽ tăng chỉ số; so sánh architecture tách khỏi tuned nhưng "
              "architecture vẫn gồm một nhóm thay đổi (pooling, normalization, initialization...).", "",
              f"Kết quả máy đọc: `{out.as_posix()}/summary.json`; dự đoán từng mẫu, lựa chọn và checkpoint theo fold "
              "trong `folds/`; tất cả lịch sử train và validation trong `trials/`.", ""]
    verification = out / "verification.json"
    if verification.exists():
        checks = json.loads(verification.read_text(encoding="utf-8"))
        lines += ["## Kiểm tra sau huấn luyện", "", *[f"- {value}" for value in checks.values()], ""]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pose-dir", type=Path, default=Path("data/poses/urfd_all_s10"))
    ap.add_argument("--out", type=Path, default=Path("runs/architecture_v2_20261119"))
    ap.add_argument("--report", type=Path, default=Path("docs/SO_SANH_KIEN_TRUC_V2.md"))
    ap.add_argument("--config-dir", type=Path, default=Path("configs/architecture_v2"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--minimum-recall", type=float, default=0.9)
    args = ap.parse_args()
    if args.folds < 2 or min(args.epochs, args.patience, args.threads) < 1 or not 0 <= args.minimum_recall <= 1:
        ap.error("Invalid CV/training settings")
    torch.set_num_threads(args.threads)
    samples = scan_pose_dir(args.pose_dir, ["fall", "no_fall"])
    plans = {n: configurations(n, args.epochs, args.patience) for n in NAMES}
    for variants in plans.values():
        for cfg in variants.values():
            cfg["data"]["real_dir"] = args.pose_dir.as_posix()
    split_plan = []
    for k, (keep, test) in enumerate(folds_of(samples, args.folds, args.seed, True)):
        train, val = _holdout([samples[i] for i in keep], 0.2, args.seed + k)
        parts = dict(train=train, val=val, test=[samples[i] for i in test])
        group_sets = [{s.group for s in items} for items in parts.values()]
        if any(a & b for i, a in enumerate(group_sets) for b in group_sets[i+1:]):
            raise ValueError("Group leakage")
        if any(len({s.label for s in items}) != 2 for items in parts.values()):
            raise ValueError("Each split must contain both classes")
        split_plan.append(parts)
    digest = hashlib.sha256()
    for s in samples:
        digest.update(s.path.encode())
        digest.update(Path(s.path).read_bytes())
    code = [Path(__file__).resolve(), *list((PROJECT / "falldet").glob("*.py"))]
    manifest = dict(date=datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
        pose_dir=args.pose_dir.resolve().as_posix(), data_sha256=digest.hexdigest(), folds=args.folds,
        epochs=args.epochs, patience=args.patience, seed=args.seed, threads=args.threads,
        minimum_recall=args.minimum_recall, torch=str(torch.__version__), numpy=np.__version__, sklearn=sklearn.__version__,
        config_dir=args.config_dir.resolve().as_posix(), plans=plans,
        splits=[{k: samples_to_json(v) for k, v in p.items()} for p in split_plan],
        code_sha256={str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code})
    out = args.out
    saved = out / "manifest.json"
    if saved.exists():
        old = json.loads(saved.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "date"} != {k: v for k, v in manifest.items() if k != "date"}:
            raise ValueError("Manifest changed. Use a new --out directory.")
        manifest = old
    else:
        write_json(saved, manifest)
    final = json.loads((out / "final_summary.json").read_text(encoding="utf-8")) if (out / "final_summary.json").exists() else {}
    summary = fold_summary(out, args.folds)
    make_report(out, manifest, summary, final, args.report)
    for k, parts in enumerate(split_plan):
        for name in NAMES:
            dest = out / "folds" / f"f{k}" / name
            if (dest / "evaluation.json").exists():
                print(f"CACHED fold {k} {name}", flush=True)
                continue
            candidates = {}
            for variant, template in plans[name].items():
                cfg = copy.deepcopy(template)
                cfg["data"]["seed"] = args.seed + k
                trial = out / "trials" / f"f{k}" / name / variant
                print(f"TRAIN fold {k+1}/{args.folds} {name} {variant}", flush=True)
                candidates[variant] = train_trial(cfg, trial, parts["train"], parts["val"], args.minimum_recall)
            selected = max(("architecture", "tuned"), key=lambda v: rank(candidates[v]))
            decision = dict(selected=selected, candidates=candidates)
            write_json(dest / "selection.json", decision)  # before any outer-test prediction
            arrays, evaluations = {}, {}
            for variant in ("baseline", "architecture", "tuned"):
                checkpoint = out / "trials" / f"f{k}" / name / variant / "best.pt"
                y, probs, _, _ = predictions(checkpoint, parts["test"])
                arrays[variant] = probs
            pred = {"baseline_raw": arrays["baseline"].argmax(1),
                    "architecture_raw": arrays["architecture"].argmax(1),
                    "selected_raw": arrays[selected].argmax(1),
                    "baseline_calibrated": predicted_labels(arrays["baseline"], ["fall", "no_fall"], candidates["baseline"]["validation"]["threshold"]),
                    "selected_calibrated": predicted_labels(arrays[selected], ["fall", "no_fall"], candidates[selected]["validation"]["threshold"])}
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest / "test_predictions.npz", y=y, paths=np.array([s.path for s in parts["test"]]),
                                baseline_probs=arrays["baseline"], architecture_probs=arrays["architecture"], selected_probs=arrays[selected], **pred)
            for arm in ARMS:
                evaluations[arm] = classification_metrics(y, pred[arm], ["fall", "no_fall"])
            for label, variant in (("selected", selected), ("baseline", "baseline")):
                export = dest / label
                export.mkdir(exist_ok=True)
                source = out / "trials" / f"f{k}" / name / variant
                checkpoint = torch.load(source / "best.pt", map_location="cpu", weights_only=True)
                checkpoint["decision_threshold"] = candidates[variant]["validation"]["threshold"]
                torch.save(checkpoint, export / "best.pt")
                shutil.copy2(source / "config.yaml", export / "config.yaml")
                write_json(export / "split.json", {part: samples_to_json(v) for part, v in parts.items()})
                write_json(export / "metrics.json", {"test": evaluations[f"{label}_calibrated"]})
            write_json(dest / "evaluation.json", dict(fold=k, selected=selected, **evaluations))
            summary = fold_summary(out, args.folds)
            write_json(out / "summary.json", summary)
            make_report(out, manifest, summary, final, args.report)
            print(f"DONE fold {k+1} {name}; selected={selected}; fall F1 baseline "
                  f"{evaluations['baseline_calibrated']['per_class']['fall']['f1']:.4f} -> "
                  f"{evaluations['selected_calibrated']['per_class']['fall']['f1']:.4f}", flush=True)
    for name in NAMES:
        if name in final:
            continue
        scores = {}
        for variant in ("architecture", "tuned"):
            records = [json.loads((out / "trials" / f"f{k}" / name / variant / "candidate.json").read_text(encoding="utf-8")) for k in range(args.folds)]
            scores[variant] = (float(np.mean([rank(r)[0] for r in records])),
                               float(np.mean([rank(r)[1] for r in records])), -records[0]["parameters"])
        selected = max(scores, key=scores.get)
        cfg = copy.deepcopy(plans[name][selected])
        cfg["data"].update(seed=31415, test_size=0.0, val_size=0.2)
        parts = split_samples(samples, 0.0, 0.2, 31415, True)
        dest = out / "final" / name
        print(f"FINAL {name} {selected}", flush=True)
        record = train_trial(cfg, dest, parts["train"], parts["val"], args.minimum_recall)
        checkpoint = torch.load(dest / "best.pt", map_location="cpu", weights_only=True)
        checkpoint["decision_threshold"] = record["validation"]["threshold"]
        torch.save(checkpoint, dest / "best.pt")
        cfg["train"]["decision_threshold"] = record["validation"]["threshold"]
        save_config(cfg, dest / "config.yaml")
        args.config_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, args.config_dir / f"{name}.yaml")
        final[name] = dict(variant=selected, config=cfg, **record)
        write_json(out / "final_summary.json", final)
        make_report(out, manifest, summary, final, args.report)
    print("COMPLETE: paired CV and six final checkpoints", flush=True)


if __name__ == "__main__":
    main()

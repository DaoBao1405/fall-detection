"""Tune six classifiers on a fixed group split; test only the selected candidate.

    python scripts/optimize_models.py --pose-dir data/poses/urfd_all_s10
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
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from falldet.config import load_config, save_config
from falldet.dataset import PoseSequenceDataset, samples_to_json, scan_pose_dir, split_samples
from falldet.metrics import classification_metrics
from falldet.models import build_model, count_parameters, load_checkpoint
from falldet.preprocess import feature_dim
from falldet.train import predict, resolve_device, run_training

# Each tuple is (architecture parameters, learning rate). These are candidates,
# not assumed winners. The report records every candidate, including failures.
CANDIDATES = {
    "rnn": [({"hidden": 64, "dropout": 0.1}, 0.001),
            ({"hidden": 128, "dropout": 0.1}, 0.001),
            ({"hidden": 64, "dropout": 0.1}, 0.0003)],
    "lstm": [({"hidden": 64, "dropout": 0.2}, 0.001),
             ({"hidden": 128, "dropout": 0.2}, 0.001),
             ({"hidden": 256, "dropout": 0.2}, 0.0003)],
    "gru": [({"hidden": 64, "dropout": 0.1}, 0.001),
            ({"hidden": 128, "dropout": 0.1}, 0.001),
            ({"hidden": 128, "dropout": 0.1}, 0.0003)],
    "stacked_lstm": [({"hidden": [32, 64, 32], "dense": [64, 32], "dropout": 0.2}, 0.001),
                     ({"hidden": [32, 64], "dense": [32], "dropout": 0.2}, 0.001),
                     ({"hidden": [32, 64, 32], "dense": [128, 64, 32, 16], "dropout": 0.3}, 0.001)],
    "transformer": [({"d_model": 64, "nhead": 4, "num_layers": 2, "dim_ff": 128, "dropout": 0.2}, 0.0003),
                    ({"d_model": 32, "nhead": 2, "num_layers": 2, "dim_ff": 64, "dropout": 0.2}, 0.001),
                    ({"d_model": 64, "nhead": 1, "num_layers": 4, "dim_ff": 256, "dropout": 0.3}, 0.001)],
    "tcn": [({"channels": 32, "kernel": 5, "layers": 4, "dropout": 0.2}, 0.001),
            ({"channels": 64, "kernel": 5, "layers": 3, "dropout": 0.2}, 0.001),
            ({"channels": 32, "kernel": 5, "layers": 3, "dropout": 0.1}, 0.0003)],
}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def evaluate(model, samples, pre, classes, device) -> dict:
    loader = DataLoader(PoseSequenceDataset(samples, pre), batch_size=64)
    true, probs = predict(model, loader, device)
    if not np.isfinite(probs).all():
        raise RuntimeError("Non-finite inference probabilities")
    result = classification_metrics(true, probs.argmax(1), classes)
    result["balanced_accuracy"] = (result["sensitivity"] + result["specificity"]) / 2
    return result


def report(out: Path, manifest: dict, results: dict, path: Path) -> None:
    lines = ["# Thông số các mô hình sau huấn luyện và tìm kiếm tham số", "",
             f"Ngày: {manifest['date']}. Trạng thái: {len(results)}/6 mô hình hoàn tất.", "",
             "## Phạm vi tối ưu", "",
             "Đã huấn luyện lại trên dữ liệu thật URFD camera 0. Mỗi mô hình thử 3 cấu hình; "
             "cấu hình được chọn có balanced accuracy validation cao nhất, hòa thì ưu tiên weighted F1 "
             "rồi số tham số ít hơn. Đây là kết quả tốt nhất trong phạm vi tìm kiếm này, không phải tối ưu toàn cục.", "",
             "Train, validation và test được cố định theo group nguồn video trước khi tìm kiếm. "
             "Mỗi trial chỉ đọc train/validation. Test chỉ dùng sau khi đã chốt cấu hình của mô hình đó; "
             "không chọn lại tham số từ kết quả test.", "",
             f"- Thư mục pose: `{manifest['pose_dir']}`.",
             f"- Số mẫu: `{manifest['counts']}`; seed: `{manifest['seed']}`.",
             f"- Số group: `{manifest['groups']}`; giao group giữa các tập bằng 0.",
             "- Nhãn: `fall=0`, `no_fall=1`; giữ mọi cửa sổ, không undersample lớp không ngã.",
             "- Cửa sổ 100 khung nguồn, stride 10, nhãn `down` (đang ngã hoặc nằm sau ngã).",
             f"- Ngân sách mỗi trial: tối đa {manifest['epochs']} epoch; dừng sớm sau "
             f"{manifest['patience']} epoch không tăng balanced accuracy validation.",
             f"- Thiết bị: `{manifest['device']}`; PyTorch `{manifest['torch']}`; CPU threads `{manifest['threads']}`.",
             "- Không fine-tune bộ ước lượng pose.",
             f"- Metadata trích pose: `{json.dumps(manifest['pose_extraction'], ensure_ascii=False)}`.", "",
             "## Tham số chung", "",
             "| Tham số | Giá trị |", "|---|---|",
             "| Input | 100 × 36; BODY15 × (x,y) + 6 đặc trưng |",
             "| Đặc trưng thêm | hip_y, hip_vy, neck_vy, aspect, torso (sin/cos) |",
             "| Chuẩn hóa | RP, rp_size=[640,480], rp_scale=true |",
             "| Confidence / nội suy | conf_thr=0.3; use_conf=false; interpolate=false |",
             "| Augmentation train | noise_std=0.005; flip_prob=0; crop_min=1.0 |",
             "| Optimizer / loss | Adam / CrossEntropyLoss có trọng số lớp tính từ train |",
             "| Batch / weight decay / gradient clip | 64 / 0.0001 / 1.0 |",
             "| Cache tiền xử lý | data.cache_preprocess=true; chỉ cache phần xác định, nhiễu được sinh mới mỗi lượt lấy mẫu |",
             "| Chia tập | test_size=0.2; val_size=0.2 của phần còn lại; group_split=true |",
             "| Tỷ lệ xấp xỉ | 64% train, 16% validation, 20% test; xem số mẫu thực tế ở trên |", "",
             "Chuẩn hóa, bộ khớp và augmentation giống nhau cho mọi mô hình. Với RNN/LSTM/GRU "
             "dùng layers=1, bidirectional=false. Dropout được đặt sau trạng thái cuối và trước Linear theo lớp RecurrentClassifier "
             "của dự án; không phải recurrent dropout giữa các bước thời gian.", "",
             "## Cấu hình đã chọn", "",
             "| Model | Kiến trúc | LR | Tham số học | Epoch tốt nhất / đã chạy | Validation BA | Test BA | Test sens | Test spec | Test acc |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, value in results.items():
        v, t, s = value["validation"], value["test"], value["selection"]
        arch = json.dumps(value["model_kwargs"], ensure_ascii=False)
        lines.append(f"| {name} | `{arch}` | {value['lr']} | {value['parameters']:,} | "
                     f"{s['best_epoch']} / {s['epochs_completed']} | {v['balanced_accuracy']*100:.2f}% | "
                     f"{t['balanced_accuracy']*100:.2f}% | {t['sensitivity']*100:.2f}% | "
                     f"{t['specificity']*100:.2f}% | {t['accuracy']*100:.2f}% |")
    lines += ["", "Epoch là epoch của checkpoint tốt nhất, không phải mọi mô hình đều chạy hết ngân sách. "
              "Checkpoint dùng để test giữ nguyên trọng số đã chọn bằng validation, chưa refit trên train+validation.", "",
              "## Kích thước mạng trước và sau", "",
              "Đếm lại kiến trúc tham chiếu trong configs/default.yaml với cùng input 100 × 36 và hai lớp. "
              "Đây là so sánh số tham số, không phải kết quả accuracy trước/sau huấn luyện.", "",
              "| Model | Tham số tham chiếu | Tham số được chọn | Giảm |", "|---|---:|---:|---:|"]
    for name, value in results.items():
        baseline = value["reference_parameters"]
        lines.append(f"| {name} | {baseline:,} | {value['parameters']:,} | "
                     f"{100*(1-value['parameters']/baseline):.1f}% |")
    lines += ["",
              "## Toàn bộ cấu hình đã thử", "",
              "| Model | Trial | Kiến trúc | LR | Validation BA | Validation F1 | Epoch tốt nhất | Tham số |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for name in CANDIDATES:
        for file in sorted((out / "search" / name).glob("*/candidate.json")):
            c = json.loads(file.read_text(encoding="utf-8"))
            lines.append(f"| {name} | {file.parent.name} | `{json.dumps(c['model_kwargs'])}` | "
                         f"{c['lr']} | {c['validation']['balanced_accuracy']*100:.2f}% | "
                         f"{c['validation']['f1']*100:.2f}% | {c['selection']['best_epoch']} | {c['parameters']:,} |")
    lines += ["", "## Cách sử dụng", "", "Chạy từ thư mục gốc dự án trong PowerShell:", "", "```powershell",
              r".\.venv\Scripts\python.exe -u scripts/optimize_models.py --pose-dir data/poses/urfd_all_s10",
              "```", "", "Lệnh trên tự dùng lại trial hoàn tất nếu manifest và cấu hình trùng khớp. "
              "Muốn thí nghiệm độc lập, chỉ định thư mục `--out` mới. Đổi dữ liệu cần chạy một đợt tìm kiếm mới.", ""]
    for name in results:
        config_path = Path(manifest["config_dir"]) / f"{name}.yaml"
        lines += [f"### {name}", "", f"Cấu hình: `{config_path.as_posix()}`. "
                  f"Checkpoint và metrics: `{(out / 'final' / name).as_posix()}`.", "", "```powershell",
                  f".\\.venv\\Scripts\\python.exe -m falldet.evaluate --run \"{(out / 'final' / name).as_posix()}\"",
                  f".\\.venv\\Scripts\\python.exe -m falldet.train --config \"{config_path.as_posix()}\" --out runs/retrain_{name}",
                  "```", ""]
    lines += ["## Giới hạn và cách diễn giải", "",
              "- Một split theo video, một seed; kết quả test còn dao động do số video ngã ít. "
              "Cần nested cross-validation hoặc một tập ngoài độc lập để đánh giá vững hơn.",
              "- Không so trực tiếp kết quả này với checkpoint cũ 95.05% trên 424 cửa sổ hai camera chia theo cửa sổ. "
              "Dữ liệu, pose và giao thức chia khác nhau.",
              "- Các số trong BAO_CAO.md là lịch sử, không được tái sử dụng làm số đo của đợt này.",
              "- Không khẳng định từng thay đổi nhỏ (dropout, width, learning rate) riêng lẻ là nguyên nhân cải thiện: "
              "một số trial thay nhiều tham số cùng lúc.",
              "- TCN dùng padding đối xứng và pooling; không phải TCN causal. Transformer và mạng chuỗi phân loại "
              "cửa sổ đã quan sát; chưa đo độ trễ sự kiện hoặc báo nhầm/giờ.",
              "- Chỉ điều chỉnh 6 bộ phân loại hai lớp. Cấu hình Juraev bốn lớp và checkpoint webcam cũ được giữ nguyên.", "",
              "## Kiểm tra mã huấn luyện", "",
              "Các test mới kiểm tra chọn checkpoint theo balanced accuracy, dừng sớm, bắt buộc có validation, "
              "tham số không hợp lệ, giữ mặc định weighted F1, cache khớp cả dữ liệu lẫn trạng thái RNG, "
              "và không dùng lại file pose ghi dở. Bộ smoke test cũ có một ca "
              "`test_juraev_training_end_to_end[stacked_lstm]` không đạt ngưỡng accuracy > 0.5 "
              "trên dữ liệu giả bốn lớp (đạt 0.4286). Chạy lại vòng train gốc cũng cho cùng lỗi; "
              "log đối chiếu ở `runs/tuning_baseline_test.log`. Ca này không phải kết quả URFD hai lớp ở trên.", "",
              "## Nguồn và dữ liệu kiểm chứng", "",
              f"- Manifest, hashes dữ liệu và split: `{out.as_posix()}/manifest.json`, `split.json`.",
              f"- Cấu hình/training history của mọi trial: `{out.as_posix()}/search/`.",
              f"- Kết quả được chọn: `{out.as_posix()}/summary.json` và `final/`.",
              "- Mã kiến trúc và vòng train: `falldet/models.py`, `falldet/train.py`.",
              "- [PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html): "
              "dropout tích hợp áp dụng giữa các tầng, trừ tầng cuối.",
              "- [PyTorch TransformerEncoderLayer](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html): "
              "ý nghĩa d_model, nhead, dim_feedforward, dropout.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pose-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/tuning_20261119"))
    ap.add_argument("--report", type=Path, default=Path("docs/THONG_SO_TOI_UU_MODELS.md"))
    ap.add_argument("--config-dir", type=Path, default=Path("configs/optimized"))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if min(args.epochs, args.patience, args.threads) < 1:
        ap.error("epochs, patience and threads must be positive")
    torch.set_num_threads(args.threads)
    cfg = load_config(PROJECT / "configs/default.yaml")
    cfg["data"].update(real_dir=args.pose_dir.as_posix(), group_split=True, val_size=0.2, test_size=0.2,
                       cache_preprocess=True)
    cfg["preprocess"]["extra"] = ["hip_y", "hip_vy", "neck_vy", "aspect", "torso"]
    cfg["augment"] = dict(enabled=True, flip_prob=0.0, crop_min=1.0, noise_std=0.005)
    cfg["train"].update(epochs=args.epochs, batch_size=64, weight_decay=0.0001, class_weights=True,
                        selection_metric="balanced_accuracy", early_stopping_patience=args.patience,
                        device=args.device, log_every=10)
    samples = scan_pose_dir(args.pose_dir, cfg["classes"])
    splits = split_samples(samples, 0.2, 0.2, cfg["data"]["seed"], group_split=True)
    groups = {k: {s.group for s in v} for k, v in splits.items()}
    for k, v in splits.items():
        if len({s.label for s in v}) != 2:
            raise ValueError(f"{k} must contain both classes")
        for other in groups:
            if other != k and groups[k] & groups[other]:
                raise ValueError("Source group leakage")
    fingerprint = hashlib.sha256()
    for s in samples:
        fingerprint.update(json.dumps(samples_to_json([s]), sort_keys=True).encode())
        fingerprint.update(Path(s.path).read_bytes())
    device = resolve_device(args.device)
    manifest = dict(date=datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
                    pose_dir=args.pose_dir.resolve().as_posix(), data_sha256=fingerprint.hexdigest(),
                    counts={k: len(v) for k, v in splits.items()}, groups={k: len(v) for k, v in groups.items()},
                    class_counts={k: np.bincount([s.label for s in v], minlength=2).tolist() for k, v in splits.items()},
                    seed=42, epochs=args.epochs, patience=args.patience, device=str(device),
                    torch=str(torch.__version__), threads=args.threads, config=cfg, candidates=CANDIDATES)
    extraction_file = args.pose_dir / "extraction.json"
    manifest["pose_extraction"] = (json.loads(extraction_file.read_text(encoding="utf-8"))
                                   if extraction_file.exists() else "Không có metadata, cần xác nhận nguồn pose")
    manifest["config_dir"] = args.config_dir.resolve().as_posix()
    manifest["code_sha256"] = {str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), PROJECT / "falldet/train.py", PROJECT / "falldet/models.py",
                  PROJECT / "falldet/preprocess.py", PROJECT / "falldet/dataset.py",
                  PROJECT / "falldet/extract_poses.py", PROJECT / "falldet/pose.py"]}
    out = args.out
    saved_manifest = out / "manifest.json"
    if saved_manifest.exists():
        old = json.loads(saved_manifest.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "date"} != json.loads(json.dumps({k: v for k, v in manifest.items() if k != "date"})):
            raise ValueError("Manifest changed; use a new --out directory")
        manifest = old
    else:
        write_json(saved_manifest, manifest)
    write_json(out / "split.json", {k: samples_to_json(v) for k, v in splits.items()})
    results = {}
    report(out, manifest, results, args.report)
    print("FIXED SPLIT", manifest["counts"], manifest["class_counts"], flush=True)
    for name, candidates in CANDIDATES.items():
        options = []
        for index, (kwargs, lr) in enumerate(candidates):
            dest = out / "search" / name / f"c{index:02d}"
            trial = copy.deepcopy(cfg)
            trial["model"] = {"name": name, name: kwargs}
            trial["train"]["lr"] = lr
            cache = dest / "candidate.json"
            if cache.exists():
                candidate = json.loads(cache.read_text(encoding="utf-8"))
            else:
                print(f"SEARCH {name} {index+1}/3 {kwargs} lr={lr}", flush=True)
                history = run_training(trial, dest, {**splits, "test": []})
                if not all(np.isfinite(h["loss"]) for h in history["history"]):
                    raise RuntimeError(f"Non-finite training loss: {dest}")
                model, meta = load_checkpoint(dest / "best.pt", device)
                validation = evaluate(model, splits["val"], meta["preprocess"], cfg["classes"], device)
                candidate = dict(model_kwargs=kwargs, lr=lr, parameters=count_parameters(model),
                                 validation=validation, selection=history["selection"])
                write_json(cache, candidate)
            options.append((candidate, dest, trial))
            report(out, manifest, results, args.report)
        winner, src, selected_cfg = max(options, key=lambda x: (x[0]["validation"]["balanced_accuracy"],
                                                               x[0]["validation"]["f1"], -x[0]["parameters"]))
        dest = out / "final" / name
        dest.mkdir(parents=True, exist_ok=True)
        for filename in ("best.pt", "last.pt", "config.yaml"):
            shutil.copy2(src / filename, dest / filename)
        write_json(dest / "split.json", {k: samples_to_json(v) for k, v in splits.items()})
        metrics = json.loads((src / "metrics.json").read_text(encoding="utf-8"))
        model, meta = load_checkpoint(dest / "best.pt", device)
        test = evaluate(model, splits["test"], meta["preprocess"], cfg["classes"], device)
        metrics.update(validation=winner["validation"], test=test)
        write_json(dest / "metrics.json", metrics)
        reference = build_model(name, feature_dim(cfg["preprocess"]), 2, 100, **cfg["model"][name])
        results[name] = {**winner, "test": test, "trial": src.name,
                         "reference_parameters": count_parameters(reference)}
        args.config_dir.mkdir(parents=True, exist_ok=True)
        save_config(selected_cfg, args.config_dir / f"{name}.yaml")
        write_json(out / "summary.json", results)
        report(out, manifest, results, args.report)
        print(f"SELECTED {name} {src.name}: validation BA {winner['validation']['balanced_accuracy']:.4f}; "
              f"test BA {test['balanced_accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()

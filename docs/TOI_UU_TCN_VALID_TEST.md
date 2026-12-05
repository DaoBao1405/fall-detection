# Tối ưu TCN: validation và test

Bắt đầu 2026-11-19T18:19:26+07:00; hoàn tất 5/5 outer folds; mode=experiment.

## Giao thức

- URFD camera 0, 610 cửa sổ từ 70 video, 66 fall; input 100 × 36, pose/đặc trưng giữ nguyên.
- 5 outer test folds theo video giống đợt V2. Trong outer-train, 3 inner validation folds theo video; không giao group giữa các tập.
- 8 cấu hình, tổng 120 inner fits và 5 refits. Chọn bằng trung bình F1 fall raw của inner validation; hòa thì loss thấp hơn rồi ít tham số hơn.
- Inner: tối đa 80 epoch, patience 15; outer refit: 100 epoch, patience 20. Best checkpoint dùng F1 fall validation, hòa thì unweighted cross-entropy thấp hơn.
- Tất cả run_training nhận test=[]; lưu cấu hình và ngưỡng vào selection.json trước khi dự đoán outer-test. Refit có cùng train/val và seed với baseline cũ.
- Baseline là cấu hình gốc trong configs/optimized đã train lại ở đợt V2, nhánh baseline (không phải nhánh V2 kiến trúc). Không chọn baseline bằng điểm test mới.
- Ngưỡng chỉ tìm trên validation để tối đa F1 fall, không áp sàn recall. Baseline được hiệu chỉnh bằng cùng quy tắc. Giữ cả raw/argmax (tương đương ngưỡng 0.5 trừ hòa xác suất) để so sánh.
- Test URFD đã được xem ở các đợt nghiên cứu trước, kể cả để định hướng đợt này. Đây là kết quả nghiên cứu nội bộ, chưa có test ngoài độc lập; cửa sổ chồng nhau không phải các sự kiện độc lập.
- Kế hoạch được cố định trong manifest trước khi train; không sửa từ điểm test của đợt này. Chế độ smoke chỉ kiểm tra pipeline, không dùng làm kết quả thực nghiệm.

## Cấu hình thử

| ID | Kiến trúc | Optimizer / LR / WD | Class weights |
|---|---|---|---|
| c00_original | `{"channels": 32, "kernel": 5, "layers": 3, "dropout": 0.1}` | adam / 0.0003 / 0.0001 | True |
| c01_unweighted | `{"channels": 32, "kernel": 5, "layers": 3, "dropout": 0.1}` | adam / 0.0003 / 0.0001 | False |
| c02_adamw | `{"channels": 32, "kernel": 5, "layers": 3, "dropout": 0.2}` | adamw / 0.001 / 0.001 | True |
| c03_small16 | `{"channels": 16, "kernel": 5, "layers": 3, "dropout": 0.2}` | adam / 0.001 / 0.0001 | True |
| c04_kernel3 | `{"channels": 32, "kernel": 3, "layers": 4, "dropout": 0.2}` | adam / 0.001 / 0.0001 | True |
| c05_v2_residual | `{"channels": 32, "kernel": 5, "layers": 3, "dropout": 0.1, "residual": true, "norm": "layer"}` | adam / 0.0003 / 0.0001 | True |
| c06_v2_deep | `{"channels": 32, "kernel": 5, "layers": 4, "dropout": 0.2, "residual": true, "norm": "layer"}` | adamw / 0.001 / 0.001 | True |
| c07_v2_small | `{"channels": 16, "kernel": 5, "layers": 3, "dropout": 0.2, "residual": true, "norm": "layer"}` | adamw / 0.001 / 0.001 | False |

## Validation và test tách riêng

P/R/F1 riêng lớp fall, đơn vị %. Inner là trung bình 3 validation folds trong chế độ thực nghiệm. Outer validation dùng chọn checkpoint/ngưỡng nên có thể lạc quan.

| Fold | Chọn | Inner valid F1 raw | Outer valid P/R/F1 raw | Outer valid P/R/F1 chỉnh ngưỡng | Test P/R/F1 raw | Test P/R/F1 chỉnh ngưỡng | Ngưỡng |
|---|---|---:|---|---|---|---|---:|
| 0 | c03_small16 | 83.06 | 90.91 / 90.91 / 90.91 | 90.91 / 90.91 / 90.91 | 57.89 / 84.62 / 68.75 | 61.11 / 84.62 / 70.97 | 0.513278 |
| 1 | c03_small16 | 89.95 | 64.29 / 90.00 / 75.00 | 100.00 / 80.00 / 88.89 | 64.29 / 69.23 / 66.67 | 61.54 / 61.54 / 61.54 | 0.582912 |
| 2 | c07_v2_small | 85.37 | 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 | 80.00 / 57.14 / 66.67 | 75.00 / 42.86 / 54.55 | 0.873680 |
| 3 | c06_v2_deep | 81.17 | 100.00 / 90.91 / 95.24 | 100.00 / 90.91 / 95.24 | 100.00 / 92.31 / 96.00 | 100.00 / 84.62 / 91.67 | 0.968584 |
| 4 | c06_v2_deep | 89.45 | 100.00 / 90.00 / 94.74 | 90.91 / 100.00 / 95.24 | 62.50 / 76.92 / 68.97 | 44.00 / 84.62 / 57.89 | 0.028423 |

## Test gộp

Khi đủ 5 folds ở chế độ thực nghiệm, mỗi cửa sổ làm test đúng một lần. Đây là điểm của quy trình chọn cấu hình, không phải điểm của một checkpoint duy nhất.

| Phương án | Precision fall (%) | Recall fall (%) | F1 fall (%) | Weighted F1 (%) |
|---|---:|---:|---:|---:|
| Baseline gốc, ngưỡng 0.5 | 72.46 | 75.76 | 74.07 | 94.32 |
| Baseline gốc, ngưỡng validation | 82.76 | 72.73 | 77.42 | 95.28 |
| Tìm kiếm mới, ngưỡng 0.5 | 70.42 | 75.76 | 72.99 | 94.03 |
| Tìm kiếm mới, ngưỡng validation | 62.67 | 71.21 | 66.67 | 92.51 |

Δ F1 raw -1.08 điểm %. Mục tiêu 80%: raw chưa đạt, ngưỡng validation chưa đạt. Giữ mọi kết quả dù giảm.

## Checkpoint và thông số xuất

Cố định xuất checkpoint outer fold 0, không chọn fold có điểm test cao nhất. Checkpoint này có train/val/test cụ thể, không được train trên toàn bộ dữ liệu. Điểm fold 0 khác điểm test gộp.

- Checkpoint, config, split, metrics: `runs/tcn_nested_20261119/final/`.
- YAML: `configs/tcn_tuned_20261119.yaml`.
- Toàn bộ cấu hình, validation predictions và history: trials/f<k>/<candidate>/i<j>/.
- Lựa chọn, validation và test predictions: folds/f<k>/.
- Manifest lưu mã/dữ liệu/baseline hashes, cấu hình và toàn bộ split; chỉ resume khi khớp.

```powershell
.\.venv\Scripts\python.exe -u scripts/optimize_temporal.py --model tcn
.\.venv\Scripts\python.exe -m falldet.evaluate --run runs/tcn_nested_20261119/final
.\.venv\Scripts\python.exe -m falldet.evaluate --run runs/tcn_nested_20261119/final --threshold 0.5
```

CLI mặc định dùng ngưỡng hiệu chỉnh đã lưu trong checkpoint; --threshold 0.5 để đối chiếu bảng raw.

Cấu hình fold 0: `{"channels": 16, "kernel": 5, "layers": 3, "dropout": 0.2}`.
Train: `{"epochs": 100, "batch_size": 64, "lr": 0.001, "weight_decay": 0.0001, "grad_clip": 1.0, "class_weights": true, "device": "cpu", "selection_metric": "fall_f1", "early_stopping_patience": 20, "log_every": 20, "optimizer": "adam", "selection_tiebreak": "loss", "decision_threshold": 0.5132775902748108}`.
Tham số học: 5,650; epoch tốt nhất: 43.

## Kiểm chứng

- Đã kiểm tra hash mã/dữ liệu/baseline, đủ 120 inner fits và 5 refits, split theo video không giao nhau. Mỗi cửa sổ có đúng một dự đoán outer-test.
- Đối chiếu 120 inner validation predictions, tính lại P/R/F1 bằng sklearn và kiểm tra ngưỡng đạt F1 validation tốt nhất. Lựa chọn khớp trung bình 3 inner fold; mọi inner fit có test=[] và không có test metrics.
- Nạp lại 5 checkpoint mới và 5 baseline để tái tạo mọi dự đoán test; tái tạo validation của 5 checkpoint mới. Metadata, tham số, config, threshold và checkpoint final khớp fold 0 cố định trước.
- Cả 16 cấu hình Transformer/TCN qua forward, backward với gradient hữu hạn và nạp lại cho logits khớp từng giá trị. Pipeline smoke cả hai model hoàn tất riêng, không dùng điểm smoke trong báo cáo này.
- Test URFD này đã được xem ở đợt trước; chưa xác nhận trên bộ ngoài độc lập.
- 23 kiểm tra kiến trúc/selection/early stopping đạt; log runs/temporal_nested_code_checks.log. AST hợp lệ cho 31 file Python.
- CLI evaluate tái tạo chính xác mọi chỉ số test fold 0 với cả ngưỡng mặc định và --threshold 0.5; logs runs/tcn_nested_evaluate_default.log và runs/tcn_nested_evaluate_raw.log.

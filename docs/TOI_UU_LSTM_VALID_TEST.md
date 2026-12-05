# Tối ưu riêng LSTM: validation và test

Bắt đầu 2026-11-19T17:47:59+07:00; hoàn tất 5/5 outer folds.

## Quy trình đã cố định trước khi train

- Dữ liệu thật URFD camera 0: 610 cửa sổ, 66 fall và 544 no_fall, 70 video; input 100 × 36. Giữ nguyên pose/đặc trưng.
- Giữ đúng 5 outer test folds theo video của đợt V2 để đối chiếu từng mẫu. Trong outer-train, dùng StratifiedGroupKFold 3 folds để chọn giữa 8 cấu hình. Các group train/validation/test không giao nhau.
- Chọn cấu hình theo trung bình F1 lớp fall tại ngưỡng 0.5 trên 3 inner validation folds; hòa thì cross-entropy không trọng số thấp hơn, rồi ít tham số hơn. Không chọn theo outer-test.
- Tổng 8 × 3 × 5 = 120 inner fits, tối đa 80 epoch, patience 15. Sau đó train lại cấu hình thắng mỗi outer fold, tối đa 100 epoch, patience 20: thêm 5 fits.
- Mỗi fit lưu best checkpoint bằng F1 fall validation, hòa thì loss thấp hơn. Tất cả run_training nhận test=[]; test chỉ được dự đoán sau khi lưu selection.json và ngưỡng.
- Mỗi outer refit dùng lại đúng train/validation và seed của LSTM V2 cũ. Ngưỡng được chọn trên validation để tối đa F1 fall, không áp sàn recall 90% như đợt trước. Baseline V2 được hiệu chỉnh lại bằng cùng quy tắc để so sánh công bằng.
- Cột raw là argmax, tương đương ngưỡng 0.5 ngoại trừ hòa xác suất. Không điều chỉnh tiếp kế hoạch từ điểm test trong đợt này.
- Test URFD này đã được xem trong các đợt nghiên cứu trước và đã dùng để định hướng chọn LSTM. Do đó đây là so sánh nội bộ có tính khám phá, không phải một test ngoài hoàn toàn mới. Các cửa sổ chồng nhau không phải 610 sự kiện độc lập.

## Không gian tìm kiếm

| ID | LSTM | Optimizer / LR / WD | Trọng số lớp |
|---|---|---|---|
| c00_reference | `{"hidden": 64, "dropout": 0.2, "pooling": "meanmax", "layer_norm": true, "init_weights": true}` | adam / 0.001 / 0.0001 | True |
| c01_small32 | `{"hidden": 32, "dropout": 0.15, "pooling": "meanmax", "layer_norm": true, "init_weights": true}` | adam / 0.001 / 0.0001 | True |
| c02_wide96 | `{"hidden": 96, "dropout": 0.3, "pooling": "meanmax", "layer_norm": true, "init_weights": true}` | adamw / 0.0005 / 0.001 | True |
| c03_mean | `{"hidden": 64, "dropout": 0.2, "pooling": "mean", "layer_norm": true, "init_weights": true}` | adam / 0.001 / 0.0001 | True |
| c04_attention | `{"hidden": 64, "dropout": 0.2, "pooling": "attention", "layer_norm": true, "init_weights": true}` | adamw / 0.0005 / 0.001 | True |
| c05_bilstm48 | `{"hidden": 48, "dropout": 0.25, "pooling": "meanmax", "layer_norm": true, "init_weights": true, "bidirectional": true}` | adamw / 0.0005 / 0.001 | True |
| c06_adamw | `{"hidden": 64, "dropout": 0.2, "pooling": "meanmax", "layer_norm": true, "init_weights": true}` | adamw / 0.0003 / 0.001 | True |
| c07_unweighted | `{"hidden": 64, "dropout": 0.2, "pooling": "meanmax", "layer_norm": true, "init_weights": true}` | adam / 0.001 / 0.0001 | False |

## Validation và test tách riêng

P / R / F1 riêng lớp fall, đơn vị %. Inner là trung bình trên 3 folds. Outer validation dùng chọn checkpoint và ngưỡng nên có thể lạc quan; outer test chỉ dùng đánh giá.

| Outer fold | Cấu hình chọn | Inner valid F1 raw | Outer valid P/R/F1 raw | Outer valid P/R/F1 chỉnh ngưỡng | Test P/R/F1 raw | Test P/R/F1 chỉnh ngưỡng | Ngưỡng |
|---|---|---:|---|---|---|---|---:|
| 0 | c07_unweighted | 89.51 | 100.00 / 72.73 / 84.21 | 100.00 / 90.91 / 95.24 | 75.00 / 92.31 / 82.76 | 56.52 / 100.00 / 72.22 | 0.144879 |
| 1 | c07_unweighted | 87.04 | 88.89 / 80.00 / 84.21 | 90.00 / 90.00 / 90.00 | 68.75 / 84.62 / 75.86 | 70.59 / 92.31 / 80.00 | 0.146758 |
| 2 | c07_unweighted | 85.42 | 100.00 / 90.00 / 94.74 | 100.00 / 90.00 / 94.74 | 100.00 / 42.86 / 60.00 | 100.00 / 35.71 / 52.63 | 0.968797 |
| 3 | c00_reference | 83.82 | 100.00 / 90.91 / 95.24 | 100.00 / 90.91 / 95.24 | 66.67 / 92.31 / 77.42 | 66.67 / 92.31 / 77.42 | 0.707609 |
| 4 | c02_wide96 | 83.81 | 100.00 / 90.00 / 94.74 | 100.00 / 90.00 / 94.74 | 100.00 / 76.92 / 86.96 | 100.00 / 61.54 / 76.19 | 0.984910 |

## Test gộp: mỗi cửa sổ xuất hiện đúng một lần khi đủ 5 folds

| Phương án | Precision fall (%) | Recall fall (%) | F1 fall (%) | Weighted F1 (%) |
|---|---:|---:|---:|---:|
| LSTM V2 cũ, ngưỡng 0.5 | 76.56 | 74.24 | 75.38 | 94.72 |
| LSTM V2 cũ, ngưỡng validation tối đa F1 | 80.00 | 72.73 | 76.19 | 94.98 |
| LSTM tìm kiếm mới, ngưỡng 0.5 | 77.27 | 77.27 | 77.27 | 95.08 |
| LSTM tìm kiếm mới, ngưỡng validation tối đa F1 | 70.42 | 75.76 | 72.99 | 94.03 |

F1 raw thay đổi +1.89 điểm %. Mục tiêu 80%: raw chưa đạt; sau chọn ngưỡng validation chưa đạt. Giữ lại kết quả kể cả khi không cải thiện.

## Checkpoint có validation và test cụ thể

Để không chọn checkpoint bằng điểm test, luôn xuất model outer fold 0 vào final/ (quy tắc cố định trước khi train). Đây là checkpoint đã đánh giá trên test fold 0, không phải điểm gộp 5 folds và không phải model train trên toàn bộ 610 mẫu.

- Checkpoint, split, metrics: `runs/lstm_nested_20261119/final/`.
- Cấu hình: `configs/lstm_tuned_20261119.yaml`.
- Tất cả validation predictions, history, config, checkpoint: `trials/f<k>/<candidate>/i<j>/`.
- Quyết định và dự đoán test từng fold: `folds/f<k>/`.
- Manifest ghi kế hoạch, splits và hash mã/dữ liệu; resume chỉ khi chúng khớp.

```powershell
.\.venv\Scripts\python.exe -u scripts/optimize_lstm.py
.\.venv\Scripts\python.exe -m falldet.evaluate --run runs/lstm_nested_20261119/final
```

Cấu hình checkpoint fold 0: `{"hidden": 64, "dropout": 0.2, "pooling": "meanmax", "layer_norm": true, "init_weights": true}`; train: `{"epochs": 100, "batch_size": 64, "lr": 0.001, "weight_decay": 0.0001, "grad_clip": 1.0, "class_weights": false, "device": "cpu", "selection_metric": "fall_f1", "early_stopping_patience": 20, "log_every": 20, "selection_tiebreak": "loss", "optimizer": "adam", "decision_threshold": 0.1448785811662674}`.
Validation raw: 100.00 / 72.73 / 84.21; validation chỉnh ngưỡng: 100.00 / 90.91 / 95.24.

## Kiểm chứng

- Đã xác minh hash mã, dữ liệu và baseline; đủ 120 inner fits và 5 refits. Mỗi mẫu có đúng một dự đoán outer-test; không giao group video. Tính lại P/R/F1 bằng sklearn khớp toàn bộ bảng.
- Đối chiếu 120 validation predictions, chọn cấu hình bằng trung bình 3 inner validation folds, kiểm tra ngưỡng đạt F1 tốt nhất trên validation. Mọi inner fit có test=[] và không có chỉ số test trong metrics.
- Nạp lại 5 checkpoint mới và 5 checkpoint tham chiếu, tái tạo toàn bộ dự đoán test; tái tạo validation của 5 checkpoint mới. Checkpoint final/config/split/metrics khớp chính xác fold 0 đã quy định trước.
- Dữ liệu test URFD đã được xem ở đợt trước; kết quả là nghiên cứu nội bộ, chưa xác nhận trên tập ngoài độc lập.
- 23/23 kiểm tra kiến trúc V2, chọn checkpoint và early stopping đạt; log: runs/lstm_nested_code_checks.log. Đã parse AST toàn bộ 28 file Python trong falldet/scripts/tests.
- CLI falldet.evaluate trên final/ tái tạo chính xác mọi chỉ số test fold 0 cho cả ngưỡng checkpoint và --threshold 0.5. Log: runs/lstm_nested_evaluate_default.log và runs/lstm_nested_evaluate_raw.log. Bảng raw ngưỡng 0.5 không phải kết quả CLI mặc định khi metadata đã lưu ngưỡng hiệu chỉnh.

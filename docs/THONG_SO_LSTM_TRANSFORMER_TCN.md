# Thông số LSTM, Transformer và TCN

Ba phương án: LSTM tối ưu mới, Transformer gốc, TCN gốc. Các bản Transformer/TCN mới chưa vượt baseline; số liệu trong bảng chính không phải các bản mới đó.

## Test gộp 5 fold, cùng ngưỡng 0.5

Precision/Recall/F1 riêng lớp fall; Accuracy trên cả hai lớp. 610 cửa sổ từ 70 video, mỗi cửa sổ làm test một lần. Đây là kết quả của quy trình với 5 checkpoint, không phải điểm của một checkpoint duy nhất.

| Model | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| LSTM tối ưu | 77.27% | 77.27% | 77.27% | 95.08% |
| Transformer gốc | 71.62% | 80.30% | 75.71% | 94.43% |
| TCN gốc | 72.46% | 75.76% | 74.07% | 94.26% |

## Train/validation/test trên cùng checkpoint fold 0, ngưỡng 0.5

| Model | Tập | Số mẫu | Precision | Recall | F1 | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| LSTM tối ưu | train | 388 | 97.56% | 95.24% | 96.39% | 99.23% |
| LSTM tối ưu | val | 96 | 100.00% | 72.73% | 84.21% | 96.88% |
| LSTM tối ưu | test | 126 | 75.00% | 92.31% | 82.76% | 96.03% |
| Transformer gốc | train | 388 | 78.57% | 78.57% | 78.57% | 95.36% |
| Transformer gốc | val | 96 | 77.78% | 63.64% | 70.00% | 93.75% |
| Transformer gốc | test | 126 | 56.25% | 69.23% | 62.07% | 91.27% |
| TCN gốc | train | 388 | 80.77% | 100.00% | 89.36% | 97.42% |
| TCN gốc | val | 96 | 90.91% | 90.91% | 90.91% | 97.92% |
| TCN gốc | test | 126 | 50.00% | 92.31% | 64.86% | 89.68% |

## Cấu hình checkpoint fold 0

Input chung: 100 × 36, BODY15 (x,y) + hip_y, hip_vy, neck_vy, aspect, torso sin/cos; RP normalization; conf_thr=0.3; interpolate=false; use_conf=false.

Train chung: batch_size=64, tối đa 100 epoch, patience=20 theo F1 fall validation, hòa thì loss thấp hơn, weight_decay=0.0001, gradient clip=1.0, noise_std=0.005, không flip/crop thời gian. Epoch tối đa không phải epoch thực chạy.

Lưu ý: LSTM được chọn cấu hình riêng theo inner validation cho từng outer fold. Cấu hình fold 0 dưới đây không đại diện cho mọi checkpoint tạo nên điểm test gộp. Transformer/TCN baseline giữ cùng cấu hình kiến trúc và training giữa các folds.

### LSTM tối ưu

- Kiến trúc: `{"hidden": 64, "dropout": 0.2, "pooling": "meanmax", "layer_norm": true, "init_weights": true}`.
- Optimizer: adam; LR: 0.001; class_weights: False.
- Epoch tốt nhất / thực chạy: 24 / 42.
- [YAML](D:/fall-detection-main/runs/lstm_nested_20261119/folds/f0/selected/config.yaml); [checkpoint](D:/fall-detection-main/runs/lstm_nested_20261119/final/best.pt).

### Transformer gốc

- Kiến trúc: `{"d_model": 32, "nhead": 2, "num_layers": 2, "dim_ff": 64, "dropout": 0.2}`.
- Optimizer: adam; LR: 0.001; class_weights: True.
- Epoch tốt nhất / thực chạy: 6 / 26.
- [YAML](D:/fall-detection-main/runs/architecture_v2_20261119/trials/f0/transformer/baseline/config.yaml); [checkpoint](D:/fall-detection-main/runs/architecture_v2_20261119/trials/f0/transformer/baseline/best.pt).

### TCN gốc

- Kiến trúc: `{"channels": 32, "kernel": 5, "layers": 3, "dropout": 0.1}`.
- Optimizer: adam; LR: 0.0003; class_weights: True.
- Epoch tốt nhất / thực chạy: 19 / 39.
- [YAML](D:/fall-detection-main/runs/architecture_v2_20261119/trials/f0/tcn/baseline/config.yaml); [checkpoint](D:/fall-detection-main/runs/architecture_v2_20261119/trials/f0/tcn/baseline/best.pt).

## TCN gốc sau hiệu chỉnh ngưỡng bằng validation

Khi dùng ngưỡng validation cho từng fold, test gộp của TCN là Precision 82.76%, Recall 72.73%, F1 77.42%, Accuracy 95.41%. Không dùng các số này để thay vào bảng ngưỡng 0.5.

Ngưỡng lần lượt của fold 0–4: 0.691105, 0.488609, 0.876210, 0.694615, 0.526277.

## Kiểm chứng và diễn giải

- Đối chiếu điểm test gộp với summary.json của từng đợt; train/val/test fold 0 được tính từ cùng checkpoint.
- Nếu metadata checkpoint có decision_threshold, CLI mặc định dùng ngưỡng đó. Thêm --threshold 0.5 khi evaluate để tái tạo bảng chính.
- Test URFD đã được sử dụng qua nhiều đợt nghiên cứu; chưa xác nhận trên một bộ ngoài độc lập.

# Kết quả tối ưu Transformer và TCN

## Phương pháp

- URFD camera 0: 610 cửa sổ, 66 fall, 544 no_fall, 70 video; input 100 × 36.
- Mỗi model thử 8 cấu hình × 3 inner validation folds × 5 outer folds = 120 inner fits, rồi 5 outer refits.
- Chọn cấu hình bằng trung bình F1 fall trên inner validation, hòa thì loss rồi số tham số. Chọn checkpoint/ngưỡng bằng outer validation. Mọi lựa chọn được ghi trước khi dự đoán outer-test.
- Baseline là cấu hình gốc trước thay đổi V2, train lại trên cùng split/seed ở đợt so sánh kiến trúc. Test chia theo video, mỗi cửa sổ làm test một lần khi đủ 5 folds.
- Dữ liệu URFD đã được xem ở đợt trước; đây là nghiên cứu nội bộ, chưa xác nhận trên bộ ngoài độc lập. Giữ cả kết quả giảm.
- Cố định xuất checkpoint fold 0 cho mỗi model, không chọn fold có điểm test cao nhất. Điểm checkpoint fold 0 không phải điểm gộp 5 folds.

## Tiến độ

| Model | Inner fits | Outer folds hoàn tất |
|---|---:|---:|
| transformer | 120/120 | 5/5 |
| tcn | 120/120 | 5/5 |

Trạng thái: hoàn tất cả hai model.

## Test gộp tại ngưỡng 0.5

Precision, Recall, F1 riêng lớp fall, đơn vị %.

| Model | Folds | Baseline P / R / F1 | Tối ưu P / R / F1 | Δ F1 (điểm %) |
|---|---:|---|---|---:|
| transformer | 5 | 71.62 / 80.30 / 75.71 | 72.31 / 71.21 / 71.76 | -3.96 |
| tcn | 5 | 72.46 / 75.76 / 74.07 | 70.42 / 75.76 / 72.99 | -1.08 |

## Test sau chọn ngưỡng bằng validation

| Model | Baseline P / R / F1 | Tối ưu P / R / F1 | Δ F1 (điểm %) |
|---|---|---|---:|
| transformer | 76.56 / 74.24 / 75.38 | 72.88 / 65.15 / 68.80 | -6.58 |
| tcn | 82.76 / 72.73 / 77.42 | 62.67 / 71.21 / 66.67 | -10.75 |

Ngưỡng tối đa F1 chỉ chọn trên validation; không áp sàn recall. CLI mặc định dùng ngưỡng checkpoint; dùng --threshold 0.5 để tái tạo bảng raw.

## Thông số checkpoint xuất (fold 0)

### transformer

- [Báo cáo chi tiết validation/test](TOI_UU_TRANSFORMER_VALID_TEST.md).
- Nhánh: c07_v2_unweighted; tham số học: 23,778.
- Kiến trúc: `{"d_model": 32, "nhead": 2, "num_layers": 2, "dim_ff": 64, "dropout": 0.2, "pooling": "mean", "independent_init": true}`.
- Train đã xuất (YAML đầy đủ): `configs/transformer_tuned_20261119.yaml`.
- Validation raw P/R/F1: 81.82 / 81.82 / 81.82; test raw P/R/F1: 52.94 / 69.23 / 60.00.
- Validation chỉnh ngưỡng P/R/F1: 81.82 / 81.82 / 81.82; test chỉnh ngưỡng P/R/F1: 52.94 / 69.23 / 60.00.
- Checkpoint: `runs/transformer_nested_20261119/final/best.pt`.

```yaml
classes:
- fall
- no_fall
data:
  real_dir: data/poses/urfd_all_s10
  split: random
  group_split: true
  test_size: 0.2
  val_size: 0.2
  synthetic_dir: null
  synthetic_per_class: null
  real_train: true
  seed: 1729
  cache_preprocess: true
preprocess:
  seq_len: 100
  joints: body15
  interpolate: false
  max_missing: 0.67
  norm_mode: rp
  rp_size:
  - 640
  - 480
  rp_scale: true
  use_conf: false
  extra:
  - hip_y
  - hip_vy
  - neck_vy
  - aspect
  - torso
  conf_thr: 0.3
augment:
  enabled: true
  flip_prob: 0.0
  crop_min: 1.0
  noise_std: 0.005
model:
  name: transformer
  transformer:
    d_model: 32
    nhead: 2
    num_layers: 2
    dim_ff: 64
    dropout: 0.2
    pooling: mean
    independent_init: true
  architecture_version: 2
train:
  epochs: 100
  batch_size: 64
  lr: 0.001
  weight_decay: 0.0001
  grad_clip: 1.0
  class_weights: false
  device: cpu
  selection_metric: fall_f1
  early_stopping_patience: 20
  log_every: 20
  optimizer: adam
  selection_tiebreak: loss
  decision_threshold: 0.6453309655189514
```

- Đã kiểm tra hash mã/dữ liệu/baseline, đủ 120 inner fits và 5 refits, split theo video không giao nhau. Mỗi cửa sổ có đúng một dự đoán outer-test.
- Đối chiếu 120 inner validation predictions, tính lại P/R/F1 bằng sklearn và kiểm tra ngưỡng đạt F1 validation tốt nhất. Lựa chọn khớp trung bình 3 inner fold; mọi inner fit có test=[] và không có test metrics.
- Nạp lại 5 checkpoint mới và 5 baseline để tái tạo mọi dự đoán test; tái tạo validation của 5 checkpoint mới. Metadata, tham số, config, threshold và checkpoint final khớp fold 0 cố định trước.
- Cả 16 cấu hình Transformer/TCN qua forward, backward với gradient hữu hạn và nạp lại cho logits khớp từng giá trị. Pipeline smoke cả hai model hoàn tất riêng, không dùng điểm smoke trong báo cáo này.
- Test URFD này đã được xem ở đợt trước; chưa xác nhận trên bộ ngoài độc lập.
- 23 kiểm tra kiến trúc/selection/early stopping đạt; log runs/temporal_nested_code_checks.log. AST hợp lệ cho 31 file Python.
- CLI evaluate tái tạo chính xác mọi chỉ số test fold 0 với cả ngưỡng mặc định và --threshold 0.5; logs runs/transformer_nested_evaluate_default.log và runs/transformer_nested_evaluate_raw.log.

### tcn

- [Báo cáo chi tiết validation/test](TOI_UU_TCN_VALID_TEST.md).
- Nhánh: c03_small16; tham số học: 5,650.
- Kiến trúc: `{"channels": 16, "kernel": 5, "layers": 3, "dropout": 0.2}`.
- Train đã xuất (YAML đầy đủ): `configs/tcn_tuned_20261119.yaml`.
- Validation raw P/R/F1: 90.91 / 90.91 / 90.91; test raw P/R/F1: 57.89 / 84.62 / 68.75.
- Validation chỉnh ngưỡng P/R/F1: 90.91 / 90.91 / 90.91; test chỉnh ngưỡng P/R/F1: 61.11 / 84.62 / 70.97.
- Checkpoint: `runs/tcn_nested_20261119/final/best.pt`.

```yaml
classes:
- fall
- no_fall
data:
  real_dir: data/poses/urfd_all_s10
  split: random
  group_split: true
  test_size: 0.2
  val_size: 0.2
  synthetic_dir: null
  synthetic_per_class: null
  real_train: true
  seed: 1729
  cache_preprocess: true
preprocess:
  seq_len: 100
  joints: body15
  interpolate: false
  max_missing: 0.67
  norm_mode: rp
  rp_size:
  - 640
  - 480
  rp_scale: true
  use_conf: false
  extra:
  - hip_y
  - hip_vy
  - neck_vy
  - aspect
  - torso
  conf_thr: 0.3
augment:
  enabled: true
  flip_prob: 0.0
  crop_min: 1.0
  noise_std: 0.005
model:
  name: tcn
  tcn:
    channels: 16
    kernel: 5
    layers: 3
    dropout: 0.2
  architecture_version: 1
train:
  epochs: 100
  batch_size: 64
  lr: 0.001
  weight_decay: 0.0001
  grad_clip: 1.0
  class_weights: true
  device: cpu
  selection_metric: fall_f1
  early_stopping_patience: 20
  log_every: 20
  optimizer: adam
  selection_tiebreak: loss
  decision_threshold: 0.5132775902748108
```

- Đã kiểm tra hash mã/dữ liệu/baseline, đủ 120 inner fits và 5 refits, split theo video không giao nhau. Mỗi cửa sổ có đúng một dự đoán outer-test.
- Đối chiếu 120 inner validation predictions, tính lại P/R/F1 bằng sklearn và kiểm tra ngưỡng đạt F1 validation tốt nhất. Lựa chọn khớp trung bình 3 inner fold; mọi inner fit có test=[] và không có test metrics.
- Nạp lại 5 checkpoint mới và 5 baseline để tái tạo mọi dự đoán test; tái tạo validation của 5 checkpoint mới. Metadata, tham số, config, threshold và checkpoint final khớp fold 0 cố định trước.
- Cả 16 cấu hình Transformer/TCN qua forward, backward với gradient hữu hạn và nạp lại cho logits khớp từng giá trị. Pipeline smoke cả hai model hoàn tất riêng, không dùng điểm smoke trong báo cáo này.
- Test URFD này đã được xem ở đợt trước; chưa xác nhận trên bộ ngoài độc lập.
- 23 kiểm tra kiến trúc/selection/early stopping đạt; log runs/temporal_nested_code_checks.log. AST hợp lệ cho 31 file Python.
- CLI evaluate tái tạo chính xác mọi chỉ số test fold 0 với cả ngưỡng mặc định và --threshold 0.5; logs runs/tcn_nested_evaluate_default.log và runs/tcn_nested_evaluate_raw.log.


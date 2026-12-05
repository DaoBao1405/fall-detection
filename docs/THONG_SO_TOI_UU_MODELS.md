# Thông số các mô hình sau huấn luyện và tìm kiếm tham số

Ngày: 2026-11-19T13:18:54+07:00. Trạng thái: 6/6 mô hình hoàn tất.

## Phạm vi tối ưu

Đã huấn luyện lại trên dữ liệu thật URFD camera 0. Mỗi mô hình thử 3 cấu hình; cấu hình được chọn có balanced accuracy validation cao nhất, hòa thì ưu tiên weighted F1 rồi số tham số ít hơn. Đây là kết quả tốt nhất trong phạm vi tìm kiếm này, không phải tối ưu toàn cục.

Train, validation và test được cố định theo group nguồn video trước khi tìm kiếm. Mỗi trial chỉ đọc train/validation. Test chỉ dùng sau khi đã chốt cấu hình của mô hình đó; không chọn lại tham số từ kết quả test.

- Thư mục pose: `D:/fall-detection-main/data/poses/urfd_all_s10`.
- Số mẫu: `{'train': 387, 'val': 97, 'test': 126}`; seed: `42`.
- Số group: `{'train': 46, 'val': 13, 'test': 11}`; giao group giữa các tập bằng 0.
- Nhãn: `fall=0`, `no_fall=1`; giữ mọi cửa sổ, không undersample lớp không ngã.
- Cửa sổ 100 khung nguồn, stride 10, nhãn `down` (đang ngã hoặc nằm sau ngã).
- Ngân sách mỗi trial: tối đa 120 epoch; dừng sớm sau 25 epoch không tăng balanced accuracy validation.
- Thiết bị: `cpu`; PyTorch `2.4.1+cpu`; CPU threads `2`.
- Không fine-tune bộ ước lượng pose.
- Metadata trích pose: `{"dataset": "URFD", "cameras": [0], "source": "RGB half of original MP4", "source_size": [320, 240], "weights": "yolo11n-pose.pt", "weights_sha256": "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0", "imgsz": 640, "frame_step": 1, "resize_width": 0, "window": 100, "stride": 10, "fall_rule": "down", "balanced": false, "n_videos": 70, "n_windows": 610}`.

## Tham số chung

| Tham số | Giá trị |
|---|---|
| Input | 100 × 36; BODY15 × (x,y) + 6 đặc trưng |
| Đặc trưng thêm | hip_y, hip_vy, neck_vy, aspect, torso (sin/cos) |
| Chuẩn hóa | RP, rp_size=[640,480], rp_scale=true |
| Confidence / nội suy | conf_thr=0.3; use_conf=false; interpolate=false |
| Augmentation train | noise_std=0.005; flip_prob=0; crop_min=1.0 |
| Optimizer / loss | Adam / CrossEntropyLoss có trọng số lớp tính từ train |
| Batch / weight decay / gradient clip | 64 / 0.0001 / 1.0 |
| Cache tiền xử lý | data.cache_preprocess=true; chỉ cache phần xác định, nhiễu được sinh mới mỗi lượt lấy mẫu |
| Chia tập | test_size=0.2; val_size=0.2 của phần còn lại; group_split=true |
| Tỷ lệ xấp xỉ | 64% train, 16% validation, 20% test; xem số mẫu thực tế ở trên |

Chuẩn hóa, bộ khớp và augmentation giống nhau cho mọi mô hình. Với RNN/LSTM/GRU dùng layers=1, bidirectional=false. Dropout được đặt sau trạng thái cuối và trước Linear theo lớp RecurrentClassifier của dự án; không phải recurrent dropout giữa các bước thời gian.

## Cấu hình đã chọn

| Model | Kiến trúc | LR | Tham số học | Epoch tốt nhất / đã chạy | Validation BA | Test BA | Test sens | Test spec | Test acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rnn | `{"hidden": 64, "dropout": 0.1}` | 0.001 | 6,658 | 13 / 38 | 100.00% | 82.57% | 84.62% | 80.53% | 80.95% |
| lstm | `{"hidden": 64, "dropout": 0.2}` | 0.001 | 26,242 | 35 / 60 | 100.00% | 88.77% | 84.62% | 92.92% | 92.06% |
| gru | `{"hidden": 64, "dropout": 0.1}` | 0.001 | 19,714 | 18 / 43 | 100.00% | 83.02% | 84.62% | 81.42% | 81.75% |
| stacked_lstm | `{"hidden": [32, 64], "dense": [32], "dropout": 0.2}` | 0.001 | 36,194 | 27 / 52 | 100.00% | 89.52% | 92.31% | 86.73% | 87.30% |
| transformer | `{"d_model": 32, "nhead": 2, "num_layers": 2, "dim_ff": 64, "dropout": 0.2}` | 0.001 | 23,842 | 40 / 65 | 100.00% | 89.07% | 92.31% | 85.84% | 86.51% |
| tcn | `{"channels": 32, "kernel": 5, "layers": 3, "dropout": 0.1}` | 0.0003 | 16,418 | 9 / 34 | 100.00% | 96.02% | 100.00% | 92.04% | 92.86% |

Epoch là epoch của checkpoint tốt nhất, không phải mọi mô hình đều chạy hết ngân sách. Checkpoint dùng để test giữ nguyên trọng số đã chọn bằng validation, chưa refit trên train+validation.

## So sánh precision, recall và F1-score

Cùng 126 cửa sổ test, gồm 13 fall và 113 no_fall. Mọi mô hình dùng cùng split theo video. Đơn vị: %.

### Riêng lớp ngã (fall)

| Model | Precision fall | Recall fall | F1-score fall |
|---|---:|---:|---:|
| RNN | 33.33 | 84.62 | 47.83 |
| LSTM | 57.89 | 84.62 | 68.75 |
| GRU | 34.38 | 84.62 | 48.89 |
| Stacked LSTM | 44.44 | 92.31 | 60.00 |
| Transformer | 42.86 | 92.31 | 58.54 |
| TCN | 59.09 | 100.00 | 74.29 |

Precision fall đo tỷ lệ cảnh báo ngã thực sự đúng; recall fall đo tỷ lệ mẫu ngã được phát hiện; F1-score là trung bình điều hòa của precision và recall. Đây là các chỉ số trực tiếp cho nhiệm vụ phát hiện ngã.

### Trung bình có trọng số theo số mẫu (weighted)

| Model | Precision weighted | Recall weighted | F1-score weighted |
|---|---:|---:|---:|
| RNN | 91.19 | 80.95 | 84.17 |
| LSTM | 93.98 | 92.06 | 92.70 |
| GRU | 91.32 | 81.75 | 84.76 |
| Stacked LSTM | 93.36 | 87.30 | 89.10 |
| Transformer | 93.19 | 86.51 | 88.50 |
| TCN | 95.78 | 92.86 | 93.63 |

TCN đứng đầu cả ba chỉ số trong đợt này. Tuy nhiên precision riêng lớp fall chỉ 59.09%: 13/22 cảnh báo ngã là đúng, 9 cảnh báo là báo nhầm. Recall 100% tương ứng 13/13 cửa sổ ngã; chưa chứng minh không bỏ sót khi triển khai. Weighted F1 93.63% cao hơn nhiều fall F1 74.29% do lớp no_fall chiếm 113/126 mẫu.

Các bảng trên so sánh 6 cấu hình được chọn sau tìm kiếm. Chưa phải đối chiếu trước/sau tối ưu trên cùng điều kiện: checkpoint GRU cũ dùng 424 cửa sổ và chia theo cửa sổ, nên không dùng chênh lệch precision/recall/F1 với đợt mới để kết luận tăng hay giảm hiệu năng.

## Kích thước mạng trước và sau

Đếm lại kiến trúc tham chiếu trong configs/default.yaml với cùng input 100 × 36 và hai lớp. Đây là so sánh số tham số, không phải kết quả accuracy trước/sau huấn luyện.

| Model | Tham số tham chiếu | Tham số được chọn | Giảm |
|---|---:|---:|---:|
| rnn | 282,626 | 6,658 | 97.6% |
| lstm | 1,127,426 | 26,242 | 97.7% |
| gru | 845,826 | 19,714 | 97.7% |
| stacked_lstm | 61,714 | 36,194 | 41.4% |
| transformer | 226,114 | 23,842 | 89.5% |
| tcn | 53,314 | 16,418 | 69.2% |

## Toàn bộ cấu hình đã thử

| Model | Trial | Kiến trúc | LR | Validation BA | Validation F1 | Epoch tốt nhất | Tham số |
|---|---|---|---:|---:|---:|---:|---:|
| rnn | c00 | `{"hidden": 64, "dropout": 0.1}` | 0.001 | 100.00% | 100.00% | 13 | 6,658 |
| rnn | c01 | `{"hidden": 128, "dropout": 0.1}` | 0.001 | 100.00% | 100.00% | 22 | 21,506 |
| rnn | c02 | `{"hidden": 64, "dropout": 0.1}` | 0.0003 | 100.00% | 100.00% | 32 | 6,658 |
| lstm | c00 | `{"hidden": 64, "dropout": 0.2}` | 0.001 | 100.00% | 100.00% | 35 | 26,242 |
| lstm | c01 | `{"hidden": 128, "dropout": 0.2}` | 0.001 | 100.00% | 100.00% | 32 | 85,250 |
| lstm | c02 | `{"hidden": 256, "dropout": 0.2}` | 0.0003 | 100.00% | 100.00% | 21 | 301,570 |
| gru | c00 | `{"hidden": 64, "dropout": 0.1}` | 0.001 | 100.00% | 100.00% | 18 | 19,714 |
| gru | c01 | `{"hidden": 128, "dropout": 0.1}` | 0.001 | 100.00% | 100.00% | 21 | 64,002 |
| gru | c02 | `{"hidden": 128, "dropout": 0.1}` | 0.0003 | 100.00% | 100.00% | 26 | 64,002 |
| stacked_lstm | c00 | `{"hidden": [32, 64, 32], "dense": [64, 32], "dropout": 0.2}` | 0.001 | 100.00% | 100.00% | 29 | 50,850 |
| stacked_lstm | c01 | `{"hidden": [32, 64], "dense": [32], "dropout": 0.2}` | 0.001 | 100.00% | 100.00% | 27 | 36,194 |
| stacked_lstm | c02 | `{"hidden": [32, 64, 32], "dense": [128, 64, 32, 16], "dropout": 0.3}` | 0.001 | 100.00% | 100.00% | 43 | 61,714 |
| transformer | c00 | `{"d_model": 64, "nhead": 4, "num_layers": 2, "dim_ff": 128, "dropout": 0.2}` | 0.0003 | 100.00% | 100.00% | 25 | 84,546 |
| transformer | c01 | `{"d_model": 32, "nhead": 2, "num_layers": 2, "dim_ff": 64, "dropout": 0.2}` | 0.001 | 100.00% | 100.00% | 40 | 23,842 |
| transformer | c02 | `{"d_model": 64, "nhead": 1, "num_layers": 4, "dim_ff": 256, "dropout": 0.3}` | 0.001 | 100.00% | 100.00% | 25 | 226,114 |
| tcn | c00 | `{"channels": 32, "kernel": 5, "layers": 4, "dropout": 0.2}` | 0.001 | 100.00% | 100.00% | 9 | 21,634 |
| tcn | c01 | `{"channels": 64, "kernel": 5, "layers": 3, "dropout": 0.2}` | 0.001 | 100.00% | 100.00% | 6 | 53,314 |
| tcn | c02 | `{"channels": 32, "kernel": 5, "layers": 3, "dropout": 0.1}` | 0.0003 | 100.00% | 100.00% | 9 | 16,418 |

## Cách sử dụng

Chạy từ thư mục gốc dự án trong PowerShell:

```powershell
.\.venv\Scripts\python.exe -u scripts/optimize_models.py --pose-dir data/poses/urfd_all_s10
```

Lệnh trên tự dùng lại trial hoàn tất nếu manifest và cấu hình trùng khớp. Muốn thí nghiệm độc lập, chỉ định thư mục `--out` mới. Đổi dữ liệu cần chạy một đợt tìm kiếm mới.

### rnn

Cấu hình: `D:/fall-detection-main/configs/optimized/rnn.yaml`. Checkpoint và metrics: `runs/tuning_20261119/final/rnn`.

```powershell
.\.venv\Scripts\python.exe -m falldet.evaluate --run "runs/tuning_20261119/final/rnn"
.\.venv\Scripts\python.exe -m falldet.train --config "D:/fall-detection-main/configs/optimized/rnn.yaml" --out runs/retrain_rnn
```

### lstm

Cấu hình: `D:/fall-detection-main/configs/optimized/lstm.yaml`. Checkpoint và metrics: `runs/tuning_20261119/final/lstm`.

```powershell
.\.venv\Scripts\python.exe -m falldet.evaluate --run "runs/tuning_20261119/final/lstm"
.\.venv\Scripts\python.exe -m falldet.train --config "D:/fall-detection-main/configs/optimized/lstm.yaml" --out runs/retrain_lstm
```

### gru

Cấu hình: `D:/fall-detection-main/configs/optimized/gru.yaml`. Checkpoint và metrics: `runs/tuning_20261119/final/gru`.

```powershell
.\.venv\Scripts\python.exe -m falldet.evaluate --run "runs/tuning_20261119/final/gru"
.\.venv\Scripts\python.exe -m falldet.train --config "D:/fall-detection-main/configs/optimized/gru.yaml" --out runs/retrain_gru
```

### stacked_lstm

Cấu hình: `D:/fall-detection-main/configs/optimized/stacked_lstm.yaml`. Checkpoint và metrics: `runs/tuning_20261119/final/stacked_lstm`.

```powershell
.\.venv\Scripts\python.exe -m falldet.evaluate --run "runs/tuning_20261119/final/stacked_lstm"
.\.venv\Scripts\python.exe -m falldet.train --config "D:/fall-detection-main/configs/optimized/stacked_lstm.yaml" --out runs/retrain_stacked_lstm
```

### transformer

Cấu hình: `D:/fall-detection-main/configs/optimized/transformer.yaml`. Checkpoint và metrics: `runs/tuning_20261119/final/transformer`.

```powershell
.\.venv\Scripts\python.exe -m falldet.evaluate --run "runs/tuning_20261119/final/transformer"
.\.venv\Scripts\python.exe -m falldet.train --config "D:/fall-detection-main/configs/optimized/transformer.yaml" --out runs/retrain_transformer
```

### tcn

Cấu hình: `D:/fall-detection-main/configs/optimized/tcn.yaml`. Checkpoint và metrics: `runs/tuning_20261119/final/tcn`.

```powershell
.\.venv\Scripts\python.exe -m falldet.evaluate --run "runs/tuning_20261119/final/tcn"
.\.venv\Scripts\python.exe -m falldet.train --config "D:/fall-detection-main/configs/optimized/tcn.yaml" --out runs/retrain_tcn
```

## Giới hạn và cách diễn giải

- Một split theo video, một seed; kết quả test còn dao động do số video ngã ít. Cần nested cross-validation hoặc một tập ngoài độc lập để đánh giá vững hơn.
- Không so trực tiếp kết quả này với checkpoint cũ 95.05% trên 424 cửa sổ hai camera chia theo cửa sổ. Dữ liệu, pose và giao thức chia khác nhau.
- Các số trong BAO_CAO.md là lịch sử, không được tái sử dụng làm số đo của đợt này.
- Không khẳng định từng thay đổi nhỏ (dropout, width, learning rate) riêng lẻ là nguyên nhân cải thiện: một số trial thay nhiều tham số cùng lúc.
- TCN dùng padding đối xứng và pooling; không phải TCN causal. Transformer và mạng chuỗi phân loại cửa sổ đã quan sát; chưa đo độ trễ sự kiện hoặc báo nhầm/giờ.
- Chỉ điều chỉnh 6 bộ phân loại hai lớp. Cấu hình Juraev bốn lớp và checkpoint webcam cũ được giữ nguyên.

## Kiểm tra mã huấn luyện

Các test mới kiểm tra chọn checkpoint theo balanced accuracy, dừng sớm, bắt buộc có validation, tham số không hợp lệ, giữ mặc định weighted F1, cache khớp cả dữ liệu lẫn trạng thái RNG, và không dùng lại file pose ghi dở. Bộ smoke test cũ có một ca `test_juraev_training_end_to_end[stacked_lstm]` không đạt ngưỡng accuracy > 0.5 trên dữ liệu giả bốn lớp (đạt 0.4286). Chạy lại vòng train gốc cũng cho cùng lỗi; log đối chiếu ở `runs/tuning_baseline_test.log`. Ca này không phải kết quả URFD hai lớp ở trên.

## Nguồn và dữ liệu kiểm chứng

- Manifest, hashes dữ liệu và split: `runs/tuning_20261119/manifest.json`, `split.json`.
- Cấu hình/training history của mọi trial: `runs/tuning_20261119/search/`.
- Kết quả được chọn: `runs/tuning_20261119/summary.json` và `final/`.
- Mã kiến trúc và vòng train: `falldet/models.py`, `falldet/train.py`.
- [PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html): dropout tích hợp áp dụng giữa các tầng, trừ tầng cuối.
- [PyTorch TransformerEncoderLayer](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html): ý nghĩa d_model, nhead, dim_feedforward, dropout.

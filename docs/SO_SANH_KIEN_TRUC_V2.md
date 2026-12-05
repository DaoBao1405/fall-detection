# So sánh kiến trúc hiện tại và kiến trúc V2 sau huấn luyện lại

Ngày bắt đầu: 2026-11-19T14:22:10+07:00. Hoàn tất 30/30 cặp model/fold; checkpoint cuối 6/6.

## Giao thức so sánh

- Cùng 610 cửa sổ URFD camera 0 (66 fall, 544 no_fall), input 100 × 36; pose YOLO11n và đặc trưng giữ nguyên so với đợt trước.
- 5 outer folds StratifiedGroupKFold theo video, seed 1729. Mỗi cửa sổ làm test một lần. Trong từng outer-train, giữ lại khoảng 20% theo group làm validation.
- Baseline là kiến trúc/cấu hình đã chọn ở đợt trước trong configs/optimized, được train lại từ đầu với cùng split và tiêu chí checkpoint với V2. Không tái sử dụng trọng số cũ để so sánh.
- Mỗi model/fold train 3 nhánh: baseline; chỉ đổi kiến trúc (architecture); kiến trúc + một cấu hình tham số/AdamW khác (tuned). Tổng 90 lượt nếu chạy 5 folds, cộng 6 lượt tạo checkpoint cuối.
- Tối đa 100 epoch/lượt; patience 20 tính theo F1 fall. Khi F1 bằng nhau, lưu checkpoint có validation cross-entropy không trọng số thấp hơn; việc giảm loss khi F1 không đổi không kéo dài patience.
- V2 được chọn giữa architecture/tuned bằng F1 fall sau hiệu chỉnh ngưỡng trên validation, hòa thì loss thấp hơn rồi ít tham số hơn. Lựa chọn được lưu trước khi chạy outer-test.
- Ngưỡng chỉ tìm trên validation: tối đa F1 fall trong các ngưỡng có recall ≥ 90%. Baseline được hiệu chỉnh bằng cùng quy tắc. Recall trên test không được bảo đảm đạt mức validation.
- Giữ nguyên bảng ngưỡng 0.5 để tách hiệu ứng kiến trúc/tham số khỏi hiệu ứng hiệu chỉnh ngưỡng.
- P/R/F1 dưới đây là riêng lớp fall, không phải weighted average; đơn vị %; cộng gộp dự đoán outer-test.

## So sánh trực tiếp tại ngưỡng 0.5

| Model | Folds | Baseline P / R / F1 | Chỉ đổi kiến trúc P / R / F1 | V2 được chọn P / R / F1 | Δ F1 V2 (điểm %) |
|---|---:|---:|---:|---:|---:|
| rnn | 5 | 68.06 / 74.24 / 71.01 | 56.38 / 80.30 / 66.25 | 57.89 / 83.33 / 68.32 | -2.69 |
| lstm | 5 | 67.09 / 80.30 / 73.10 | 76.56 / 74.24 / 75.38 | 76.56 / 74.24 / 75.38 | +2.28 |
| gru | 5 | 61.54 / 84.85 / 71.34 | 65.06 / 81.82 / 72.48 | 63.22 / 83.33 / 71.90 | +0.56 |
| stacked_lstm | 5 | 64.38 / 71.21 / 67.63 | 69.44 / 75.76 / 72.46 | 69.44 / 75.76 / 72.46 | +4.84 |
| transformer | 5 | 71.62 / 80.30 / 75.71 | 70.59 / 72.73 / 71.64 | 71.64 / 72.73 / 72.18 | -3.53 |
| tcn | 5 | 72.46 / 75.76 / 74.07 | 57.47 / 75.76 / 65.36 | 65.06 / 81.82 / 72.48 | -1.59 |

## Sau hiệu chỉnh ngưỡng bằng validation

| Model | Baseline P / R / F1 | V2 P / R / F1 | Δ F1 (điểm %) | V2 bỏ sót / báo nhầm |
|---|---:|---:|---:|---:|
| rnn | 30.77 / 72.73 / 43.24 | 55.91 / 78.79 / 65.41 | +22.17 | 14 / 41 |
| lstm | 74.24 / 74.24 / 74.24 | 73.53 / 75.76 / 74.63 | +0.38 | 16 / 18 |
| gru | 57.50 / 69.70 / 63.01 | 59.77 / 78.79 / 67.97 | +4.96 | 14 / 35 |
| stacked_lstm | 55.17 / 72.73 / 62.75 | 59.04 / 74.24 / 65.77 | +3.03 | 17 / 34 |
| transformer | 36.73 / 81.82 / 50.70 | 53.93 / 72.73 / 61.94 | +11.23 | 18 / 41 |
| tcn | 73.13 / 74.24 / 73.68 | 53.68 / 77.27 / 63.35 | -10.33 | 15 / 44 |

Δ dương là tăng, âm là giảm. Không loại những kết quả V2 kém hơn baseline. Các ô của một model chỉ dùng các fold đã hoàn tất của chính model đó; đợi đủ 5 folds mới kết luận.

## Chỉ số weighted sau hiệu chỉnh ngưỡng

Trung bình theo số mẫu của hai lớp; không thay thế P/R/F1 riêng lớp fall ở trên.

| Model | Baseline precision / recall / F1 | V2 precision / recall / F1 |
|---|---:|---:|
| rnn | 88.97 / 79.34 / 82.60 | 92.82 / 90.98 / 91.63 |
| lstm | 94.43 / 94.43 / 94.43 | 94.50 / 94.43 / 94.46 |
| gru | 92.04 / 91.15 / 91.51 | 93.26 / 91.97 / 92.44 |
| stacked_lstm | 92.08 / 90.66 / 91.21 | 92.69 / 91.64 / 92.05 |
| transformer | 90.84 / 82.79 / 85.37 | 91.93 / 90.33 / 90.94 |
| tcn | 94.30 / 94.26 / 94.28 | 92.39 / 90.33 / 91.07 |

## Các thay đổi kiến trúc

| Model | Architecture | Tuned bổ sung |
|---|---|---|
| RNN | Last + mean + max pooling, LayerNorm, khởi tạo recurrent orthogonal | Hidden 128, dropout 0.2, AdamW |
| LSTM | Mean/max pooling, LayerNorm, khởi tạo cổng quên bias=1 | Hai tầng 64, AdamW |
| GRU | Attention theo thời gian, LayerNorm, khởi tạo recurrent orthogonal | BiGRU-64, dropout 0.2, AdamW |
| Stacked LSTM | Residual có projection, LayerNorm, mean/max pooling | [64,64], dense [32], AdamW |
| Transformer | Mean pooling, khởi tạo riêng các encoder layers | d_model=64, 4 heads, FF=128, AdamW |
| TCN | Residual hai convolution/block, LayerNorm theo kênh, 3 block | 4 block dilation 1/2/4/8, AdamW |

TCN tuned kernel=5 có receptive field 121 khung; baseline 3 convolution có receptive field 29 khung. Đây là phạm vi của đặc trưng cục bộ, cả hai mạng đều pooling trên toàn cửa sổ. Có tùy chọn causal với LayerNorm theo từng khung, nhưng đợt này dùng phân loại toàn cửa sổ, causal=false.

## Cấu hình và checkpoint cuối

Chọn architecture/tuned theo validation trung bình qua 5 folds, không theo outer-test. Sau đó train lại với một split train/validation theo video trên 610 cửa sổ, seed 31415; hiệu chỉnh ngưỡng từ validation của chính checkpoint đó. Checkpoint cuối không có test độc lập; các chỉ số so sánh ở trên thuộc outer CV, không phải điểm số đo lại của checkpoint cuối.

| Model | Nhánh | Kiến trúc | LR / optimizer / WD | Tham số | Epoch tốt nhất | Ngưỡng |
|---|---|---|---|---:|---:|---:|
| rnn | architecture | `{"hidden": 64, "dropout": 0.1, "pooling": "last_meanmax", "layer_norm": true, "init_weights": true}` | 0.001 / adam / 0.0001 | 7,298 | 39 | 0.0035 |
| lstm | architecture | `{"hidden": 64, "dropout": 0.2, "pooling": "meanmax", "layer_norm": true, "init_weights": true}` | 0.001 / adam / 0.0001 | 26,626 | 10 | 0.0274 |
| gru | architecture | `{"hidden": 64, "dropout": 0.1, "pooling": "attention", "layer_norm": true, "init_weights": true}` | 0.001 / adam / 0.0001 | 19,907 | 21 | 0.0490 |
| stacked_lstm | architecture | `{"hidden": [32, 64], "dense": [32], "dropout": 0.2, "residual": true, "layer_norm": true, "pooling": "meanmax", "init_weights": true}` | 0.001 / adam / 0.0001 | 41,730 | 34 | 0.7864 |
| transformer | architecture | `{"d_model": 32, "nhead": 2, "num_layers": 2, "dim_ff": 64, "dropout": 0.2, "pooling": "mean", "independent_init": true}` | 0.001 / adam / 0.0001 | 23,778 | 4 | 0.5234 |
| tcn | tuned | `{"channels": 32, "kernel": 5, "layers": 4, "dropout": 0.2, "residual": true, "norm": "layer"}` | 0.001 / adamw / 0.001 | 43,682 | 55 | 0.0031 |

Các cấu hình đầy đủ lưu tại `configs/architecture_v2/`; checkpoint cuối tại `runs/architecture_v2_20261119/final/<model>/best.pt`. Khi evaluate, metadata decision_threshold được dùng tự động. Đánh giá ngoài cần --pose-dir vì checkpoint cuối không có tập test riêng.

```powershell
.\.venv\Scripts\python.exe -u scripts/compare_architectures.py
.\.venv\Scripts\python.exe -m falldet.evaluate --run runs/architecture_v2_20261119/folds/f0/tcn/selected
```

## Kiểm chứng và giới hạn

- Manifest chứa hashes mã/dữ liệu, phiên bản thư viện, cấu hình và toàn bộ split. Resume chỉ khi manifest khớp.
- Mỗi trial training có test=[]; outer-test chỉ dùng sau khi ghi lựa chọn và ngưỡng validation.
- Checkpoint cũ đã được kiểm tra cho logits giống từng giá trị sau cập nhật models.py.
- Chỉ có một bộ dữ liệu dàn dựng, 70 chuỗi video; cửa sổ chồng nhau không phải 610 sự kiện độc lập. Không chia theo người do thiếu ID người trong pipeline URFD này.
- Dữ liệu này đã được xem ở các đợt nghiên cứu trước. CV là đối chiếu thực nghiệm nội bộ; cần một bộ ngoài độc lập để xác nhận khả năng tổng quát hóa.
- Không khẳng định mọi thay đổi kiến trúc sẽ tăng chỉ số; so sánh architecture tách khỏi tuned nhưng architecture vẫn gồm một nhóm thay đổi (pooling, normalization, initialization...).

Kết quả máy đọc: `runs/architecture_v2_20261119/summary.json`; dự đoán từng mẫu, lựa chọn và checkpoint theo fold trong `folds/`; tất cả lịch sử train và validation trong `trials/`.

## Kiểm tra sau huấn luyện

- Toàn bộ pytest: 56 passed, 1 failed. Ca lỗi là test_juraev_training_end_to_end[stacked_lstm] trên dữ liệu giả bốn lớp, đã tái hiện ở vòng train gốc; log: runs/architecture_v2_tests.log và runs/tuning_baseline_test.log.
- Đã nạp 6 checkpoint đợt trước bằng models.py mới và đối chiếu logits với mã models.py gốc: khớp từng giá trị (rtol=0, atol=0).
- Pipeline V2 đã chạy hết trên dữ liệu giả: 2 outer folds, 36 trial và 6 checkpoint cuối, mỗi lượt 1 epoch; số liệu giả không được đưa vào bảng thực nghiệm URFD.
- Đối chiếu độc lập bằng sklearn: đủ 90 trial, 30 cặp model/fold, 6 checkpoint cuối; mỗi model có 610 dự đoán test duy nhất. Đã kiểm tra hash mã/dữ liệu, split theo video, lựa chọn bằng validation; nạp lại 60 checkpoint CV và 6 checkpoint cuối để tái tạo xác suất, ngưỡng và chỉ số đã báo cáo. Log: runs/architecture_v2_verification.log.
- CLI falldet.evaluate tự lấy ngưỡng checkpoint và tái tạo chính xác toàn bộ chỉ số test của TCN fold 0; log: runs/architecture_v2_evaluate_check.log. Cú pháp AST hợp lệ cho 27 file Python trong falldet/scripts/tests.

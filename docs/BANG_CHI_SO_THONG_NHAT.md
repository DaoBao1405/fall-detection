# Bảng chỉ số thống nhất: cùng ngưỡng, rõ phạm vi đánh giá

Tất cả dùng ngưỡng 0.5. Precision/Recall/F1 riêng lớp fall; Accuracy trên hai lớp. Không sử dụng ngưỡng hiệu chỉnh trong bảng này.

## Cách đọc

- Train/Validation/Test fold 0: cùng một checkpoint cho mỗi phương án; 388/96/126 cửa sổ, không giao group video.
- Test gộp 5 fold: nối dự đoán test từ 5 checkpoint thuộc 5 fold; tổng 610 cửa sổ, mỗi cửa sổ làm test đúng một lần. Không phải một checkpoint được test trên 610 mẫu.
- Precision/Recall/F1 gộp được tính lại từ toàn bộ dự đoán, không phải lấy trung bình cộng các tỷ lệ từng fold.
- Không dùng một fold để kết luận model nào tốt nhất trên toàn bộ 5 folds.
- Toàn bộ cửa sổ đến từ 70 video; test URFD này đã được xem qua các đợt nghiên cứu trước, chưa có test ngoài độc lập.

## Chỉ số

| Model | Phạm vi | Số cửa sổ | Precision fall | Recall fall | F1 fall | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| LSTM tối ưu | Train fold 0 | 388 | 97.56% | 95.24% | 96.39% | 99.23% |
| LSTM tối ưu | Validation fold 0 | 96 | 100.00% | 72.73% | 84.21% | 96.88% |
| LSTM tối ưu | Test fold 0 | 126 | 75.00% | 92.31% | 82.76% | 96.03% |
| LSTM tối ưu | Test gộp 5 fold | 610 | 77.27% | 77.27% | 77.27% | 95.08% |
| Transformer gốc | Train fold 0 | 388 | 78.57% | 78.57% | 78.57% | 95.36% |
| Transformer gốc | Validation fold 0 | 96 | 77.78% | 63.64% | 70.00% | 93.75% |
| Transformer gốc | Test fold 0 | 126 | 56.25% | 69.23% | 62.07% | 91.27% |
| Transformer gốc | Test gộp 5 fold | 610 | 71.62% | 80.30% | 75.71% | 94.43% |
| Transformer tối ưu mới | Train fold 0 | 388 | 97.44% | 90.48% | 93.83% | 98.71% |
| Transformer tối ưu mới | Validation fold 0 | 96 | 81.82% | 81.82% | 81.82% | 95.83% |
| Transformer tối ưu mới | Test fold 0 | 126 | 52.94% | 69.23% | 60.00% | 90.48% |
| Transformer tối ưu mới | Test gộp 5 fold | 610 | 72.31% | 71.21% | 71.76% | 93.93% |

## Nguồn đối chiếu

- `runs/lstm_transformer_train_valid_test_20261119.json`: nạp lại checkpoint fold 0 của LSTM tối ưu và Transformer gốc; kèm test gộp.
- `runs/generalization_diagnostic_20261119.json`: Transformer tối ưu mới, nạp lại checkpoint fold 0; kèm test gộp.
- `runs/lstm_nested_20261119/summary.json` và `runs/transformer_nested_20261119/summary.json`: các kết quả gộp 5 fold.

## Đối chiếu trực tiếp với kết quả đã lưu

- LSTM tối ưu: test fold 0 và test gộp khớp chính xác với evaluation/summary gốc.
- Transformer gốc: test fold 0 và test gộp khớp chính xác với evaluation/summary gốc.
- Transformer tối ưu mới: test fold 0 và test gộp khớp chính xác với evaluation/summary gốc.

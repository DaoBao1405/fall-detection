# So sánh LSTM Transformer và TCN để chọn model webcam

Cập nhật ngày 20/11/2026. Nên thử **LSTM tối ưu** trước khi huấn luyện thêm:
checkpoint LSTM đang lưu có kết quả test fold 0 tốt hơn Transformer về cả
Precision, Recall, F1 và Accuracy. Cần tiếp tục sửa cách xử lý mất dấu người
vì cả ba model cùng dùng YOLO pose và cùng chịu ảnh hưởng từ đầu vào thiếu khớp.
Đây là lựa chọn để thử nghiệm, không phải kết luận LSTM đã tốt hơn trên webcam.

## Các checkpoint thực tế đang lưu cho webcam

Tất cả dùng ngưỡng fall **0,5**, cùng test fold 0 gồm **126 cửa sổ**:
13 fall và 113 no_fall. P/R/F1 tính riêng lớp fall; Accuracy tính cả hai lớp.
Đây là kết quả đánh giá classifier trên URFD, chưa bao gồm cơ chế hai lần
liên tiếp và cảnh báo giữ 3 giây của ứng dụng webcam.

| Model | Precision fall | Recall fall | F1 fall | Accuracy | TP | FN | FP | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM tối ưu | 75,00% | 92,31% | 82,76% | 96,03% | 12 | 1 | 4 | 109 |
| Transformer gốc | 56,25% | 69,23% | 62,07% | 91,27% | 9 | 4 | 7 | 106 |
| TCN gốc | 50,00% | 92,31% | 64,86% | 89,68% | 12 | 1 | 12 | 101 |

TP = phát hiện đúng fall; FN = bỏ sót fall; FP = báo nhầm no_fall;
TN = nhận đúng no_fall. Đơn vị là cửa sổ dữ liệu, không phải số người hoặc
số sự kiện ngã độc lập. Chênh lệch một mẫu fall ở tập này tương ứng khoảng
7,69 điểm phần trăm Recall.

LSTM phát hiện 12/13 mẫu fall như TCN nhưng báo nhầm 4 mẫu thay vì 12.
Transformer phát hiện 9/13 mẫu fall và báo nhầm 7 mẫu. Vì vậy LSTM là ứng
viên nên thử tiếp trong số ba checkpoint cụ thể này; kết quả một fold nhỏ
không bảo đảm thứ hạng trên người và góc webcam mới.

## Kết quả test gộp năm fold

610 cửa sổ: 66 fall và 544 no_fall. Mỗi mẫu xuất hiện ở outer test một lần,
group theo video. Mỗi dòng tổng hợp năm checkpoint; không phải điểm của
một file model đang chạy webcam. LSTM chọn cấu hình bằng inner validation
riêng từng fold, còn hai baseline giữ cấu hình giữa các fold.

| Model | Precision fall | Recall fall | F1 fall | Accuracy | TP | FN | FP | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM tối ưu | 77,27% | 77,27% | 77,27% | 95,08% | 51 | 15 | 15 | 529 |
| Transformer gốc | 71,62% | 80,30% | 75,71% | 94,43% | 53 | 13 | 21 | 523 |
| TCN gốc | 72,46% | 75,76% | 74,07% | 94,26% | 50 | 16 | 19 | 525 |

Ở cùng ngưỡng 0,5, LSTM có Precision, F1 và Accuracy cao nhất trong ba
phương án này; Transformer có Recall cao nhất. LSTM không thắng mọi tiêu chí.
Kết quả URFD đã được xem trong nhiều vòng thử nghiệm, nên cần bộ thực tế
độc lập để đánh giá khả năng tổng quát hóa.

TCN gốc sau hiệu chỉnh ngưỡng riêng bằng validation từng fold từng đạt test
gộp P=82,76%, R=72,73%, F1=77,42%, Accuracy=95,41%. Đây là cấu hình ngưỡng
khác với 0,5 trong hai bảng trên. Ngưỡng fold 0 là khoảng 0,691105; các ngưỡng
khác nhau giữa năm fold. Không dùng kết quả đó làm điểm của webcam TCN ngưỡng 0,5.

## Train validation và test của cùng checkpoint fold 0

Ngưỡng 0,5; Precision, Recall và F1 tính riêng lớp fall. Nguồn đối chiếu:
[Thông số và chỉ số ba model](D:/fall-detection-main/docs/THONG_SO_LSTM_TRANSFORMER_TCN.md).

| Model | Tập | Precision | Recall | F1 | Accuracy |
|---|---|---:|---:|---:|---:|
| LSTM tối ưu | Train | 97,56% | 95,24% | 96,39% | 99,23% |
| LSTM tối ưu | Validation | 100,00% | 72,73% | 84,21% | 96,88% |
| LSTM tối ưu | Test | 75,00% | 92,31% | 82,76% | 96,03% |
| Transformer gốc | Train | 78,57% | 78,57% | 78,57% | 95,36% |
| Transformer gốc | Validation | 77,78% | 63,64% | 70,00% | 93,75% |
| Transformer gốc | Test | 56,25% | 69,23% | 62,07% | 91,27% |
| TCN gốc | Train | 80,77% | 100,00% | 89,36% | 97,42% |
| TCN gốc | Validation | 90,91% | 90,91% | 90,91% | 97,92% |
| TCN gốc | Test | 50,00% | 92,31% | 64,86% | 89,68% |

## Cấu hình webcam chung để thử công bằng

- Bundle: `webcam_ready/20261120`; checkpoint fold 0 cho từng model.
- YOLO11n-pose, imgsz 640; CPU hai threads.
- Chuỗi 3,3 giây theo thời điểm nhận ảnh, lấy pose gần nhất thành 100 bước.
- Ngưỡng fall 0,5; khoảng dự đoán tối thiểu 0,2 giây, thực tế tùy máy.
- Cần hai lần dự đoán liên tiếp vượt ngưỡng; giữ cảnh báo 3 giây.
- BODY15, 36 đặc trưng; `interpolate=false`, `use_conf=false` cho cả ba.

| Model | Số tham số classifier | File mở webcam |
|---|---:|---|
| LSTM tối ưu | 26,626 | [run_webcam_lstm.cmd](D:/fall-detection-main/run_webcam_lstm.cmd) |
| Transformer gốc | 23,842 | [run_webcam_transformer.cmd](D:/fall-detection-main/run_webcam_transformer.cmd) |
| TCN gốc | 16,418 | [run_webcam_tcn.cmd](D:/fall-detection-main/run_webcam_tcn.cmd) |

Số tham số không đại diện trực tiếp cho FPS cả ứng dụng; cần đo cả YOLO,
classifier và camera. Việc dùng một classifier khác không tự bổ sung các
khớp YOLO đã mất.

## Kết quả webcam để điền sau khi thử có nhãn

Các ô chưa đo không phải bằng 0. Log Transformer vừa chạy có xác suất và
số khớp nhưng không có nhãn thời điểm từng động tác, nên chưa tính được
Precision/Recall/F1 webcam. Chỉ số URFD không thay thế các ô này.

| Model | TP | FN | FP | TN | Precision | Recall | F1 | Accuracy | Độ trễ cảnh báo trung vị |
|---|---:|---:|---:|---:|---|---|---|---|---|
| LSTM tối ưu | — | — | — | — | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
| Transformer gốc | — | — | — | — | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
| TCN gốc | — | — | — | — | Chưa đo | Chưa đo | Chưa đo | Chưa đo | Chưa đo |

Để lựa chọn trên webcam: thử cả ba cùng camera, ánh sáng, vị trí và bộ động
tác. Có thể dùng lại các clip có nhãn để so sánh classifier trên cùng đầu
vào; kiểm thử webcam trực tiếp riêng để đo độ trễ và mất pose. Ghi riêng ca
cúi nhặt đồ, ngồi xổm, nằm chủ động, ngã và che khuất. Mỗi ca có/không cảnh
báo trong khoảng theo dõi 10 giây được chấm một lần; ghi thêm độ trễ từ đầu
động tác. Không tính mỗi lần cập nhật cửa sổ chồng lấn là một lần thử độc lập.
Nếu dùng clip để điều chỉnh model/ngưỡng thì giữ một bộ khác để chốt kết quả.

## Thứ tự xử lý đề xuất

1. Giữ ngưỡng và pipeline hiện tại, thử LSTM trước để xem đổi classifier có
   giảm hai lỗi đang gặp hay không. Mở `run_webcam_lstm.cmd` để chọn LSTM.
2. Bổ sung chất lượng pose và trạng thái mất dấu dùng chung cho cả ba.
   Thiếu khớp không tự động đồng nghĩa với không ngã; không chặn toàn bộ
   cảnh báo chỉ vì người ngã bị che khuất.
3. Khi có các ca thực tế đã gán nhãn, bổ sung cúi/che khuất không ngã và
   ngã có che khuất để huấn luyện, chọn tham số bằng validation riêng.

## Dữ liệu đối chiếu

- Chỉ số và ma trận nhầm lẫn từng checkpoint: `webcam_ready/20261120/models/<model>/metrics.json`.
- Cấu hình và nguồn checkpoint: `webcam_ready/20261120/settings.json`.
- Dữ liệu bảng cùng hash checkpoint: [JSON so sánh](D:/fall-detection-main/runs/so_sanh_3_model_webcam_20261120.json).
- Chẩn đoán phiên webcam: [Log tổng hợp](D:/fall-detection-main/runs/webcam_last_session_diagnostic_20261120.json).
- Cách chạy: [Webcam thời gian thực](D:/fall-detection-main/docs/WEBCAM_THOI_GIAN_THUC.md).

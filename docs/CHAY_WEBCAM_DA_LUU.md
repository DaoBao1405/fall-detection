# Chạy webcam bằng các model đã lưu

Đã lưu ngày 19/11/2026, cập nhật bộ chạy ngày 20/11/2026. Không cần train lại khi mở webcam.
Chi tiết sửa độ trễ: [Webcam thời gian thực](D:/fall-detection-main/docs/WEBCAM_THOI_GIAN_THUC.md).

## Mở trực tiếp trong thư mục dự án

| File cần mở | Model |
|---|---|
| [run_webcam.cmd](D:/fall-detection-main/run_webcam.cmd) | Mặc định Transformer gốc |
| [run_webcam_transformer.cmd](D:/fall-detection-main/run_webcam_transformer.cmd) | Transformer gốc |
| [run_webcam_lstm.cmd](D:/fall-detection-main/run_webcam_lstm.cmd) | LSTM tối ưu, checkpoint fold 0 |
| [run_webcam_tcn.cmd](D:/fall-detection-main/run_webcam_tcn.cmd) | TCN gốc |
| [check_webcam_models.cmd](D:/fall-detection-main/check_webcam_models.cmd) | Kiểm tra file/model, không mở camera |

Chờ dòng `Collecting` đủ khoảng 3,3 giây kể từ khi có ảnh camera. Nhấn **Q** hoặc **Esc** trong cửa sổ camera để thoát.

Nếu camera chính không mở được, đóng ứng dụng đang dùng camera rồi thử camera số 1 từ PowerShell:

```powershell
.\run_webcam_transformer.cmd --source 1
```

## Tham số đã cố định

- Camera mặc định: 0; thiết bị tính toán: CPU; 2 threads.
- Pose: YOLO11n-pose đã sao chép vào bộ lưu, input detector 640.
- Classifier: input 100 × 36, BODY15 (x,y) và 6 đặc trưng bổ sung; preprocessing lấy từ chính checkpoint.
- Ngưỡng fall: **0.5 cho cả ba model**, khớp bảng so sánh cùng ngưỡng. Đã ghi vào cả checkpoint, YAML và settings.
- Webcam dự đoán cách nhau tối thiểu 0,2 giây, tùy tốc độ CPU. Cảnh báo sau 2 lần dự đoán liên tiếp có xác suất fall >= 0.5; giữ thông báo 3 giây.
- Cửa sổ webcam tính theo **3,3 giây thời gian nhận ảnh**, lấy pose gần mốc thời gian nhất thành 100 bước đầu vào; không khôi phục chi tiết chuyển động bị bỏ lỡ khi FPS thấp.
- Mặc định không ghi video. Muốn ghi rõ ràng bằng lệnh:

```powershell
.\run_webcam_transformer.cmd --save runs/webcam_demo.mp4
```

Ngưỡng có thể ghi đè khi chủ động thử nghiệm:

```powershell
.\run_webcam_lstm.cmd --fall-thr 0.5
```

## Bộ file được lưu

Thư mục đang dùng [webcam_ready/20261120](D:/fall-detection-main/webcam_ready/20261120) chứa các trọng số giữ nguyên từ bản 20261119:

- `models/<model>/best.pt`: trọng số và metadata classifier.
- `models/<model>/config.yaml`: kiến trúc/training config, ngưỡng dùng webcam.
- `models/<model>/split.json`, `metrics.json`, `training_history.json`: nguồn dữ liệu và kết quả đối chiếu.
- `pose/yolo11n-pose.pt`: trọng số pose hiện có, không cần tải lại cho lần chạy sau.
- `runtime/falldet/`: bản sao mã suy luận phù hợp với checkpoint.
- `settings.json`: tham số mặc định.
- `manifest.json`: hash file và nguồn checkpoint để phát hiện file bị mất hoặc thay đổi.

Giữ nguyên cả thư mục dự án và `.venv`; bộ chạy đang dùng môi trường Python tại đây. Lệnh cũ được giữ tại [run_webcam_legacy.cmd](D:/fall-detection-main/run_webcam_legacy.cmd).

## Phạm vi chỉ số

Mỗi file webcam là **một checkpoint fold 0**, không phải ensemble 5 fold. Các điểm test gộp trước đó thuộc 5 checkpoint khác nhau.

Tại ngưỡng 0.5, kết quả test riêng của các checkpoint được lưu:

| Model | Precision fall | Recall fall | F1 fall | Accuracy |
|---|---:|---:|---:|---:|
| Transformer gốc fold 0 | 56.25% | 69.23% | 62.07% | 91.27% |
| LSTM tối ưu fold 0 | 75.00% | 92.31% | 82.76% | 96.03% |
| TCN gốc fold 0 | 50.00% | 92.31% | 64.86% | 89.68% |

Đây là chỉ số trên URFD, chưa phải chỉ số đã đo qua webcam của bạn. Các ngưỡng validation khác, gồm TCN fold 0 ở 0.691105, không được dùng mặc định trong bộ chạy này.

## Kiểm tra trước khi lưu

- Cả 3 checkpoint và YOLO đã nạp thành công; trọng số classifier khớp từng tensor với nguồn.
- Chạy evaluate bằng mã suy luận đã lưu tái tạo chính xác chỉ số test của cả 3 checkpoint.
- Lệnh chạy mặc định đã xử lý 110 khung của một video có sẵn, tạo 2 lần dự đoán và thoát thành công. Lượt kiểm tra này đạt khoảng 6.5 FPS trên CPU.
- Đã kiểm tra các nút chạy bằng dry-run và hash của 35 file trong bộ lưu.
- Chưa mở webcam thật. [Biên bản kiểm tra](D:/fall-detection-main/runs/webcam_ready_verification.json).

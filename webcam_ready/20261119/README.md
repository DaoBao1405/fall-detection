# Bộ model webcam lưu ngày 19/11/2026

Mặc định: Transformer gốc, camera 0, CPU, threshold 0.5, YOLO11n-pose imgsz 640.

Mở `run_webcam.cmd` ở thư mục gốc dự án để chạy. Có các file riêng cho LSTM, Transformer và TCN. Nhấn Q hoặc Esc để thoát; chờ đủ 100 khung đã xử lý trước dự đoán.

Hướng dẫn đầy đủ: [CHAY_WEBCAM_DA_LUU.md](../../docs/CHAY_WEBCAM_DA_LUU.md).

Mỗi model là checkpoint fold 0. Điểm test gộp 5 fold không phải điểm riêng của các checkpoint này. `metrics.json` lưu riêng test của checkpoint và số liệu CV tham khảo.

`runtime/falldet` là bản sao mã dùng để suy luận. Riêng demo trong bản sao bổ sung imgsz/threads cố định, khởi động đủ cửa sổ, giới hạn khung cho kiểm tra video và dùng thời gian thực để giữ banner khi chạy webcam. Mã train/model gốc của dự án không bị chỉnh trong bước lưu webcam.

Giữ thư mục dự án và `.venv`. Không cần train lại hoặc tải lại trọng số khi chạy ngày hôm sau.

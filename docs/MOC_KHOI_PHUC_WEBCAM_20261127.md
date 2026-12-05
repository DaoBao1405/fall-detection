# Trạng thái webcam trước sửa chất lượng pose

Mốc cần quay lại khi người dùng yêu cầu khôi phục:
**webcam_before_quality_20261127_145015**.

Thư mục sao lưu:
`D:/fall-detection-main/backups/webcam_before_quality_20261127_145015`.
Có 128 tệp đã sao chép và xác minh SHA256, gồm mã nguồn tự viết, cấu hình,
tài liệu, notebook, các nút chạy và toàn bộ bundle webcam đang hoạt động
kèm trọng số. Dữ liệu huấn luyện và các run lịch sử không bị thay đổi.

## Cấu hình tại mốc

- `run_webcam.cmd` gọi `scripts/launch_realtime_webcam.py`.
- Bundle: `webcam_ready/20261120`.
- Model mặc định: Transformer; phiên được thử gần nhất: LSTM.
- Ngưỡng 0,5; cửa sổ 3,3 giây; dự đoán tối thiểu mỗi 0,2 giây.
- Cần hai lần liên tiếp vượt ngưỡng; giữ cảnh báo 3 giây.
- Hiển thị BODY15; chưa có kiểm tra chất lượng pose trong logic xác nhận ngã.

## Kiểm tra sao lưu

```powershell
.\.venv\Scripts\python.exe scripts\restore_webcam_baseline.py
```

Lệnh mặc định chỉ xác minh bản sao lưu, không sửa file hoặc mở camera.
`backups/LATEST_WEBCAM_BASELINE.json` lưu đường dẫn mốc và hash manifest;
manifest lưu SHA256 từng tệp.

## Quay lại mốc này

Đóng cửa sổ webcam trước khi khôi phục, sau đó mở lại bằng nút model mong muốn.

```powershell
.\.venv\Scripts\python.exe scripts\restore_webcam_baseline.py --snapshot backups\webcam_before_quality_20261127_145015 --restore
```

Cũng có thể mở `restore_webcam_before_quality.cmd`.
Lệnh khôi phục các nút chạy/tài liệu bị sửa trong đợt này và bundle gốc,
kiểm tra lại hash sau khi ghi. Bản chất lượng pose mới được giữ riêng nhưng
không còn được các nút chạy mặc định sử dụng. Không xóa dataset hoặc run.

Khi người dùng nói “quay lại trạng thái trước sửa mất khung xương ngày
27/11”, đối chiếu mốc này thay vì tự chọn bản 19/11 hoặc bản thử bù khớp 20/11.

# Webcam theo thời gian thực – 20/11/2026

Mở `run_webcam_transformer.cmd` (hoặc `run_webcam.cmd`). Bản hiện tại dùng
`scripts/launch_realtime_webcam.py` và bundle `webcam_ready/20261120`.

- Giữ Transformer fold 0, trọng số, tiền xử lý và ngưỡng fall 0,5.
- Chuỗi trượt dài 3,3 giây theo timestamp lúc nhận ảnh, thay vì 100 ảnh đã xử lý
  (phiên cũ 10,9 FPS tương ứng khoảng 9,2 giây).
- Chờ đủ 3,3 giây dữ liệu sau khi camera bắt đầu có ảnh để dự đoán lần đầu.
- Dự đoán cách nhau tối thiểu 0,2 giây; máy chậm có thể lâu hơn. Hai lần liên
  tiếp vượt ngưỡng mới cảnh báo; giữ cảnh báo 3 giây.
- Luồng camera đọc liên tục và chỉ chuyển ảnh mới nhất cho YOLO, tránh hàng đợi.
- Các pose quan sát được được lấy theo mốc thời gian gần nhất thành 100 bước
  để đưa vào model. Đây là lặp lại pose gần nhất, không khôi phục chuyển động
  đã bỏ lỡ; FPS thấp vẫn có thể làm giảm chất lượng nhận diện.
- Log console có P(fall), số khớp quan sát được, số pose trong cửa sổ và độ trễ ảnh.
  Không lưu video hoặc ảnh nếu không chỉ định `--save`.
- Hiển thị khung xương BODY15 và số khớp dạng `pose=n/15`. YOLO vẫn xuất
  COCO17 nội bộ, sau đó chuyển sang BODY15 giống đầu vào classifier; cổ và
  giữa hông được tính từ hai vai/hai hông sau khi lọc confidence. Thay đổi
  hiển thị không đổi trọng số, đầu vào classifier hoặc ngưỡng cảnh báo.

Ví dụ đổi khoảng thời gian: `run_webcam_transformer.cmd --window-sec 3.3 --predict-sec 0.2`.

Bundle 20261119 và launcher `scripts/launch_saved_webcam.py` vẫn giữ nguyên để
đối chiếu. Chưa có đo lại Precision/Recall/F1 cho pipeline webcam mới; không
suy diễn cải thiện chỉ số từ việc giảm độ trễ.

# Nhận diện ngã với kiểm tra chất lượng pose

Bản ngày 27/11/2026 bổ sung trạng thái quan sát để tránh xác nhận ngã chỉ vì
khung xương biến mất khi xoay người, cúi nhặt đồ hoặc tiến sát camera.
Model và ngưỡng fall 0,5 giữ nguyên; đây là thay đổi logic ứng dụng, chưa phải
kết quả cải thiện Precision hay Recall trên webcam có nhãn.

## Trạng thái trên màn hình

| Hiển thị | Ý nghĩa |
|---|---|
| COLLECTING DATA | Đang thu chuỗi đầu tiên đủ chất lượng |
| NO FALL | Model đã được đánh giá trên chuỗi đủ chất lượng và chưa đạt điều kiện ngã |
| POSSIBLE FALL | Có dự đoán vượt ngưỡng nhưng chưa đủ hai lần xác nhận |
| FALL DETECTED | Ngã được xác nhận bằng hai lần dự đoán hợp lệ liên tiếp |
| POSE LOST / INSUFFICIENT DATA | Không quan sát đủ cơ thể để kết luận |
| RECOVERING POSE | Đã nhìn thấy lại cơ thể, đang thu chuỗi mới đáng tin cậy |
| POSSIBLE FALL / POSE LOST | Có bằng chứng nghi ngã trước khi mất dấu, cần xác minh thêm |

Mất dấu không đồng nghĩa không ngã. Cảnh báo đã xác nhận vẫn được giữ 3 giây
kể từ lần xác nhận hợp lệ gần nhất; các frame mất dấu không tự kéo dài cảnh báo.
Nếu chỉ có bằng chứng nghi ngã thì hiển thị nghi ngã, không tự xác nhận khi pose mất.

## Điều kiện quan sát ban đầu

Đánh giá BODY15 đo được sau lọc confidence 0,3, không dùng khớp bù:

- Ít nhất 8/15 khớp hợp lệ.
- Ít nhất 3/4 khớp vai và hông trực tiếp hợp lệ.
- Giữa hông phải hợp lệ để giữ cùng điểm tham chiếu RP. Mất một bên hông
  làm giữa hông không hợp lệ thì thu lại chuỗi, tránh nhảy sang điểm tham chiếu khác.
- Ít nhất một khớp đầu gối hoặc mắt cá chân hợp lệ, để không đánh giá ảnh cận mặt/thân trên như toàn thân.
- Giảm ít nhất bốn khớp so với mức gần nhất trong 0,4 giây được xem là một gián đoạn cần phục hồi.
- Khoảng cách giữa các quan sát quá 0,5 giây cũng làm gián đoạn chuỗi.
- Theo dõi tỷ lệ thời gian quan sát hợp lệ trong cửa sổ 3,3 giây, yêu cầu tối thiểu 90%.

Các giá trị trên là cấu hình vận hành ban đầu, chưa được hiệu chỉnh trên bộ
webcam thực tế. Thiếu một vài khớp vẫn có thể tiếp tục nhận diện nếu các điều
kiện còn lại đạt; không yêu cầu đủ 15/15.

Sau gián đoạn rõ rệt, cửa sổ đầu vào classifier được cách ly khỏi đoạn cũ và
phải thu lại 3,3 giây quan sát hợp lệ liên tục. Thời gian thiếu không bị xóa
rồi nén thành chuyển động nhanh hơn. Khi phục hồi, xác suất cũ không được
hiển thị như một dự đoán mới.

Theo dõi người vẫn dùng cơ chế IoU đơn giản. Khi mất phát hiện trên 0,75 giây
rồi tìm lại người, hoặc việc chọn lại giữa nhiều người không khớp track cũ,
ứng dụng thu lại chuỗi để tránh nối hai track. Đây không bảo đảm nhận dạng
danh tính và chưa phải bộ nhận diện nhiều người độc lập.

## Phần giữ nguyên

- Trọng số YOLO11n-pose và cả ba classifier LSTM, Transformer, TCN.
- Tiền xử lý, 100 bước × 36 đặc trưng, BODY15, RP và confidence đầu vào model.
- Ngưỡng fall 0,5 và hai lần dự đoán hợp lệ liên tiếp.
- Thời lượng cửa sổ 3,3 giây; khoảng dự đoán tối thiểu 0,2 giây trên webcam.
- Model mặc định của nút chung vẫn là Transformer; các nút riêng chọn model tương ứng.

Không dùng lại phương án bù khớp 0,2 giây đã bị loại ngày 20/11. Khung xương
được vẽ vẫn là khớp quan sát thật.

## Đánh giá hiệu quả

Kiểm tra cùng camera và góc nhìn: đứng/đi bình thường, xoay người, nhặt đồ,
tiến sát camera, ra khỏi hình rồi quay lại, ngã thấy rõ và ngã có che khuất.
Ghi cảnh báo, trạng thái mất dấu, độ trễ và nhãn thực tế từng sự kiện.

Không tính trạng thái không đủ dữ liệu là một lần nhận đúng không ngã.
Một ca ngã không được cảnh báo trong thời gian theo dõi vẫn phải tính là bỏ
sót, kể cả ứng dụng hiển thị mất dấu. Báo riêng tỷ lệ thời gian đủ dữ liệu.
Việc giảm báo nhầm có thể tăng độ trễ hoặc bỏ sót khi ngã xảy ra đồng thời
với che khuất; các kiểm tra code không đo được sự đánh đổi này trên thực tế.

## File điều khiển và khôi phục

- Launcher mới: `scripts/launch_quality_webcam.py`.
- Bundle mới: `webcam_ready/20261127_quality`.
- Tham số chất lượng: `webcam_ready/20261127_quality/quality.json`.
- Bản trước thay đổi còn nguyên tại `webcam_ready/20261120`.
- Mốc khôi phục: [Trạng thái đã lưu](D:/fall-detection-main/docs/MOC_KHOI_PHUC_WEBCAM_20261127.md).

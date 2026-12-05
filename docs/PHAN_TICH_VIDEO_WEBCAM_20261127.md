# Phân tích phiên webcam LSTM ngày 27/11/2026

Bản ghi `lstm_20261127_151417` cho thấy đồng thời lỗi classifier báo nhầm khi
pose vẫn đầy đủ, lỗi pose bám sai vị trí và cơ chế phục hồi quá chặt làm
bỏ lỡ cơ hội phân loại khi người hạ/ngã xuống sàn. Chưa có cơ sở kết luận
rằng chỉ đổi ngưỡng hoặc chỉ xử lý mất khớp sẽ giải quyết cả ba.

## Dữ liệu đã xem

- Hai video đọc được: 640 × 480, 10 FPS, 1620 frame, dài 162 giây.
- 1248 quan sát gốc đã ghi pose và trạng thái; 220 lần thực sự gọi LSTM.
- Video được giữ đúng thời gian bằng lặp ảnh quan sát gần nhất giữa các mẫu;
  10 FPS của file không đồng nghĩa 10 pose khác nhau mỗi giây.
- Các mốc dưới đây tính từ đầu video, không dùng trực tiếp giây trong stdout.
- Không có marker phím được ghi trong phiên. Các mô tả hành động dưới đây
  dựa trên quan sát hình ảnh; chưa phải bộ nhãn sự kiện hoàn chỉnh để tính
  Precision/Recall/F1 vận hành.

## Các đoạn tiêu biểu

| Giây video | Quan sát trong hình | Trạng thái ứng dụng | Kết luận từ đoạn này |
|---|---|---|---|
| 57,6 | Đứng, đổi hướng người | FALL DETECTED; 15/15 khớp; P(fall)=0,644 | Báo nhầm dù pose đầy đủ |
| 78,7 | Đi ngang/đổi vị trí | FALL DETECTED; 13/15 khớp; P(fall)=0,811 | Báo nhầm khi đi ngang |
| 90,9 | Đứng, xoay người | FALL DETECTED; 15/15 khớp; P(fall)=0,597 | Không thể quy toàn bộ lỗi cho mất khớp |
| 103,2 | Ngồi xổm/hạ người, sau đó đứng lên | FALL DETECTED; 15/15 khớp; P(fall)=0,948 | Classifier nhầm động tác không ngã |
| 111,7–114 | Hạ/ngã nhanh xuống sàn | Có cảnh báo trước khi pose suy giảm, tiếp tục giữ cảnh báo | Có trường hợp logic giữ cảnh báo hoạt động đúng |
| 120,7–123,5 | Người xuống sàn, nằm rồi đứng lên | RECOVERING POSE; xác suất mới không được tính | Bị gián đoạn chuỗi trước khi model có thể xác nhận |
| 136,6–139 | Người hạ/ngã xuống sàn | Có cảnh báo và giữ trong lúc pose biến động | Không phải mọi lần xuống sàn đều bị bỏ sót |
| 143,1–146,3 | Người xuống sàn rồi ngồi dậy | Mất pose/phục hồi, không có cảnh báo mới | Cơ chế chất lượng chặn model trong đoạn cần nhận diện |
| Khoảng 144,0 | Người thật ở sát sàn, khung xương dạng đứng xuất hiện ở vùng cửa sổ | Có lúc vẫn đếm nhiều khớp và phục hồi | Pose bám sai vị trí; số khớp/confidence không chứng minh đo đúng người |
| 148,8–151,3 | Lặp lại động tác xuống sàn, một phần cơ thể ra ngoài vùng ảnh | Liên tục phục hồi/mất pose | Thiếu quan sát và thu lại chuỗi khiến không có dự đoán mới |

Có sáu lần bắt đầu hiển thị FALL DETECTED trong log. Bốn lần đầu có ví dụ
báo nhầm rõ trong hình; hai lần sau trùng các đoạn hạ/ngã nhanh xuống sàn.
Không lấy sáu cảnh báo làm sáu sự kiện đúng, và không tính mỗi frame cảnh
báo giữ 3 giây thành một cảnh báo mới.

## Nguyên nhân được hỗ trợ bởi bản ghi

### Classifier chưa phân biệt tốt động tác

Báo nhầm xuất hiện với 15/15 khớp, torso và chân vẫn đạt điều kiện. Ví dụ
ngồi xổm ở 103,2 giây có P(fall) khoảng 0,948. Bộ lọc chất lượng không giải
quyết được nhầm lẫn này. Cần các mẫu đứng/xoay/ngồi xổm/nhặt đồ được gán
no_fall và đối chiếu trên video riêng; không mặc định tăng ngưỡng là đủ.

### Phục hồi yêu cầu chuỗi sạch liên tục quá lâu

Trong khoảng 48–155 giây, trạng thái mất dấu chiếm 8,03 giây và phục hồi
chiếm 34,13 giây, tổng khoảng 39,4% thời gian đoạn này. Không dùng 48 giây
đầu chủ yếu chưa thấy người đầy đủ để làm phóng đại tỷ lệ lỗi khi đang thử.

Tại 143,01 giây đã thu lại 3,26 giây hợp lệ nhưng vẫn chưa đủ 3,3 giây.
Đến 143,25 giây số khớp giảm xuống 11, chân không hợp lệ và chuỗi bị đặt
lại. Khi người ở dưới sàn, ứng dụng tiếp tục thu lại thay vì gọi classifier.
Đây là tác động của logic mới, không phải bằng chứng LSTM đã dự đoán sai
trong các frame không được đưa vào model.

### Pose sai vị trí dù có nhiều khớp

Ở khoảng 144, 149 và 156 giây, có khung xương trông như người đứng tại
vùng cửa sổ trong khi người thật đang dưới sàn hoặc ở vị trí khác. Chỉ đếm
khớp không phát hiện được lỗi này. Cần xem lựa chọn bbox/track và tính liên
tục chuyển động. Cửa sổ rất sáng và phần người nằm sát mép dưới ảnh là các
điều kiện quan sát bất lợi nhìn thấy trong video; mức đóng góp của từng
điều kiện chưa được kiểm chứng bằng thử đối chứng.

## Hướng sửa tiếp theo

1. Điều chỉnh góc camera để thấy cả vùng sàn khi nằm và giảm nền cửa sổ sáng;
   lặp lại cùng các động tác để tách lỗi quan sát khỏi lỗi model.
2. Thay phục hồi bắt buộc thu lại 3,3 giây sau mọi gián đoạn bằng cơ chế phân
   biệt mất dấu ngắn, mất dấu dài và dấu hiệu ngã đã có trước đó. Giữ timestamp
   và thông tin thiếu; không bật lại cảnh báo chỉ từ các tọa độ 0.
3. Đánh giá pose theo vị trí người/bbox và chuyển động, thay vì chỉ số khớp.
   Cần xử lý bám nhầm vùng cửa sổ/phản chiếu; chưa đủ bằng chứng xác định
   riêng phản chiếu hay detection sai là nguồn của từng frame đó.
4. Dùng các đoạn báo nhầm rõ để tạo dữ liệu động tác khó cho classifier, giữ
   một bộ khác làm test. Các video dùng để sửa lỗi không còn là test độc lập.

Đợt phân tích này không đổi ngưỡng, trọng số hoặc luật nhận diện. Lỗi ghi
JSON ở cuối phiên đã được sửa riêng và có kiểm tra tái hiện.

## Lỗi kết thúc bản ghi

Phiên bị dừng bởi `TypeError: Object of type bool_ is not JSON serializable`
khi một cờ NumPy đi vào log JSON. Hàm đóng lúc thoát đã hoàn tất hai MP4;
trạng thái session vẫn ghi interrupted để giữ đúng lịch sử. Đã sửa bộ ghi
để chuyển scalar/array NumPy sang JSON hợp lệ, giữ giá trị không hữu hạn
thành null, và kiểm tra video được đóng/đọc lại sau cờ bool_ này.

## Tệp đối chiếu

- [Video gốc](D:/fall-detection-main/runs/webcam_diagnostics/lstm_20261127_151417/raw.mp4).
- [Video có trạng thái](D:/fall-detection-main/runs/webcam_diagnostics/lstm_20261127_151417/annotated.mp4).
- [Ảnh đối chiếu bốn lỗi](D:/fall-detection-main/runs/webcam_diagnostics/lstm_20261127_151417/analysis/evidence.jpg).
- [Kết quả đối chiếu JSON](D:/fall-detection-main/runs/webcam_diagnostics/lstm_20261127_151417/analysis/review.json).
- [Log pose từng quan sát](D:/fall-detection-main/runs/webcam_diagnostics/lstm_20261127_151417/frames.jsonl).

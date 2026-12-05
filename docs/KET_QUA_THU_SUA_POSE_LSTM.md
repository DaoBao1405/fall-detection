# Kết quả thử sửa pose cho LSTM và khôi phục webcam

Ngày 20/11/2026. **Bản thử không cải thiện chỉ số validation, nên giữ nguyên bản webcam trước thử nghiệm.**

## Phạm vi và cách quyết định

So sánh cùng checkpoint LSTM tối ưu fold 0, ngưỡng 0,5, trên 96 cửa sổ validation (11 fall và 85 no_fall). Giữ nguyên trọng số YOLO, LSTM, đặc trưng và ngưỡng. Đây là kiểm tra classifier trên dữ liệu pose có sẵn; chưa phải đánh giá nhận diện ngã thực tế qua webcam.

Một phương án cố định được ghi trước trong `runs/pose_trial_20261120/plan.json`: bù nhân quả các khớp vừa mất bằng quan sát thật gần nhất, tối đa 0,2 giây. Không lấy thông tin từ tương lai và không kéo dài thời gian bù bằng khớp đã bù. Điều kiện chấp nhận: validation pose gốc không giảm TP hoặc tăng FP; validation mô phỏng 10 FPS có che khuất ngắn không giảm TP hoặc tăng FP và phải tăng F1 fall. Chỉ mở tập test nếu qua điều kiện validation.

## Kết quả validation

| Đầu vào | Phiên bản | Precision fall | Recall fall | F1 fall | Accuracy | TP | FN | FP | TN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pose gốc URFD | LSTM trước sửa | 100,00% | 72,73% | 84,21% | 96,88% | 8 | 3 | 0 | 85 |
| Pose gốc URFD | LSTM sau bù khớp | 100,00% | 72,73% | 84,21% | 96,88% | 8 | 3 | 0 | 85 |
| 10 FPS và che khuất ngắn mô phỏng | LSTM trước sửa | 88,89% | 72,73% | 80,00% | 95,83% | 8 | 3 | 1 | 84 |
| 10 FPS và che khuất ngắn mô phỏng | LSTM sau bù khớp | 88,89% | 72,73% | 80,00% | 95,83% | 8 | 3 | 1 | 84 |

Không cửa sổ nào đổi nhãn dự đoán ở ngưỡng 0,5 trong hai bài kiểm tra này. Bù khớp ngắn chưa cải thiện Precision, Recall, F1 hoặc Accuracy. Điều này không chứng minh mọi cách sửa pose đều vô ích; chỉ phương án cố định ở trên chưa có lợi trên bộ validation đã kiểm tra.

Bài mô phỏng lấy quan sát khoảng 10 FPS, thêm một lần mất toàn bộ pose khoảng 0,1 giây và một đoạn mất khớp bên trái khoảng 0,2 giây với seed cố định theo tên mẫu, không theo nhãn. Đây không phải video mới và không đại diện đầy đủ cho che khuất thực tế. Nhãn fall của cửa sổ được giữ nguyên.

## Các thành phần đã làm trong bản thử riêng

- Đánh giá pose theo khớp cơ thể và vai/hông, tách trạng thái mất dấu khỏi không ngã.
- Giữ cảnh báo ngã đã xác nhận khi pose bị mất tạm thời; giữ trạng thái nghi ngã khi đã có bằng chứng trước đó.
- Giới hạn bù khớp 0,2 giây và xóa thông tin cũ khi mất phát hiện lâu rồi tìm lại người. Việc tìm lại chưa bảo đảm danh tính người.
- Vẽ khớp quan sát thật; log riêng số khớp bù và chất lượng torso.

14 kiểm tra tự động về cửa sổ thời gian, bù khớp, trạng thái cảnh báo và bộ đệm camera đều đạt. Các kiểm tra này xác minh hành vi code, không chứng minh tăng Recall hoặc giảm báo nhầm. Những thay đổi giao diện/tracking/cảnh báo chưa có kiểm thử hiệu quả trên webcam có nhãn; do phương án bù khớp không qua điều kiện validation, toàn bộ bản thử không được kích hoạt.

## Trạng thái sau thử nghiệm

- Giữ `run_webcam.cmd` và `scripts/launch_realtime_webcam.py` nguyên trạng; model mặc định vẫn là Transformer.
- Bundle đang hoạt động: `webcam_ready/20261120`, cửa sổ 3,3 giây và ngưỡng 0,5 như trước thử nghiệm.
- Đã kiểm tra hash launcher, cấu hình và toàn bộ 36 file của bundle gốc khớp trước thử nghiệm; trọng số không đổi.
- Bản thử được lưu riêng tại `webcam_ready/20261120_pose_trial`, có trạng thái bị loại và launcher chặn mở camera.
- Không đánh giá thêm tập test để chọn tiếp phương án, không huấn luyện lại và không mở webcam trong đợt thử này.

## Thử LSTM nguyên bản

LSTM nguyên bản vẫn có thể là lựa chọn tốt hơn Transformer đang dùng. Điều đó khác với việc phương án bù khớp có cải thiện LSTM hay không. Chạy [run_webcam_lstm.cmd](D:/fall-detection-main/run_webcam_lstm.cmd) để thử LSTM bằng pipeline trước sửa. Bảng chỉ số URFD hiện có: [So sánh ba model](D:/fall-detection-main/docs/SO_SANH_3_MODEL_DE_CHON_WEBCAM.md).

Để xử lý đúng hai lỗi cúi báo nhầm/ngã bỏ sót, cần các đoạn thực tế có nhãn thời điểm động tác, đặc biệt ca che khuất. Log cũ không lưu video hoặc pose đầy đủ nên không tái dựng được chính xác các động tác vừa thử.

## Tệp đối chiếu

- [Kế hoạch cố định](D:/fall-detection-main/runs/pose_trial_20261120/plan.json).
- [Quyết định trên validation](D:/fall-detection-main/runs/pose_trial_20261120/validation_decision.json).
- [Chỉ số và xác minh khôi phục](D:/fall-detection-main/runs/pose_trial_20261120/comparison.json).
- Bản sao các file điều khiển trước thử nghiệm: `runs/pose_trial_20261120/backup/`.

# Phân tích nguyên nhân chỉ số của các model

Phân tích ngày 19/11/2026, dựa trên checkpoint đã lưu; không train thêm hay thay cấu hình.

## Phân biệt chỉ số

Kết quả test gộp 5 fold của quy trình LSTM mới tại ngưỡng 0.5:

- Accuracy: 95.08%; weighted F1: 95.08%; F1 riêng lớp fall: 77.27%.
- 66 cửa sổ fall, 544 cửa sổ no_fall. Phát hiện đúng 51 fall, bỏ sót 15, báo nhầm 15, nhận đúng 529 no_fall.
- Chỉ dự đoán no_fall đã có accuracy 89.18%, nhưng F1 fall bằng 0. Vì vậy accuracy/weighted F1 cao không bảo đảm phát hiện ngã tốt.

Tham khảo: [scikit-learn Precision–Recall](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html).

## Dữ liệu ít và các cửa sổ phụ thuộc nhau

- Có 610 cửa sổ từ 70 video, trong đó 66 cửa sổ fall từ 30 video ngã. Không phải 610 video/sự kiện độc lập.
- Window tối đa 100 khung, stride 10; hai cửa sổ đủ chiều dài kế tiếp trùng 90 khung. Một số video ngắn tạo cửa sổ dưới 100 khung rồi được resample.
- Chia theo video giữ các cửa sổ cùng nguồn trong cùng tập. Việc này đánh giá khả năng dự đoán video khác, thay vì nhận lại những khung gần giống đã thấy ở train.
- Lớp fall chỉ chiếm 10.82%; ít video ngã đa dạng làm lựa chọn tham số/ngưỡng dễ dao động. Imbalance không tự động giải thích mọi lỗi: đã có thử class weights và unweighted.

Tham khảo: [scikit-learn về dữ liệu có group](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data).

## Khoảng cách train/validation/test đo trên cùng checkpoint

Nạp lại checkpoint được chọn của outer fold 0, tính F1 riêng lớp fall tại ngưỡng 0.5 trên cả ba tập. Train được đánh giá không augmentation. Đây là ví dụ một fold, không phải bảng test gộp 5 folds.

| Model | F1 train | F1 validation | F1 test |
|---|---:|---:|---:|
| LSTM mới | 96.39% | 84.21% | 82.76% |
| Transformer mới | 93.83% | 81.82% | 60.00% |
| TCN mới | 98.82% | 90.91% | 68.75% |

Các khoảng cách này phù hợp với overfitting và khả năng tổng quát hóa còn hạn chế. Chúng không xác định duy nhất nguyên nhân: khác biệt giữa video, pose, tình huống và nhiễu lấy mẫu đều có thể góp phần. Không kết luận model chỉ cần thêm epoch; model đã học tập train khá tốt.

Tham khảo: [scikit-learn learning/validation curves](https://scikit-learn.org/stable/modules/learning_curve.html).

## Chất lượng đầu vào pose

- Metadata: RGB nguồn 320 × 240, YOLO11n-pose, imgsz 640. Upscale đầu vào detector không tạo lại chi tiết ảnh nguồn đã mất.
- Kiểm tra cả 610 file sau mask confidence < 0.3 và đổi BODY15: trung bình theo cửa sổ khoảng **19.09%** vị trí khớp thiếu; **15.50%** khung không còn khớp BODY15 hợp lệ. Không có cửa sổ nào hoàn toàn rỗng.
- Cấu hình hiện tại `interpolate=false`, `use_conf=false`: khớp thiếu giữ tọa độ 0, confidence không được đưa trực tiếp vào classifier. Cơ chế tham chiếu RP đổi sang trung bình khớp nhìn thấy khi thiếu mid-hip.
- Ở TCN mới, cửa sổ dự đoán sai có tỷ lệ khớp thiếu trung bình 34.44%, so với 18.10% ở cửa sổ đúng. Đây là liên hệ mô tả, chưa chứng minh quan hệ nhân quả.
- Với LSTM và Transformer, cửa sổ sai không có tỷ lệ thiếu khớp trung bình cao hơn cửa sổ đúng. Không thể quy toàn bộ kết quả thấp cho pose. Các cửa sổ chồng nhau và thành phần lớp khác nhau cũng ảnh hưởng phép so sánh.

## Nhãn và phạm vi thông tin

- `fall_rule=down`: cửa sổ được gán fall nếu có ít nhất một khung đang ngã hoặc nằm sau ngã. Nhãn này bao gồm cả chuyển động ngã và trạng thái sau ngã.
- Đối chiếu với CSV nhãn nguồn theo quy tắc này: **0 cửa sổ không khớp**. Điều này xác minh việc áp dụng quy tắc, không chứng minh chú thích nguồn hoàn toàn đúng qua quan sát thủ công.
- Trong 66 cửa sổ fall, có 6 cửa sổ chỉ có tối đa 20% khung đang ngã/nằm sau ngã. Những cửa sổ chuyển tiếp như vậy có thể khó hơn; chưa đo riêng để xác nhận mức ảnh hưởng.
- Classifier dùng tọa độ 2D và 6 đặc trưng chuyển động, không dùng ảnh RGB, vật thể hay độ sâu. Khả năng thiếu ngữ cảnh để phân biệt động tác giống ngã là một giả thuyết cần kiểm tra, chưa được chứng minh bằng kiểm tra từng video sai.

## Giới hạn của tìm tham số và hiệu chỉnh ngưỡng

- Mỗi model thử 8 cấu hình với 3 inner validation folds. Đây là tìm kiếm hữu hạn, không phải chứng minh đã đạt tối ưu toàn cục.
- Cấu hình thắng trên validation không được bảo đảm thắng trên test. Trong một outer validation thường chỉ có khoảng 10–11 cửa sổ fall, nên vài mẫu có thể làm ngưỡng/cấu hình thay đổi đáng kể.
- Ngưỡng tốt nhất trên validation có thể tổng quát hóa kém: LSTM mới có F1 test gộp 77.27% ở ngưỡng 0.5 nhưng 72.99% sau hiệu chỉnh ngưỡng validation.
- Bộ URFD này đã được xem nhiều đợt; chưa có bộ ngoài độc lập để xác nhận khả năng tổng quát hóa.

## Hướng kiểm tra tiếp

1. Xem trực tiếp các video false positive/false negative để phân biệt lỗi pose, nhãn chuyển tiếp và nhầm động tác.
2. So sánh có kiểm soát nội suy khớp thiếu, confidence/mask đầu vào và chất lượng pose; chọn bằng validation, giữ test riêng.
3. Bổ sung video ngã và hoạt động dễ nhầm từ nhiều người/góc quay; ưu tiên video độc lập thay vì chỉ giảm stride để tăng số cửa sổ.
4. Sau khi kiểm tra dữ liệu/đặc trưng, mới tìm tiếp tham số và chạy nhiều seed; không chỉ tăng hidden size hoặc số epoch.

## Dữ liệu kiểm chứng

- `runs/generalization_diagnostic_20261119.json`: nạp lại checkpoint fold 0, F1 train/validation/test và chỉ số test gộp.
- `runs/pose_quality_diagnostic_20261119.json`: chất lượng pose từng cửa sổ.
- `runs/label_diagnostic_20261119.json`: đối chiếu quy tắc nhãn và tỷ lệ khung down trong cửa sổ fall.
- `falldet/preprocess.py`, `falldet/urfd.py`: xử lý khớp thiếu, đặc trưng, quy tắc nhãn.

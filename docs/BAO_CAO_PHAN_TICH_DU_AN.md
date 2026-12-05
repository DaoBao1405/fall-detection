# Báo cáo đọc và phân tích toàn bộ dự án phát hiện ngã

**Ngày đọc:** 03/11/2026.  
**Thư mục:** `D:\fall-detection-main`.  
**Mục đích:** Giải thích dự án có những phần nào, mỗi phần nhận gì, xử lý thế nào, trả ra gì và liên kết với các phần khác ra sao.

Tài liệu này được viết từ mã nguồn và các tài liệu có trong thư mục dự án. Những con số thực nghiệm ở mục 15 được trích từ báo cáo cũ, chưa được chạy lại trong lần đọc này. Tài liệu mới này độc lập với `BAO_CAO.md`, tránh bị script sinh báo cáo kết quả ghi đè.

## Mục lục

1. [Dự án giải quyết việc gì?](#s01)
2. [Bản đồ toàn bộ thư mục và file](#s02)
3. [Luồng dữ liệu và các định dạng trung gian](#s03)
4. [Chuẩn bị dữ liệu URFD](#s04)
5. [Mở rộng dữ liệu bằng OmniFall](#s05)
6. [Ước lượng khung xương và chọn người](#s06)
7. [Trích pose từ video thành dữ liệu huấn luyện](#s07)
8. [Tiền xử lý: từng bước biến pose thành đầu vào mô hình](#s08)
9. [Đọc dữ liệu và chia train/validation/test](#s09)
10. [Các mô hình học máy](#s10)
11. [Huấn luyện và lưu kết quả](#s11)
12. [Đánh giá, kiểm định chéo và chất lượng pose](#s12)
13. [Demo video/webcam và cơ chế cảnh báo](#s13)
14. [Các script và notebook Colab](#s14)
15. [Báo cáo cũ và ý nghĩa các kết quả](#s15)
16. [Bộ kiểm thử và trạng thái kiểm tra hiện tại](#s16)
17. [Những điểm cần hiểu đúng và phần còn thiếu](#s17)
18. [Quy trình sử dụng và thứ tự nên đọc mã](#s18)

<a id="s01"></a>
## 1. Dự án giải quyết việc gì?

Dự án phát hiện người ngã bằng cách quan sát **chuỗi chuyển động của các khớp cơ thể**. Video được đưa qua một mô hình ước lượng tư thế để lấy vị trí mũi, vai, khuỷu tay, cổ tay, hông, đầu gối và cổ chân. Sau đó, một mô hình theo thời gian xem những vị trí này thay đổi thế nào để phân loại.

Thiết lập chính có hai lớp:

| Lớp | Ý nghĩa trong thiết lập chính |
|---|---|
| `fall` | Cửa sổ có người đang ngã hoặc đã nằm sau cú ngã, tùy quy tắc gán nhãn |
| `no_fall` | Các hoạt động còn lại |

**Đơn vị dự đoán là một cửa sổ nhiều khung hình**, mặc định 100 khung. Ở 30 fps, cửa sổ đầy đủ tương ứng khoảng 3,33 giây. Mô hình không chỉ kiểm tra một bức ảnh có người đang nằm hay không.

Hai giai đoạn học máy được tách biệt:

- **Ước lượng pose:** dùng trọng số YOLO Pose đã có, hoặc nhập kết quả AlphaPose chạy bên ngoài.
- **Phân loại hành động:** dự án tự huấn luyện RNN/LSTM/GRU và các mô hình bổ sung trên pose đã trích.

Trong luồng huấn luyện hiện tại, dự án không cập nhật trọng số YOLO cùng với bộ phân loại. Nó lưu pose ra đĩa trước, rồi huấn luyện bộ phân loại độc lập.

Mã phục vụ nghiên cứu, so sánh thí nghiệm và demo bằng OpenCV. Thư mục hiện có chưa chứa giao diện web, API server, cơ sở dữ liệu, hệ thống đăng nhập hay dịch vụ gửi thông báo cho người chăm sóc.

### Quan hệ với bài báo

Bài tham khảo chính là Lin et al., *A Framework for Fall Detection Based on OpenPose Skeleton and LSTM/GRU Models*, Applied Sciences 11(1):329, 2021. PDF 20 trang nằm ở thư mục gốc. Các phần tương ứng là: chuẩn bị dữ liệu, lấy khung xương, chọn 15 khớp, chuẩn hóa vị trí tương đối, bù khớp thiếu và phân loại bằng RNN/LSTM/GRU.

Bài báo dùng OpenPose và dữ liệu trộn URFD + FDD. Dự án dùng YOLO Pose làm mặc định, có đường nhập AlphaPose và chưa triển khai bộ FDD. Vì vậy, đây là một bản tái hiện có điều chỉnh và mở rộng, không phải toàn bộ môi trường thực nghiệm gốc.

Cấu hình `juraev2022.yaml` giữ hướng nghiên cứu trước đó: Transformer/stacked LSTM và bốn hành động. File `falldet/__init__.py` cũng còn mô tả theo Juraev; luồng chính trong README và cấu hình mặc định đã chuyển sang Lin 2021.

<a id="s02"></a>
## 2. Bản đồ toàn bộ thư mục và file

### 2.1. Tài liệu, cấu hình và đóng gói

| File/thư mục | Có gì và dùng để làm gì |
|---|---|
| `README.md` | Giới thiệu, ánh xạ bài báo sang mã, hướng dẫn cài đặt, tải dữ liệu, trích pose, train, đánh giá và demo |
| `BAO_CAO.md` | Báo cáo thực nghiệm cũ, gồm tái hiện bài báo, cải tiến, tổng quát hóa và các bảng kết quả |
| `applsci-11-00329.pdf` | Bài báo Lin et al. dùng làm nguồn tham khảo chính |
| `pyproject.toml` | Khai báo gói `falldet` phiên bản 0.1.0, Python >= 3.10, thư viện và thiết lập pytest |
| `.gitignore` | Loại dữ liệu, kết quả chạy, trọng số, cache và ZIP Colab khỏi việc theo dõi mã nguồn |
| `configs/default.yaml` | Thiết lập chính: hai lớp, BODY15, RP, LSTM-512 |
| `configs/juraev2022.yaml` | Thiết lập bốn lớp, COCO17, Transformer và stacked LSTM |
| `docs/figures/` | Năm biểu đồ kết quả đã được sinh trước đây |
| `notebooks/colab_train.ipynb` | Notebook 11 ô hướng dẫn sử dụng Google Drive và GPU Colab |
| `tests/test_pipeline.py` | 17 hàm test, một số được tham số hóa thành nhiều trường hợp |

`pyproject.toml` khai báo các thư viện chính: PyTorch, NumPy, scikit-learn, PyYAML, tqdm, OpenCV và Ultralytics. Nhóm `dev` thêm pytest; nhóm `omnifall` thêm OmniFall và imageio-ffmpeg. Script vẽ báo cáo còn dùng Matplotlib nhưng thư viện này chưa được khai báo trực tiếp trong danh sách phụ thuộc.

### 2.2. Các module trong `falldet/`

| Module | Trách nhiệm chính |
|---|---|
| `__init__.py` | Mô tả package |
| `constants.py` | Tên khớp, ánh xạ COCO17 → BODY15, cặp trái/phải và cạnh khung xương |
| `config.py` | Đọc/ghi YAML, áp dụng tham số ghi đè từ dòng lệnh |
| `urfd.py` | Tải URFD, tách RGB, gán nhãn và cắt cửa sổ |
| `omnifall.py` | Đọc nhãn/split OmniFall và tạo danh sách đoạn video |
| `pose.py` | Chạy YOLO Pose, nhập AlphaPose JSON và chọn một người |
| `extract_poses.py` | Điều phối trích pose và lưu `.npz` |
| `preprocess.py` | Lọc khớp, nội suy, chuẩn hóa, đặc trưng chuyển động, tăng cường dữ liệu |
| `dataset.py` | Quét pose, nạp dữ liệu, chia tập theo nhóm và trả tensor |
| `models.py` | Các kiến trúc mạng và chức năng lưu/nạp checkpoint |
| `train.py` | Vòng lặp huấn luyện, chọn checkpoint và đánh giá test |
| `evaluate.py` | Đánh giá checkpoint trên tập test cũ hoặc pose của bộ dữ liệu khác |
| `cv.py` | Kiểm định chéo K phần, gộp kết quả và thống kê độ dao động |
| `metrics.py` | Chỉ số phân loại và chất lượng pose |
| `pose_quality.py` | So sánh confidence và tỷ lệ khớp thiếu giữa các thư mục pose |
| `summarize.py` | Gom nhiều run thành bảng Markdown và CSV |
| `demo.py` | Đọc video/webcam, dự đoán liên tục, vẽ pose và cảnh báo |

### 2.3. Các script trong `scripts/`

Có bảy script: `lin2021_experiments.sh`, `normalization_seeds.sh`, `improve_experiments.sh`, `generalization.sh`, `omnifall_pipeline.sh`, `make_colab_bundle.sh` và `make_report.py`. Mục 14 giải thích riêng từng script.

**Trạng thái thư mục tại thời điểm đọc:** có 38 file trước khi thêm báo cáo này; không có `.codegraph/`, `data/`, `runs/` hoặc trọng số `.pt`. Dữ liệu và checkpoint được `.gitignore` bỏ qua nên bản mã nguồn này chưa chứa những đầu vào cần để chạy demo ngay.

<a id="s03"></a>
## 3. Luồng dữ liệu và các định dạng trung gian

```text
                         CHUẨN BỊ VÀ HUẤN LUYỆN
URFD / OmniFall / video tự có
           |
           v
Video RGB + CSV xác định đoạn, nhãn, nhóm và split
           |
           v
YOLO Pose hoặc AlphaPose JSON
           |
           v
Pose .npz: keypoints có dạng (T, 17, 3)
           |
           v
Chia train / validation / test
           |
           v
Tiền xử lý từng mẫu -> tensor (seq_len, features)
           |
           v
Huấn luyện -> checkpoint + cấu hình + split + metrics

                              KHI DEMO
Video / webcam -> pose -> cửa sổ trượt -> tiền xử lý theo checkpoint
              -> mô hình -> xác suất ngã -> đếm lần liên tiếp -> cảnh báo
```

### 3.1. CSV mô tả đoạn video

CSV không chứa pose. Nó cho biết phải đọc phần nào của video và nhãn của phần đó:

| Trường | Nội dung |
|---|---|
| `video` | Đường dẫn video tương đối với thư mục gốc truyền cho `--videos` |
| `label` | Tên lớp, chẳng hạn `fall` |
| `start`, `end` | Vị trí khung bắt đầu và kết thúc; `end` không được lấy vào đoạn |
| `start_sec`, `end_sec` | Có thể dùng thay cặp trên khi muốn chỉ thời gian bằng giây |
| `split` | Tùy chọn: `train`, `val`, `test` |
| `group` | Nhóm nguồn để tránh đưa các đoạn liên quan sang hai tập khác nhau |

Ví dụ cửa sổ từ khung 10 đến trước khung 110 có 100 khung:

```csv
video,label,start,end,group
fall-01-cam0.mp4,fall,10,110,fall-01
```

### 3.2. File pose `.npz`

`extract_poses.py` lưu:

| Khóa | Nội dung |
|---|---|
| `keypoints` | Mảng `float32` `(T,17,3)`, mỗi khớp là `(x,y,confidence)` |
| `fps` | Tốc độ lấy mẫu sau khi áp dụng `frame-step` |
| `size` | `(width,height)` của ảnh mà tọa độ pose đang tham chiếu |
| `group` | Nhóm nguồn của đoạn |
| `source` | Đường dẫn video gốc |

Hai cấu trúc thư mục được dùng là `<root>/<class>/*.npz` và `<root>/<split>/<class>/*.npz`. Dữ liệu khớp thiếu được biểu diễn bằng số 0. Không phát hiện được người thì toàn bộ 17 khớp của khung đó bằng 0.

### 3.3. Tensor đi vào mạng

| Thiết lập | Kích thước một mẫu |
|---|---|
| Mặc định Lin | `(100,30)` = 100 khung × 15 khớp × 2 tọa độ |
| Lin + toàn bộ đặc trưng chuyển động | `(100,36)` = 30 tọa độ + 6 giá trị bổ sung |
| Juraev | `(25,51)` = 25 khung × 17 khớp × 3 giá trị, gồm confidence |

Khi gom `B` mẫu thành một batch, mạng nhận `(B,T,F)`. Đầu ra là `(B,C)` điểm số cho `C` lớp.

<a id="s04"></a>
## 4. Chuẩn bị dữ liệu URFD — `falldet/urfd.py`

### 4.1. Đầu vào và đầu ra

Module biết danh sách 30 chuỗi ngã `fall-01` đến `fall-30` và 40 chuỗi sinh hoạt `adl-01` đến `adl-40`. Nó tải dữ liệu từ địa chỉ URFD được khai báo trong mã cùng hai file nhãn theo khung của camera 0.

Khi chạy thông thường, module tạo:

```text
data/urfd/
  raw/              file tải về và nhãn gốc
  videos/           video RGB đã chuyển đổi
  segments.csv      các cửa sổ và nhãn để trích pose
```

### 4.2. Cách tải và tách RGB

`download()` dùng lại file đã có nếu kích thước lớn hơn 0; khi tải mới, ghi vào `.part` rồi đổi tên. Nó thử tối đa ba lần với thời gian chờ tăng dần khi gặp lỗi I/O.

`write_rgb_video()` có hai chế độ:

- **MP4 gốc:** mỗi khung ghép ảnh độ sâu bên trái và RGB bên phải. Mã lấy nửa phải rồi ghi video RGB, 30 fps.
- **`--rgb-zip`:** đọc ảnh PNG trong ZIP theo thứ tự tên rồi ghép thành MP4, 30 fps. Cách này dùng ảnh RGB độ phân giải gốc cao hơn.

Module không huấn luyện trên ảnh độ sâu và không dùng dữ liệu gia tốc đi kèm URFD trong pipeline hiện tại.

### 4.3. Cắt cửa sổ

`make_segments()` mặc định tạo cửa sổ 100 khung, bắt đầu cách nhau 10 khung. Hai cửa sổ liên tiếp có thể chồng lên nhau 90 khung. Nếu video ngắn hơn 100 khung, mã vẫn tạo một cửa sổ ngắn; bước tiền xử lý về sau sẽ lấy mẫu lại cho đủ độ dài.

`group` được đặt là tên chuỗi, ví dụ `fall-01`, không chứa số camera. Nhờ đó, hai góc quay của cùng một cú ngã có thể được giữ cùng nhóm khi chia theo video.

### 4.4. Gán nhãn ngã

Nhãn khung gốc được đọc theo chỉ số bắt đầu từ 1: `-1` chưa nằm, `0` đang ngã, `1` đã nằm. Cửa sổ từ video sinh hoạt luôn là `no_fall`. Với video ngã:

| `--fall-rule` | Cách xử lý |
|---|---|
| `down` — mặc định | Có khung `0` hoặc `1` thì là `fall`; còn lại là `no_fall` |
| `event` | Có khung `0` thì là `fall`; chỉ có nằm mà không có đang ngã thì bỏ cửa sổ; còn lại là `no_fall` |
| `sequence` | Mọi cửa sổ trong video ngã đều là `fall` |

Hệ quả: với `down`, mô hình học cả trạng thái sau khi ngã. Muốn đánh giá riêng thời điểm đang rơi cần lựa chọn nhãn và giao thức khác.

### 4.5. Cân bằng dữ liệu và cắt lại từ pose

`balance()` lấy số cửa sổ của lớp ít nhất rồi chọn ngẫu nhiên cùng số lượng ở mỗi lớp, với seed xác định. Đây là **bỏ bớt mẫu lớp đông**, không sinh thêm cú ngã. `--no-balance` giữ tất cả cửa sổ.

`--from-poses` gọi `cut_pose_windows()` để cắt cửa sổ từ pose toàn video đã lưu. Mục đích là thử stride hoặc quy tắc nhãn khác mà không chạy YOLO lại. File pose toàn video phải tuân theo tên mà hàm đang phân tích, chẳng hạn `fall-01-cam0_0_160.npz`.

Camera 1 chỉ được thêm cho các chuỗi ngã; sinh hoạt chỉ có camera 0. Mã áp dụng nhãn thời gian từ camera 0 cho cùng chuỗi ở camera 1, nên luồng này giả định các góc quay được căn thời gian tương ứng.

<a id="s05"></a>
## 5. Mở rộng dữ liệu bằng OmniFall — `falldet/omnifall.py`

Module này **chuẩn bị danh sách đoạn từ nhãn**, không tự tải toàn bộ video. Phần tải video do lệnh ngoài `omnifall prepare` thực hiện.

### 5.1. Nguồn và cách đọc

Mã hỗ trợ các tên thành phần: `caucafall`, `cmdfall`, `edf`, `GMDCSA24`, `le2i`, `mcfd`, `occu`, `up_fall`, `OOPS`, `of-syn`. Hàm `fetch()` tải và cache CSV nhãn/split từ địa chỉ Hugging Face khai báo trong mã. File không có và trả HTTP 404 được biểu diễn là `None`.

`split_paths()` đọc danh sách video thuộc train/val/test. Dữ liệu thật dùng split `cs` theo người hoặc `cv` theo góc nhìn. Dữ liệu tổng hợp có lựa chọn `random`, `cross_age`, `cross_ethnicity`, `cross_bmi`.

### 5.2. Chuyển hệ nhãn

| Chế độ | Kết quả |
|---|---|
| `binary` | `fall` và `fallen` → `fall`; 14 nhãn còn lại → `no_fall` |
| `paper4` | Chỉ giữ `fall`, `stand_up`, `lie_down`, `walk`, đổi thành bốn tên lớp của cấu hình Juraev |
| `core10` | Giữ 10 nhãn đầu của danh sách taxonomy khai báo trong module |

Lưu ý: CLI `falldet.omnifall` mặc định `paper4` và cửa sổ 2 giây; script `omnifall_pipeline.sh` chủ động đổi mặc định thành `binary` và 3,333 giây. Chạy riêng module mà bỏ tùy chọn sẽ khác pipeline chính hai lớp.

### 5.3. Biến đoạn gán nhãn thành cửa sổ

`build_segments()` thực hiện tuần tự:

1. Đọc nhãn từng thành phần và danh sách video ở từng split.
2. Bỏ video không thuộc split yêu cầu, nhãn không thuộc ánh xạ và đoạn ngắn hơn ngưỡng; mặc định ngưỡng là 0,3 giây.
3. Nếu có `--age-groups`, chỉ giữ dòng có nhóm tuổi tương ứng. Thành phần không có trường tuổi sẽ bị loại khi bật bộ lọc.
4. Tạo nhóm theo `dataset/subjectN` khi có ID người; nếu không có ID hợp lệ thì nhóm theo video.
5. Dùng `make_windows()` để tạo cửa sổ và ghi CSV gồm đường dẫn video, nhãn, thời gian, split, group.

Đoạn ngắn hơn cửa sổ được nới hai phía quanh tâm, chặn thời điểm bắt đầu không âm. Đoạn dài bị chia thành các cửa sổ liên tiếp, tối đa năm cửa sổ mặc định; phần dư cuối không đủ một cửa sổ bị bỏ. Việc nới đoạn ngắn có thể lấy cả khung ngoài khoảng nhãn gốc. Module không biết độ dài video để chặn mốc kết thúc; việc đọc video và bỏ clip quá ngắn được xử lý ở bước trích pose.

<a id="s06"></a>
## 6. Ước lượng khung xương và chọn người — `falldet/pose.py`

### 6.1. YOLO Pose

`YoloPoseEstimator` tạo mô hình Ultralytics từ tên hoặc đường dẫn trọng số. Mặc định trong mã là `yolo11m-pose.pt`, ngưỡng phát hiện người `0.25`, kích thước suy luận `960`. README còn hướng dẫn dùng bản `n` để giảm chi phí trên CPU.

Mỗi lần gọi với một ảnh, estimator lấy các bounding box, confidence phát hiện và keypoint từ YOLO. Kết quả cuối của module chỉ là **một người**, có dạng `(17,3)`.

### 6.2. Khi có nhiều người

`select_person()` chọn theo hai bước:

1. Nếu đã chọn người ở khung trước, tính IoU giữa hộp cũ và mọi hộp mới. Nếu IoU lớn nhất đạt `0.3`, chọn người có IoU đó.
2. Nếu không khớp được, chọn hộp có tích `confidence × diện tích` lớn nhất.

IoU đo phần giao chia phần hợp của hai hộp. Cách này giúp bám người cũ khi họ chuyển động vừa phải, đồng thời ưu tiên người lớn/rõ trong ảnh khi chưa có dấu vết trước đó.

Đây là cách theo dõi đơn giản bằng hộp, chưa có ID bền vững cho nhiều người. Nếu mất phát hiện, estimator trả mảng 0 nhưng vẫn giữ hộp trước đó. `reset()` được gọi khi bắt đầu trích một video mới.

### 6.3. Nhập AlphaPose

`load_alphapose_json()` đọc danh sách phát hiện JSON, lấy số khung từ tên ảnh, gom các người theo khung rồi áp dụng cách chọn người tương tự. Nếu không có hộp, hộp được suy ra từ các khớp nhìn thấy. Khung không có phát hiện được điền 0.

Hàm lấy tối đa 17 khớp đầu, theo giả định định dạng đầu vào tương thích thứ tự COCO. Nó không chạy AlphaPose, không chuyển đổi mọi hệ khớp tùy ý và đang giả định tên ảnh có stem đổi được thành số khung.

<a id="s07"></a>
## 7. Trích pose thành dữ liệu huấn luyện — `falldet/extract_poses.py`

### 7.1. Hai cách cung cấp video

- **Đã cắt sẵn theo lớp:** `<videos>/<class>/<video>.mp4`. Mỗi video là một mẫu, nhãn lấy từ tên thư mục lớp.
- **Video dài + CSV:** một video có thể chứa nhiều đoạn khác nhau, nhãn và split lấy từ CSV.

Các đuôi được nhận khi quét thư mục là `.mp4`, `.avi`, `.mov`, `.mkv`, `.mpg`, `.mpeg`.

### 7.2. Cách xử lý trong `main()`

1. `list_videos()` gom các đoạn theo video nguồn.
2. Đọc fps và kích thước ảnh bằng `video_info()`.
3. Chuyển thời gian giây thành chỉ số khung bằng cách nhân fps và làm tròn, nếu CSV dùng giây.
4. Bỏ các output đã tồn tại, trừ khi có `--overwrite`.
5. Xác định khoảng từ đầu sớm nhất đến cuối muộn nhất của các đoạn cần làm.
6. Chạy YOLO trên khoảng đó một lượt hoặc đọc AlphaPose JSON rồi lấy khoảng tương ứng.
7. Cắt mảng pose thành từng đoạn, bỏ clip có ít hơn bốn khung đã lấy mẫu mặc định.
8. Ghi `.npz` dưới thư mục split/lớp và in thống kê đã ghi, video thiếu, clip quá ngắn.

Ưu điểm là các cửa sổ chồng nhau không làm YOLO phải xử lý lại cùng khung cho từng cửa sổ. Mã giữ pose của khoảng xử lý trong RAM trước khi cắt.

### 7.3. Các tham số ảnh hưởng dữ liệu

| Tham số | Tác động |
|---|---|
| `--frame-step N` | Chỉ chạy pose trên mỗi N khung; `fps` lưu lại được chia N |
| `--resize-width` | Thu nhỏ ảnh rộng hơn ngưỡng, giữ tỷ lệ; `0` tắt bước này |
| `--imgsz` | Kích thước suy luận truyền cho YOLO, khác bước resize ảnh trước đó |
| `--min-frames` | Bỏ đoạn còn quá ít khung sau lấy mẫu |
| `--backend alphapose` | Đọc kết quả JSON, cần `--alphapose-dir` |

Kích thước `size` lưu trong `.npz` được cập nhật theo ảnh thực sự dùng để đo pose. Điều này cần thiết vì RP và các đặc trưng chuyển động dùng kích thước ảnh để chuẩn hóa tọa độ.

<a id="s08"></a>
## 8. Tiền xử lý — `falldet/preprocess.py`

Đây là phần biến pose thô thành dữ liệu mà mạng có thể học. Hàm trung tâm là `prepare_sequence()`, được dùng chung khi train, evaluate và demo.

### 8.1. Thứ tự thực hiện chính xác

```text
Pose thô
 -> loại khớp confidence thấp
 -> chọn COCO17 hoặc chuyển BODY15
 -> nội suy nếu bật
 -> cắt ngẫu nhiên đoạn thời gian nếu bật tăng cường
 -> lấy mẫu lại về seq_len
 -> tính đặc trưng chuyển động trên tọa độ trước RP
 -> chuẩn hóa tọa độ
 -> lật trái/phải và thêm nhiễu nếu được cấu hình
 -> bỏ confidence nếu cấu hình yêu cầu
 -> trải phẳng các khớp và nối đặc trưng bổ sung
```

### 8.2. Loại khớp không đáng tin

`mask_low_confidence()` đặt cả `(x,y,confidence)` về 0 nếu confidence thấp hơn `conf_thr`, mặc định `0.3`. Việc này giúp một khớp dự đoán sai với điểm thấp không bị xem như tọa độ thật.

### 8.3. Chọn 15 khớp cơ thể

`to_body15()` giữ mũi; cổ; hai vai, khuỷu tay, cổ tay; hông giữa; hai hông, đầu gối và cổ chân. So với COCO17, các khớp mắt và tai được bỏ, cổ và hông giữa được dựng thêm:

```text
cổ       = trung điểm hai vai
hông giữa = trung điểm hai hông
```

Điểm dựng chỉ hợp lệ khi cả hai điểm nguồn đều nhìn thấy. Confidence của nó bằng confidence nhỏ hơn trong hai nguồn. Nếu thiếu một hông thì hông giữa vẫn là khớp thiếu.

`constants.py` cố định thứ tự BODY15, chỉ số hông giữa là 8, các cặp trái/phải và các cạnh dùng để vẽ khung xương. Các module cần tuân thủ cùng thứ tự này.

### 8.4. Nội suy khớp thiếu

`interpolate_missing()` xét riêng từng khớp trên toàn chuỗi:

- Cần ít nhất hai lần phát hiện khớp.
- Không nội suy nếu tỷ lệ thiếu vượt `max_missing`, mặc định `0.67`.
- Chỉ lấp khoảng trống nằm giữa lần xuất hiện đầu và cuối, không suy đoán kéo dài ở hai đầu.
- Nội suy tuyến tính cả x, y và confidence.

Ví dụ cổ tay có x = 10 ở khung 1 và x = 30 ở khung 3 thì khung 2 được lấp x = 20. Nếu chuyển động đổi chiều trong khoảng bị mất, đường thẳng có thể làm sai hình dạng chuyển động. Vì vậy bù thêm khớp không đương nhiên làm phân loại tốt hơn.

Cấu hình chính tắt nội suy. Tuy nhiên `PREPROCESS_DEFAULTS` trong mã đặt nội suy là `True`; khi người gọi truyền một cấu hình thiếu khóa này, mặc định ở mức hàm sẽ khác YAML chính.

### 8.5. Lấy mẫu lại theo thời gian

`resample()` dùng các chỉ số cách đều trên chiều thời gian rồi làm tròn để đưa mọi clip về `seq_len`. Đoạn dài bị lấy thưa, đoạn ngắn có thể lặp lại khung. Đây là chọn/lặp khung, không phải nội suy tọa độ giữa hai khung. Chuỗi rỗng trả về tensor pose toàn 0 với độ dài cần thiết.

### 8.6. Các kiểu chuẩn hóa

| Kiểu | Xử lý | Ý nghĩa |
|---|---|---|
| `none` | Giữ tọa độ pixel | Làm mốc so sánh với dữ liệu chưa chuẩn hóa |
| `minmax` | Với mỗi trục, lấy min/max trên mọi khớp nhìn thấy của cả chuỗi; tính `(v-min)/(max-min)` | Đưa các giá trị nhìn thấy về khoảng 0–1 |
| `uniform` | Như min-max nhưng hai trục dùng chung độ rộng lớn nhất | Giữ tỷ lệ hình học theo tọa độ đầu vào tốt hơn min-max riêng từng trục |
| `rp` | Đổi hệ kích thước, dời khung xương theo điểm tham chiếu từng khung, tùy chọn chia theo kích thước | Giảm ảnh hưởng vị trí người trong khung hình |

Các khớp thiếu được giữ 0, không tham gia tính min/max. Với min-max, độ rộng gần 0 được chặn ít nhất `1e-6` để tránh chia 0.

### 8.7. RP hoạt động thế nào?

Giả sử ảnh nguồn có kích thước `(W,H)`:

1. Đổi tọa độ sang khung chuẩn 640×480: `x *= 640/W`, `y *= 480/H`.
2. Mỗi khung chọn hông giữa làm điểm tham chiếu. Nếu thiếu hông giữa, dùng trung bình các khớp nhìn thấy.
3. Dời mọi khớp hợp lệ để điểm tham chiếu nằm ở `(320,240)`.
4. Nếu `rp_scale=true`, chia x cho 640 và y cho 480. Điểm tham chiếu khi đó ở `(0.5,0.5)`.

Ví dụ người đứng bên trái và bên phải nhưng có cùng tư thế sẽ có biểu diễn gần nhau sau khi dời tâm. Cách này giảm tín hiệu vị trí tuyệt đối, bao gồm cả dịch chuyển hông xuống dưới khi ngã.

Mã không cắt giá trị RP vào khoảng `[0,1]`. Khớp ở xa điểm tham chiếu vẫn có thể nằm ngoài khoảng này sau dịch chuyển, dù chú thích trong mã mô tả kết quả theo khoảng 0–1.

### 8.8. Đặc trưng chuyển động bổ sung

Các đặc trưng được tính **trước RP**, để giữ lại thông tin mà việc đưa hông về tâm sẽ xóa:

| Tên | Cách tính | Số chiều |
|---|---|---:|
| `hip_y` | Tung độ hông giữa chia chiều cao ảnh; 0 ở trên, 1 ở dưới | 1 |
| `hip_vy` | Chênh lệch `hip_y` hai bước thời gian liên tiếp × 10 | 1 |
| `neck_vy` | Chênh lệch tung độ cổ đã chuẩn hóa × 10 | 1 |
| `aspect` | Log tỷ lệ cao/rộng của hộp bao các khớp hợp lệ trong tọa độ ảnh chuẩn hóa; giới hạn từ -2 đến 2 | 1 |
| `torso` | Sin và cos của hướng từ hông đến cổ so với chiều thẳng đứng | 2 |

Các giá trị hông/cổ bị thiếu được điền bằng giá trị hợp lệ gần trước đó; đoạn đầu dùng giá trị hợp lệ đầu tiên, cả chuỗi không có thì bằng 0.

Tên `vy` ở đây chỉ là thay đổi tọa độ theo **bước sau lấy mẫu lại**, không phải vận tốc mét/giây và cũng không nhân với fps thật. So sánh video có thời lượng cửa sổ khác nhau cần nhớ điều này.

### 8.9. Tăng cường dữ liệu

Mã hỗ trợ ba thao tác:

- Cắt ngẫu nhiên một đoạn còn ít nhất tỷ lệ `crop_min`, sau đó lấy mẫu lại.
- Lật ngang với xác suất `flip_prob`, đồng thời đổi tên khớp trái/phải và đổi dấu thành phần sin của góc thân.
- Cộng nhiễu Gaussian vào x/y của khớp nhìn thấy với độ lệch chuẩn `noise_std`.

Tăng cường chỉ được truyền cho tập train. Validation/test không bị biến đổi ngẫu nhiên.

Chỉ đặt `augment.enabled=true` không tự bật tất cả thao tác: mặc định ở mức hàm là `crop_min=1`, `flip_prob=0`, `noise_std=0`. Các run D2/H5 trong script hiện tại chỉ đặt thêm nhiễu `0.005`, chưa đặt xác suất lật hay tỷ lệ crop.

<a id="s09"></a>
## 9. Đọc dữ liệu và chia tập — `falldet/dataset.py`

### 9.1. Biểu diễn mẫu và nạp dữ liệu

`Sample` gồm `path`, số thứ tự nhãn `label` và `group`. `scan_pose_dir()` quét file `.npz` theo danh sách lớp trong cấu hình. Nhãn số lấy theo thứ tự lớp, ví dụ mặc định `fall=0`, `no_fall=1`. Group lấy từ file; nếu không có thì dùng stem tên file.

`PoseSequenceDataset` nạp pose và kích thước của mọi clip vào RAM ngay khi khởi tạo. Mỗi lần lấy mẫu, `__getitem__()` gọi `prepare_sequence()` rồi trả tensor và nhãn. Thiết kế này thuận tiện cho bộ nhỏ; bộ dữ liệu lớn sẽ cần đủ RAM vì chưa có cơ chế đọc lười từng clip từ đĩa.

### 9.2. Chia theo video để tránh rò rỉ

`_holdout()` dùng `StratifiedGroupKFold` để giữ các mẫu cùng group ở cùng phía, đồng thời cố gắng giữ tỷ lệ lớp. Nó chọn fold đầu làm tập giữ lại để test/validation.

`split_samples()` chia test trước, sau đó lấy validation từ phần train còn lại. Do đó `val_size=0.1` là tỷ lệ gần đúng trên phần còn lại sau test, không phải 10% toàn bộ dữ liệu ban đầu.

Ví dụ cùng video tạo 10 cửa sổ chồng nhau: nếu chia từng cửa sổ, các khung gần giống có thể xuất hiện cả train lẫn test. Chia theo group đưa cả 10 cửa sổ về cùng tập, giảm khả năng đo kết quả quá lạc quan.

Khi `group_split=false`, mã thay group của mỗi mẫu bằng đường dẫn riêng trước khi chia. Như vậy các cửa sổ cùng video có thể tách sang hai phía. Trong lệnh `train`, cách chia vẫn dùng `StratifiedGroupKFold` với mỗi mẫu là một nhóm; trong lệnh `cv`, chế độ theo cửa sổ dùng trực tiếp `StratifiedKFold`.

Tỷ lệ giữ lại là gần đúng: số fold được tính bằng `round(1/frac)`, tối thiểu 2. Ví dụ yêu cầu 0,3 sẽ gần một phần ba, chưa chắc đúng 30%. Group có số cửa sổ khác nhau cũng làm tỷ lệ và phân bố lớp lệch.

### 9.3. Split định sẵn và dữ liệu tổng hợp

Với `data.split=predefined`, train đọc thẳng các thư mục `train/val/test`, không tự chia lại. Trách nhiệm bảo đảm không trùng nguồn giữa các tập lúc này thuộc về dữ liệu/CSV đã chuẩn bị.

`subsample_per_class()` chọn tối đa một số mẫu mỗi lớp bằng seed. Trong `train.py`, dữ liệu từ `synthetic_dir` được thêm vào **train**; test vẫn là dữ liệu thật. `real_train=false` thay train bằng dữ liệu tổng hợp đã chọn khi có `synthetic_dir`.

<a id="s10"></a>
## 10. Các mô hình — `falldet/models.py`

### 10.1. RNN, LSTM, GRU và BiGRU

`RecurrentClassifier` dùng chung một lớp bao cho ba cell PyTorch: `nn.RNN`, `nn.LSTM`, `nn.GRU`. Luồng mặc định:

```text
(B,T,F) -> mạng hồi tiếp -> trạng thái tại bước cuối
        -> dropout -> lớp Linear -> (B,C) logits
```

RNN truyền trạng thái đơn giản qua thời gian. LSTM thêm trạng thái nhớ và các cổng điều khiển. GRU dùng cơ chế cổng gọn hơn. Mã cho phép thay `hidden`, số tầng `layers` và bật `bidirectional`.

Khi hai chiều, mô hình ghép đầu ra cuối của chiều thuận với đầu ra đầu chuỗi của chiều ngược. Hai chiều cùng xem **cửa sổ đã quan sát**, không đồng nghĩa hệ thống biết khung tương lai ngoài cửa sổ hiện tại.

### 10.2. Stacked LSTM

`PoseLSTM` xếp các LSTM có số nút mặc định `32 → 64 → 32`, có dropout giữa các tầng. Lấy biểu diễn ở bước cuối rồi qua các lớp fully connected `128 → 64 → 32 → 16 → số lớp`, với ReLU và dropout.

### 10.3. Transformer

`PoseTransformer` thực hiện:

1. Chiếu vector khớp từng khung sang không gian `d_model=64`.
2. Thêm một token đại diện toàn chuỗi và embedding vị trí học được.
3. Qua bốn Transformer encoder mặc định, một attention head, chiều feed-forward 256.
4. Chuẩn hóa token đại diện và đưa qua MLP để phân loại.

Độ dài chuỗi phải phù hợp số embedding vị trí của mô hình được dựng. Pipeline giải quyết bằng cách tiền xử lý về `seq_len` cố định.

### 10.4. TCN

`TemporalCNN` đổi dữ liệu thành `(B,F,T)`, chạy các convolution 1D theo thời gian. Mặc định có ba tầng, 64 kênh, kernel 5, dilation tăng `1,2,4`; mỗi khối có BatchNorm, ReLU và dropout. Cuối cùng ghép trung bình và cực đại theo thời gian rồi qua Linear.

### 10.5. Tạo mô hình và checkpoint

`build_model()` chọn kiến trúc theo tên; tên không hỗ trợ sẽ báo lỗi. `count_parameters()` đếm tham số được học.

Các mạng trả **logits**, chưa softmax bên trong `forward()`. `CrossEntropyLoss` dùng logits lúc train; `predict()` và demo mới áp dụng softmax khi cần xác suất.

Checkpoint lưu trọng số và metadata: tên/siêu tham số mô hình, số đầu vào, tên lớp và cấu hình tiền xử lý. `load_checkpoint()` dùng metadata dựng đúng mạng trước khi nạp trọng số. Checkpoint chưa chứa trạng thái Adam hoặc vị trí đang train, nên hiện chưa có chức năng tiếp tục đầy đủ một phiên huấn luyện bị ngắt.

<a id="s11"></a>
## 11. Cấu hình, huấn luyện và lưu kết quả

### 11.1. Đọc cấu hình — `falldet/config.py`

`load_config()` đọc YAML bằng `safe_load`. Các tham số dạng `khóa.con=giá_trị` được phân tích tiếp bằng YAML và gộp vào cây cấu hình. Vì vậy `true`, `null`, số và danh sách không chỉ là chuỗi ký tự.

Ví dụ:

```powershell
python -m falldet.train --out runs/gru128 model.name=gru model.gru.hidden=128 train.lr=0.001
```

Lệnh trên dùng YAML mặc định rồi đổi ba khóa. Mã chưa có schema kiểm tra toàn diện tên khóa, miền giá trị hoặc sự tương thích giữa các lựa chọn; gõ sai có thể tạo khóa mới hoặc chỉ lỗi khi thực sự chạy đến phần sử dụng.

### 11.2. Hai cấu hình có sẵn

| Thuộc tính | `default.yaml` | `juraev2022.yaml` |
|---|---|---|
| Lớp | `fall`, `no_fall` | `falling_down`, `standing_up`, `lying_down`, `walking` |
| Cách đọc dữ liệu | Tự chia ngẫu nhiên theo group | Split định sẵn |
| Chuỗi/khớp | 100 khung, BODY15 | 25 khung, COCO17 |
| Confidence làm đầu vào | Bỏ | Giữ |
| Chuẩn hóa | RP | Min-max |
| Nội suy | Tắt | Tắt |
| Mô hình mặc định | LSTM-512 | Transformer |
| Epoch | 500 | 200 |
| Batch | Toàn bộ train | 128 |
| Learning rate | 0.01 | 0.001 |
| Validation | Không có mặc định | Có khi dùng chế độ random; predefined đọc thư mục val |
| Tăng cường | Tắt | Lật 0.5, crop tối thiểu 0.8, nhiễu 0.01 |
| Trọng số lớp | Tắt | Bật |

### 11.3. `run_training()` — `falldet/train.py`

Trình tự xử lý:

1. Tạo thư mục run, đọc danh sách lớp và gộp mặc định tiền xử lý.
2. Đặt seed PyTorch; chia dữ liệu hoặc nhận splits từ caller như kiểm định chéo.
3. Thêm dữ liệu tổng hợp vào train nếu được cấu hình.
4. Ghi `split.json` và `config.yaml`.
5. Tạo dataset và DataLoader; chỉ train bật augmentation và shuffle.
6. Suy ra số chiều đầu vào từ một mẫu train đã tiền xử lý, dựng mạng tương ứng.
7. Chọn thiết bị: `auto` ưu tiên CUDA, sau đó MPS, sau đó CPU.
8. Tạo CrossEntropyLoss, tùy chọn trọng số lớp, và optimizer Adam.
9. Lặp theo epoch và batch: forward, loss, xóa gradient cũ, backward, clipping nếu có, cập nhật Adam.
10. Ghi loss và train accuracy. Nếu có validation, dự đoán validation và ghi accuracy/F1.
11. Lưu checkpoint theo quy tắc chọn bên dưới; sau cùng lưu `last.pt`.
12. Nếu có test, nạp `best.pt`, dự đoán test một lượt và ghi `metrics.json`.

Trọng số lớp được tính gần dạng `tổng_số_mẫu / (số_lớp × số_mẫu_của_lớp)`. Lớp ít được phạt cao hơn khi đoán sai. Gradient clipping mặc định chặn chuẩn gradient ở 1.0 để giảm cập nhật quá lớn.

### 11.4. `best.pt` thực sự có ý nghĩa gì?

- Có validation: chọn epoch có **weighted F1 validation cao nhất**.
- Không có validation: dùng số epoch làm điểm chọn, nên cứ đến epoch mới thì cập nhật `best.pt`. Kết thúc, nó là mô hình epoch cuối.

Do đó cấu hình chính mặc định không chọn checkpoint dựa trên test và cũng không tìm epoch có loss thấp nhất. Nó đánh giá epoch cuối, phù hợp chủ đích trong mã.

### 11.5. Một run tạo ra những gì?

| File | Nội dung |
|---|---|
| `config.yaml` | Cấu hình của lệnh chạy sau các ghi đè |
| `split.json` | Danh sách đường dẫn/nhãn/group của train, val, test |
| `best.pt` | Checkpoint được chọn theo validation hoặc epoch cuối |
| `last.pt` | Trạng thái mô hình cuối vòng train |
| `metrics.json` | Lịch sử theo epoch và chỉ số test nếu có |

Log `.log` được các shell script chuyển hướng từ stdout/stderr; lệnh train chạy riêng không tự tạo log văn bản này. Đường dẫn mẫu trong `split.json` có thể cần điều chỉnh khi chuyển dữ liệu sang máy khác.

<a id="s12"></a>
## 12. Đánh giá và kiểm định chéo

### 12.1. Chỉ số phân loại — `falldet/metrics.py`

`classification_metrics()` tạo accuracy, weighted precision/recall/F1, chỉ số từng lớp và confusion matrix. Hàng của confusion matrix là nhãn thật, cột là nhãn dự đoán.

Khi có lớp `fall` hoặc `falling_down`, module gom các lớp còn lại thành phía không ngã để tính:

```text
Sensitivity = TP / (TP + FN)     tỷ lệ mẫu ngã được phát hiện
Specificity = TN / (TN + FP)     tỷ lệ mẫu không ngã được nhận đúng
Accuracy    = (TP + TN) / tổng số mẫu
Balanced accuracy = (Sensitivity + Specificity) / 2
```

Balanced accuracy được tính khi tổng hợp/báo cáo, chưa nằm trong dict gốc trả về từ `classification_metrics()`.

Ví dụ có 90 mẫu không ngã và 10 mẫu ngã, mô hình luôn đoán không ngã vẫn đạt accuracy 90% nhưng sensitivity 0%, balanced accuracy 50%. Vì vậy chỉ đọc accuracy sẽ bỏ qua khả năng bỏ sót ngã.

Nếu tập không có mẫu ở một phía, công thức trong mã chặn mẫu số bằng 1 và trả 0 cho chỉ số đó; không nên diễn giải số này như một ước lượng có đủ mẫu. Trong bài toán bốn lớp, F1 tổng là weighted F1 của cả bốn hành động, không phải F1 riêng của ngã.

### 12.2. Đánh giá checkpoint — `falldet/evaluate.py`

Module nạp checkpoint và metadata, tạo dataset với đúng tiền xử lý đã lưu rồi dự đoán:

- Không có `--pose-dir`: đọc tập test trong `split.json` của run.
- Có `--pose-dir`: quét tất cả mẫu dưới một hoặc nhiều thư mục được truyền, dùng chúng làm tập đánh giá ngoài.

`--json` ghi thêm file kết quả gồm run, thư mục pose và dict test. Lệnh không huấn luyện hoặc tinh chỉnh mô hình trên tập ngoài.

### 12.3. Kiểm định chéo — `falldet/cv.py`

Mặc định có năm fold. Mỗi fold giữ một phần dữ liệu làm test, bốn phần còn lại làm train; nếu có `val_size`, validation được tách tiếp từ train. Khi chia theo group, các cửa sổ cùng nguồn không bị rải qua train/test của một fold.

`data.train_balance=true` chỉ lấy cân bằng **phần train của fold**, còn test giữ mọi mẫu. Cách này giúp so sánh train cân bằng với train toàn bộ trên cùng tập đánh giá.

Mỗi fold gọi lại `run_training()` và tạo thư mục riêng. Kết thúc, `pooled_metrics()` cộng các confusion matrix rồi dựng lại chỉ số trên toàn bộ dự đoán test đã gom. Bên cạnh đó có trung bình và độ lệch chuẩn chỉ số giữa các fold.

Đầu ra `cv.json` chứa pooled metrics, danh sách fold, thống kê fold, số mẫu, số fold, số lần lặp và cờ chia theo video. `--repeats` lặp lại với seed tăng dần; mỗi mẫu được test một lần trong mỗi vòng lặp.

**Cách đọc cột “Accuracy ± SD” trong báo cáo cũ:** giá trị accuracy ở một số bảng lấy từ pooled predictions, còn SD lấy giữa các fold. Pooled accuracy không nhất thiết bằng trung bình accuracy của các fold có kích thước khác nhau. SD này cũng không phải khoảng tin cậy của hiệu năng triển khai.

### 12.4. Đo chất lượng pose

`pose_quality()` trong `metrics.py` tính:

- **ACV:** confidence trung bình trên các khớp và khung.
- **AMV:** phần trăm khớp có confidence dưới ngưỡng, trung bình theo khung.

`falldet/pose_quality.py` quét đệ quy `.npz`, tính hai chỉ số cho mỗi clip rồi in mean/median giữa các clip. Các clip được lấy trung bình với trọng số bằng nhau, không phải luôn cân theo số khung. Đây là chỉ số confidence/thiếu khớp, không phải sai số tọa độ so với ground truth.

### 12.5. Gom kết quả — `falldet/summarize.py`

`collect()` duyệt thư mục con của một thư mục run. Nếu có `cv.json` thì ưu tiên đọc pooled metrics; nếu không thì đọc `metrics.json`. Nó ghép chỉ số với cấu hình mô hình, chuẩn hóa, hidden và learning rate rồi in bảng Markdown.

`--csv` xuất bảng ra CSV. Chỉ số trong CSV giữ tỷ lệ 0–1; bảng Markdown nhân 100 cho các cột phần trăm. Có cột balanced accuracy và SD accuracy để so sánh các run thuận tiện hơn.

<a id="s13"></a>
## 13. Demo video/webcam — `falldet/demo.py`

### 13.1. Đầu vào

Lệnh cần thư mục run chứa checkpoint và một nguồn video. Chuỗi nguồn toàn chữ số được xem là chỉ số camera, ví dụ `0`; còn lại là đường dẫn/nguồn mà OpenCV mở được.

```powershell
python -m falldet.demo --run runs/gru128 --source 0
python -m falldet.demo --run runs/gru128 --source video.mp4 --save out.mp4
```

### 13.2. Xử lý từng khung

1. Nạp bộ phân loại, các lớp và cấu hình tiền xử lý từ checkpoint.
2. Tạo YOLO Pose riêng để trích pose trực tiếp; trọng số mặc định là `yolo11m-pose.pt`.
3. Đọc khung từ nguồn, lấy pose một người và thêm vào `deque`.
4. Mặc định deque chứa tối đa `seq_len` khung; nếu có `--window-sec` thì kích thước tính theo fps nguồn.
5. Mỗi `--stride` khung, nếu đã có ít nhất nửa cửa sổ, gọi `prepare_sequence()` và mạng.
6. Softmax logits thành xác suất, lấy nhãn xác suất cao nhất để hiển thị và kiểm tra xác suất lớp ngã để cảnh báo.
7. Vẽ khớp, cạnh khung xương, tên lớp và xác suất. Khi cảnh báo đang hiệu lực, vẽ viền đỏ và dòng `FALL DETECTED`.

**Khác biệt cần nhớ:** demo bắt đầu dự đoán khi cửa sổ mới đủ một nửa, không chờ đủ 100 khung mặc định. Chuỗi ban đầu ngắn được lấy mẫu lại thành 100. Ngoài ra, 100 khung ở nguồn 60 fps bao phủ thời lượng ngắn hơn 100 khung ở 30 fps; `--window-sec` giúp chủ động xác định thời lượng.

### 13.3. Quy tắc phát cảnh báo

Mặc định `fall-thr=0.7`, `consecutive=2`, `stride=5`, `hold-sec=3`:

```text
p(fall) >= 0.7 ở lần dự đoán này -> tăng bộ đếm streak
p(fall) < 0.7                  -> streak = 0
streak đạt 2                   -> in thông báo và bật cảnh báo
streak tiếp tục >= 2           -> tiếp tục gia hạn thời điểm tắt cảnh báo
```

Thời gian giữ cảnh báo tính theo vị trí khung/fps trong video, không theo thời gian thực mà CPU/GPU đã chạy. FPS xử lý thực tế được in cuối chương trình. Hai lần liên tiếp là hai **lần dự đoán**, không phải hai khung video kế tiếp.

`--save` lưu video MP4 có chú thích; `--no-show` bỏ cửa sổ hiển thị. Phím `q` hoặc Esc dừng khi đang mở cửa sổ.

Hiện chưa có tệp sự kiện có cấu trúc, cảnh báo âm thanh, SMS/email, xác nhận từ người dùng hoặc quản lý nhiều người. Không có nhánh riêng ngừng phân loại khi cả cửa sổ mất người; pose 0 vẫn có thể được đưa vào mạng.

<a id="s14"></a>
## 14. Script thí nghiệm, sinh báo cáo và notebook

### 14.1. `scripts/lin2021_experiments.sh`

Quét ba mô hình RNN/LSTM/GRU qua bốn cách tiền xử lý; hidden 64/128/256/512/1024; learning rate 0.1/0.01/0.001; và một cách chia theo cửa sổ để so sánh.

Các cấu hình trùng mặc định như `hidden_512_*` và `lr_0.01_*` được tạo symbolic link đến `norm_rp_*`. Vì vậy có **39 tên cấu hình kết quả nhưng 33 lượt train riêng biệt**, nếu chạy từ đầu và không có lỗi. Run đã có `metrics.json` được bỏ qua.

Một điểm ảnh hưởng cách diễn giải: nhánh `none` còn đổi sang COCO17, trong khi các nhánh chuẩn hóa khác dùng BODY15. So sánh này đồng thời đổi cả chuẩn hóa và bộ khớp/số chiều, chưa phải thí nghiệm chỉ thay đúng một yếu tố chuẩn hóa.

### 14.2. `scripts/normalization_seeds.sh`

Lặp lại so sánh chuẩn hóa với hidden 128, learning rate 0.001, 200 epoch và các seed 1/2/3 mặc định. Tổng mặc định là 3 seed × 3 mô hình × 4 cách = 36 lượt train. Seed thay cả chia dữ liệu và khởi tạo, nên độ lệch phản ánh tổng hợp hai nguồn dao động này.

### 14.3. `scripts/improve_experiments.sh`

Điều phối kiểm định chéo theo `STAGE`:

| Stage có trong mã | Thí nghiệm |
|---|---|
| `A` | Tập cân bằng: GRU-128 mốc, thêm chuyển động, validation, LSTM-128, BiGRU và TCN |
| `B` | Mọi cửa sổ: stride 10/5, minibatch, trọng số lớp, chuyển động hoặc nhiễu |
| `C` | Cùng tập test toàn bộ: train cân bằng hoặc mọi mẫu, full batch, thêm chuyển động |
| `D` | Kết hợp cải tiến: chuyển động + stride dày hơn/nhiễu/BiGRU |
| `H` | Lặp một số thí nghiệm trên pose YOLO11m từ ảnh 640×480 |
| `P` | Cấu hình bài báo LSTM-512, chia theo video và cửa sổ |

Run có `cv.json` được bỏ qua; log nằm trong từng thư mục run. Script không tự tạo mọi thư mục dữ liệu mà các stage trỏ đến. Cần chuẩn bị pose tương ứng trước.

Trong phiên bản hiện tại **chưa có stage E/G/I** và stage H chỉ có H1–H6. Báo cáo cũ vẫn chứa E1/E2, G1/G2, H7/H8 và I1–I3. Có thể các run đó được chạy riêng trước đây, nhưng không có đủ lệnh tương ứng trong script hiện tại để tái hiện nguyên bộ chỉ bằng chọn stage.

### 14.4. `scripts/generalization.sh`

Script trích pose camera trần URFD và GMDCSA24, huấn luyện trên toàn bộ dữ liệu URFD camera ngang rồi đánh giá sang hai đích. Mã hiện chạy ba biến thể `paper`, `base`, `motion`.

Các CSV như `full_videos_cam1.csv`, `gmdcsa24_binary.csv` phải tồn tại từ trước. Báo cáo và script sinh báo cáo có thêm mô hình `best`, nhưng shell script chưa có lệnh train/evaluate biến thể đó.

Camera trần quay cùng các cú ngã với camera ngang, nên đây là phép thử đổi góc nhìn trên sự kiện liên quan. GMDCSA24 là phép thử sang bộ dữ liệu khác. Hai loại kiểm tra trả lời hai câu hỏi khác nhau.

### 14.5. `scripts/omnifall_pipeline.sh`

Pipeline năm bước:

1. Gọi công cụ OmniFall chuẩn bị video cho các bộ được chọn.
2. Tạo CSV cho dữ liệu thật, tổng hợp và OOPS theo các cờ bật/tắt.
3. Trích pose, sau đó in ACV/AMV.
4. Với mỗi mô hình, train ba thiết lập: dữ liệu thật; thật + tổng hợp; chỉ tổng hợp với test thật.
5. Đánh giá các run trên OOPS nếu bật.

Mặc định chọn `le2i caucafall GMDCSA24 up_fall`, mô hình LSTM/GRU, binary, cửa sổ 3,333 giây, YOLO11m và GPU `0`. Biến môi trường cho phép đổi các lựa chọn; `SKIP_SYN`/`SKIP_OOPS` bỏ các nhánh tốn thời gian. Script còn lấy đường dẫn ffmpeg từ imageio-ffmpeg và truyền cho OmniFall.

Vòng đánh giá cuối duyệt `runs/of_*`, nên khi thư mục có run cũ với hệ lớp khác, cần chú ý run nào đang được đánh giá. `LABEL_MAP` phải phù hợp danh sách lớp trong `CONFIG`.

### 14.6. `scripts/make_colab_bundle.sh`

Gom mã, cấu hình, script, test, notebook và pose nếu có thành `falldet_colab.zip`. `WITH_VIDEOS=1` thêm video URFD và `segments.csv` để có thể trích pose lại trên GPU Colab. Bundle loại cache Python.

### 14.7. `notebooks/colab_train.ipynb`

Notebook có 11 ô, trong đó 7 ô code và 4 ô Markdown. Nó:

1. Hướng dẫn bật GPU và chuẩn bị ZIP trên Google Drive.
2. Kiểm tra GPU bằng `nvidia-smi`.
3. Mount Drive, đặt đường dẫn ZIP, thư mục làm việc và thư mục lưu run.
4. Giải nén vào `/content/falldet`, cài package.
5. Nếu có video, tùy chọn trích pose bằng YOLO11m vào `data/poses/urfd_m`.
6. Train LSTM/GRU/RNN và một LSTM chia theo cửa sổ.
7. Tổng hợp kết quả và tùy chọn chạy cả bộ quét cấu hình.

Run lưu trên Drive để còn sau khi Colab ngắt phiên. Tuy nhiên, các lệnh train chính vẫn dùng thư mục pose mặc định `data/poses/urfd`. Trích pose mới vào `urfd_m` chưa tự làm các lệnh sau chuyển sang dữ liệu mới; cần ghi đè `data.real_dir` hoặc đổi biến phù hợp.

Notebook dùng lệnh IPython và shell Linux, không chạy nguyên xi như file Python thông thường trên PowerShell.

### 14.8. `scripts/make_report.py`

Script đọc các nhóm kết quả `runs/urfd`, `runs/lin2021`, `runs/norm_seeds`, `runs/improve` và JSON trong `runs/generalization`. Nó tính bảng/so sánh, vẽ năm hình bằng Matplotlib rồi ghi lại `BAO_CAO.md`.

| Hình | Nội dung |
|---|---|
| `hinh1_cach_chia.png` | Accuracy khi chia theo video so với theo cửa sổ |
| `hinh2_so_nut_an.png` | Ảnh hưởng số nút ẩn |
| `hinh3_chuan_hoa.png` | Chuẩn hóa qua nhiều seed |
| `hinh4_cai_tien.png` | Sensitivity, specificity và balanced accuracy của các cải tiến |
| `hinh5_tong_quat_hoa.png` | Kết quả URFD, GMDCSA24 và camera trần |

Số liệu mô hình lấy từ kết quả run; mốc số liệu bài báo được khai báo trong các bảng hằng số. Một số nhận xét trong nội dung báo cáo là câu viết sẵn, không phải toàn bộ đều được suy luận động từ dữ liệu. Script cũng giả định nhiều run bắt buộc tồn tại và truy cập trực tiếp chúng; với bản dự án hiện tại không có `runs/`, chưa thể sinh lại báo cáo đầy đủ.

<a id="s15"></a>
## 15. Báo cáo cũ đang cho thấy điều gì?

**Nguồn của toàn bộ số liệu trong mục này là `BAO_CAO.md` có sẵn. Chưa có `runs/`, metrics gốc hoặc checkpoint tại máy này để xác minh lại bằng thực thi.** Các phần mô tả dataset bên ngoài trong báo cáo cũ cũng chưa được kiểm tra trực tuyến trong lần đọc mã này.

### 15.1. Ba nhóm kết quả cần tách riêng

| Nhóm | Thiết lập | Ví dụ kết quả được ghi |
|---|---|---|
| Một lần chia | 132 cửa sổ cân bằng, test 27 mẫu | LSTM-512 500 epoch: accuracy 88,9%; chia theo cửa sổ: 96,3% |
| Kiểm định chéo theo video | Mọi mẫu được test qua năm fold | GRU-128 trên tập cân bằng: balanced accuracy 90,9% |
| Cải tiến với nhiều cửa sổ/pose tốt hơn | Giữ các cửa sổ không ngã, thêm chuyển động/nhiễu | D2: 92,4%; H5: 94,1% balanced accuracy theo video |

Con số 96,3% trên 27 mẫu không cho cùng mức bằng chứng với 94,1% qua kiểm định chéo theo video. Khác tập dữ liệu và cách chia thì không nên xếp chung thành một bảng “mô hình tốt nhất” mà bỏ điều kiện đánh giá.

### 15.2. Một số mốc đại diện

| Run | Điều kiện được mô tả trong báo cáo cũ | Balanced accuracy | Sensitivity | Specificity |
|---|---|---:|---:|---:|
| P1 | LSTM-512, 132 cửa sổ cân bằng, chia theo video | 77,3% | 74,2% | 80,3% |
| A1 | GRU-128, cùng thiết lập dữ liệu cân bằng | 90,9% | 86,4% | 95,5% |
| B1 | GRU-128, 610 cửa sổ, chia theo video | 85,0% | 83,3% | 86,8% |
| B2 | B1 + đặc trưng chuyển động | 90,4% | 83,3% | 97,4% |
| D2 | B2 + tăng cường dữ liệu | 92,4% | 87,9% | 96,9% |
| H5 | Pose YOLO11m từ 640×480, chuyển động + tăng cường, 610 cửa sổ, theo video | 94,1% | 92,4% | 95,8% |
| I3 | Hai camera, stride 5, 424 cửa sổ cân bằng, chia theo cửa sổ | 95,0% | 94,3% | 95,8% |

H5 và I3 dùng điều kiện khác nhau. Không thể lấy 95,0% của I3 làm kết quả mặc định cho video hoàn toàn mới.

Trong một bảng tổng quát hóa, GRU-128 + chuyển động được ghi balanced accuracy 81,9% trên GMDCSA24 và sensitivity 62,1% ở camera trần. Điều đó cho thấy hiệu năng ở dữ liệu/góc nhìn khác giảm đáng kể so với tập nguồn. Cần tránh coi các tỷ lệ trên cửa sổ như tỷ lệ phát hiện sự kiện ngã độc lập ngoài thực tế.

### 15.3. Ý nghĩa về phương pháp

- Mô hình nhỏ có thể phù hợp hơn khi dữ liệu ít; cấu hình tốt nhất của bài báo không tự động là cấu hình tốt nhất trên pose/dataset mới.
- RP giảm vị trí tuyệt đối nhưng có thể bỏ tín hiệu rơi xuống; đặc trưng chuyển động đưa lại thông tin này.
- Tăng số cửa sổ chồng nhau chưa tạo ra thêm người hoặc thêm cú ngã độc lập.
- Tập test cân bằng dễ che bớt ảnh hưởng báo nhầm khi phần lớn thời gian ngoài thực tế là không ngã.
- Kết quả bài báo 98,2% đến từ thiết lập gốc khác, gồm cả FDD. Chưa đủ cơ sở xem mọi chênh lệch với dự án là do riêng kiến trúc mạng.

<a id="s16"></a>
## 16. Bộ kiểm thử và trạng thái kiểm tra hiện tại

### 16.1. `tests/test_pipeline.py` kiểm tra những gì?

Bộ test tự tạo pose/video/nhãn giả, tránh cần dữ liệu thật hoặc tải YOLO để kiểm tra pipeline:

| Nhóm test | Xử lý được kiểm tra |
|---|---|
| Kiến trúc | Kích thước đầu ra và số tham số gần mốc dự kiến |
| Chuẩn hóa/lật | Giá trị min-max, giữ khớp thiếu và lật hai lần trở về ban đầu |
| BODY15/RP | Dựng cổ/hông, dời tâm, giữ chênh lệch tọa độ đúng tỷ lệ |
| Nội suy | Lấp khoảng khớp mất, bỏ khớp thiếu quá nhiều |
| Tiền xử lý | Hình dạng tensor cho hai cấu hình, augmentation và chuỗi rỗng |
| Chỉ số | Sensitivity, specificity, ACV và AMV |
| URFD | Quy tắc nhãn, cửa sổ video ngắn, cân bằng lớp |
| Chọn người | Ưu tiên track cũ theo IoU |
| AlphaPose | Đọc JSON và điền khung thiếu |
| Chia dữ liệu | Group không trùng train/val/test |
| Train đầu cuối | RNN/LSTM/GRU và Transformer/stacked LSTM học trên dữ liệu giả, lưu và nạp checkpoint |
| OmniFall | Tạo cửa sổ, đọc annotation cache, ánh xạ nhãn và lọc tuổi |
| Trích pose | Dùng video/AlphaPose giả, frame-step và split định sẵn |

Test dùng dữ liệu giả để xác nhận hành vi kỹ thuật, không xác nhận độ chính xác trên người thật. Test trích pose cố ý tạo các đoạn chồng nhau giữa split để kiểm tra đọc split; nó không chứng minh mọi CSV định sẵn bên ngoài đều không rò rỉ.

Chưa thấy test trực tiếp cho vòng cảnh báo webcam, forward TCN/BiGRU, các đặc trưng chuyển động riêng lẻ, kiểm định chéo, các shell script hoặc sinh báo cáo đầy đủ.

### 16.2. Những kiểm tra đã làm trong lần đọc này

- Đọc toàn bộ module Python, YAML, shell script, test, các ô notebook, README và báo cáo cũ; đọc nội dung bài báo PDF và xem năm hình kết quả.
- Phân tích cú pháp bằng `ast.parse` thành công cho **19 file Python**: 17 file package, một script Python và một file test.
- Đọc JSON notebook thành công: **11 ô**, gồm 7 code và 4 Markdown.
- Kiểm tra thư mục dữ liệu/checkpoint và các thư viện có sẵn trong Python hiện hành.

**Chưa chạy pytest, YOLO, train hoặc demo.** Python mặc định đang là 3.14 và không có các dependency dự án như torch, NumPy, scikit-learn, OpenCV, PyYAML, pytest. Runtime tài liệu đi kèm có một số thư viện phục vụ đọc PDF nhưng cũng không có đủ môi trường train. Kiểm tra cú pháp thành công không thay thế cho việc chạy bộ test.

<a id="s17"></a>
## 17. Những điểm cần hiểu đúng và phần còn thiếu

### 17.1. Các điểm chưa đồng bộ ảnh hưởng tái hiện

| Điểm quan sát trực tiếp | Ảnh hưởng | Hướng xử lý khi tiếp tục dự án |
|---|---|---|
| Thiếu `data/`, `runs/`, trọng số | Chưa chạy demo hay xác minh số liệu được | Chuẩn bị dữ liệu và lưu các run/metrics cần thiết |
| README/script nhắc `full_videos.csv`, `full_videos_cam1.csv`, `gmdcsa24_binary.csv`; file chưa có và URFD CLI chỉ ghi `segments.csv` | Quy trình trích pose toàn video/tổng quát hóa còn bước thủ công | Viết bước tạo CSV rõ ràng hoặc bổ sung tùy chọn xuất danh sách toàn video |
| Báo cáo có run chưa nằm trong script cải tiến | Chưa tái hiện hết báo cáo bằng script hiện tại | Bổ sung lệnh cho E/G/I, H7/H8 và biến thể tổng quát hóa `best` |
| Một số run chỉ bật nhiễu nhưng phần diễn giải nói về lật/nhiễu nói chung | Khó biết thao tác nào thực sự đóng góp | Ghi chính xác tham số augmentation theo từng run |
| Nhánh không chuẩn hóa còn đổi số khớp | Tác động chuẩn hóa bị trộn với tác động chọn khớp | So sánh các norm trên cùng một layout khớp |
| Matplotlib chưa khai báo trực tiếp | Cài package chưa chắc chạy được script báo cáo | Thêm nhóm dependency báo cáo |
| Notebook trích vào `urfd_m` nhưng train vẫn dùng `urfd` | Có thể train nhầm pose cũ | Dùng một biến thư mục pose chung cho các bước |
| Package chỉ khai báo `falldet`; cấu hình nằm ngoài package và đường dẫn mặc định tương đối | Cài wheel/chạy ngoài thư mục gốc có thể thiếu cấu hình | Đóng gói config hoặc yêu cầu đường dẫn cấu hình tường minh |

Các nhận xét này là kết quả đọc mã, không phải khẳng định các lượt chạy cũ chưa từng được thực hiện. File cấu hình và metrics gốc sẽ giúp xác nhận thiết lập thực sự của từng run.

### 17.2. Các giới hạn về cách xử lý

**Một người mỗi luồng.** Có nhiều người thì chỉ một người được chọn. Không có bộ đệm hành động và cảnh báo riêng cho từng ID.

**Mất pose vẫn có đầu vào.** Khung không thấy người được điền 0, sau đó có thể nội suy/lấy mẫu lại và đưa vào mạng. Chưa có ngưỡng chất lượng chuỗi để từ chối dự đoán khi quá thiếu dữ liệu.

**Độ dài theo khung chưa bảo đảm cùng thời gian thật.** Dataset resample chuỗi nhưng không dùng `fps` để chuẩn hóa toàn bộ động học. Cửa sổ và các đặc trưng chênh lệch cần được kiểm soát thời lượng nếu kết hợp nguồn fps khác nhau.

**Chia group không đồng nghĩa chia theo người trong URFD.** Group chính là chuỗi video; mã không có ID người URFD để bảo đảm người test chưa xuất hiện ở train. OmniFall có thể dùng subject group hoặc split chính thức nếu dữ liệu cung cấp.

**Các tỷ lệ theo cửa sổ chưa phải chỉ số vận hành cảnh báo.** Chưa có đánh giá sự kiện liên tục, thời gian từ lúc ngã đến lúc báo hoặc số cảnh báo nhầm mỗi giờ. Nhiều cửa sổ của cùng một cú ngã cùng được tính là nhiều mẫu.

**Huấn luyện cần dữ liệu hợp lệ.** Một số trường hợp như train rỗng, test rỗng, số nhóm quá ít cho số fold, epoch bằng 0 hoặc stride không hợp lệ chưa được kiểm tra thông báo lỗi rõ từ đầu. Người chạy cần chuẩn bị cấu hình/dataset phù hợp.

**Độ tái lập chưa được khóa toàn bộ.** Mã có seed cho chia tập, PyTorch và augmentation, nhưng chưa có lockfile phiên bản thư viện hoặc thiết lập deterministic đầy đủ cho mọi backend GPU. Cùng seed chưa đủ bảo đảm trọng số giống từng bit trên mọi máy.

### 17.3. Đã có và chưa có

| Đã có trong mã | Chưa có trong bản dự án hiện tại |
|---|---|
| Chuẩn bị URFD, tích hợp nhãn OmniFall | Pipeline FDD hoàn chỉnh |
| YOLO Pose và nhập AlphaPose | Backend chạy OpenPose trực tiếp |
| Tiền xử lý dùng chung train/evaluate/demo | Chuẩn hóa thời gian vật lý đầy đủ giữa mọi nguồn |
| Nhiều bộ phân loại, kiểm định chéo | Theo dõi/phân loại nhiều người đồng thời |
| Đánh giá chéo dataset, tổng hợp metrics | Chỉ số sự kiện ngã và báo nhầm/giờ tự động |
| Demo OpenCV, lưu video có chú thích | Web/API, lưu lịch sử sự kiện, gửi thông báo |
| Lưu và nạp mô hình suy luận | Resume huấn luyện đầy đủ từ optimizer/epoch |

<a id="s18"></a>
## 18. Quy trình sử dụng và thứ tự nên đọc mã

### 18.1. Luồng tối thiểu để chạy từ đầu

Các lệnh dưới mô tả luồng đã có trong mã; cần cài đủ dependency trước. Trên Windows có thể chạy các lệnh Python trong PowerShell. Các file `.sh` cần Bash với môi trường Python tương ứng.

```powershell
# 1. Cài package trong môi trường Python đã có torch/torchvision phù hợp
python -m pip install -e ".[dev]"

# 2. Kiểm tra kỹ thuật bằng dữ liệu giả
python -m pytest

# 3. Tải URFD và tạo danh sách cửa sổ
python -m falldet.urfd --out data/urfd

# 4. Trích pose; dùng bản nhỏ để thử trước trên CPU
python -m falldet.extract_poses --videos data/urfd/videos --segments data/urfd/segments.csv --out data/poses/urfd --weights yolo11n-pose.pt --resize-width 0 --device cpu

# 5. Train một GRU nhỏ, ví dụ cấu hình nghiên cứu trong dự án
python -m falldet.train --out runs/gru128 model.name=gru model.gru.hidden=128 train.lr=0.001 train.epochs=200

# 6. Đánh giá trên split test đã lưu
python -m falldet.evaluate --run runs/gru128

# 7. Demo bằng webcam
python -m falldet.demo --run runs/gru128 --source 0 --weights yolo11n-pose.pt
```

Ví dụ kiểm định chéo và tổng hợp, sau khi pose đã sẵn sàng:

```powershell
python -m falldet.cv --out runs/cv/gru128 --folds 5 model.name=gru model.gru.hidden=128 train.lr=0.001 train.epochs=200
python -m falldet.summarize runs/cv --csv runs/cv/results.csv
```

Các ví dụ này chưa được thực thi trong lần lập báo cáo. Chúng dùng dữ liệu và chức năng có trong luồng chính, không tự tạo các CSV toàn video còn thiếu nêu ở mục 17.

### 18.2. Nếu muốn hiểu mã theo trình tự

1. Đọc `configs/default.yaml` để biết bài toán và các tham số đang dùng.
2. Đọc `urfd.py` để hiểu “một mẫu” và nhãn ngã được tạo thế nào.
3. Đọc `pose.py` và `extract_poses.py` để hiểu hình ảnh biến thành tọa độ ra sao.
4. Đọc `constants.py` và `preprocess.py` để hiểu mỗi số vào mạng mang ý nghĩa gì.
5. Đọc `dataset.py` để hiểu nhóm và cách tránh rò rỉ giữa các tập.
6. Đọc `models.py`, rồi `train.py` để hiểu mô hình học và checkpoint được chọn thế nào.
7. Đọc `metrics.py`, `evaluate.py`, `cv.py` để hiểu các con số đo điều gì.
8. Đọc `demo.py` để hiểu xác suất phân loại được biến thành cảnh báo ra sao.
9. Đọc các script và `BAO_CAO.md` để nối từng thí nghiệm với kết quả được ghi.

### 18.3. Bảng tra nhanh theo nhu cầu thay đổi

| Muốn thay đổi | Nơi cần xem |
|---|---|
| Ngã được định nghĩa thế nào | `urfd.window_label`, `omnifall.LABEL_MAPS` |
| Số khung, cách chuẩn hóa, thêm chuyển động | `preprocess.py`, phần `preprocess` trong YAML |
| Người nào trong ảnh được theo dõi | `pose.select_person` |
| Chất lượng/tốc độ trích khung xương | Tham số YOLO và `extract_poses.py` |
| Tỷ lệ train/test, group | `dataset.py`, `cv.py`, phần `data` trong YAML |
| Kiến trúc hoặc kích thước mô hình | `models.py`, phần `model` trong YAML |
| Epoch, batch, loss, optimizer, checkpoint | `train.py`, phần `train` trong YAML |
| Ngưỡng ngã, số lần liên tiếp, thời gian giữ cảnh báo | `demo.py` |
| Bảng kết quả nhiều run | `summarize.py` |
| Nội dung báo cáo kết quả và hình | `scripts/make_report.py` |

Phần mã đã tương đối đầy đủ cho một vòng nghiên cứu: chuẩn bị dữ liệu, trích pose, thử mô hình, đánh giá và demo. Trước khi dùng các kết quả để kết luận hiệu năng thực tế, bước cần hoàn thiện rõ nhất là phục hồi dữ liệu/metrics, đồng bộ lệnh tái hiện và đo cảnh báo trên video liên tục.

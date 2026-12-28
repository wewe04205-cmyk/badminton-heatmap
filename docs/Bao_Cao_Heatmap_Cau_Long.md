# Báo Cáo Bài Tập Cuối Kỳ: Tạo Heatmap Vùng Hoạt Động Của Vận Động Viên Cầu Lông

- Trường: Trường Đại học Công nghệ Kỹ thuật TP.HCM
- Giảng viên hướng dẫn: Thầy Bùi Hà Đức
- Nhóm thực hiện:
  - Huỳnh Hoàng Tuyên (`25134115`): Thu thập video, dữ liệu 2 lớp và huấn luyện `yolov8n.yaml`
  - Nguyễn Phước Vinh (`25134120`): Kiểm tra dữ liệu, chạy thực nghiệm đánh giá Validation và Test
  - Nguyễn Thanh Trường (`25134114`): Hiệu chuẩn 4 góc sân, ma trận Homography và xuất dữ liệu CSV
  - Phạm Minh Trí (`25134112`): Vẽ Heatmap chuẩn BWF, dựng video demo và tổng hợp báo cáo
- Video kiểm thử 10 phút: Kunlavut Vitidsarn (THA) vs Shi Yu Qi (CHN)

Bản báo cáo đầy đủ định dạng PDF (7 trang) được lưu tại [`Bao_Cao_Heatmap_Cau_Long.pdf`](Bao_Cao_Heatmap_Cau_Long.pdf). Dưới đây là bản tóm tắt nội dung chính để xem trực tiếp trên GitHub.

---

## 1. Giới thiệu bài toán và phương pháp thực hiện

Đề tài yêu cầu xây dựng bản đồ nhiệt (heatmap) vùng hoạt động của hai vận động viên cầu lông đánh đơn trong 10 phút thi đấu thực tế. Do camera truyền hình đặt cao phía sau ở góc nghiêng, hình ảnh sân bị biến dạng phối cảnh theo chiều sâu nên không thể đo trực tiếp khoảng cách bằng tọa độ pixel.

Để đáp ứng yêu cầu không dùng các thư viện nhận diện tư thế có sẵn (MediaPipe, OpenPose, YOLO-Pose) và không sử dụng bộ trọng số đã huấn luyện sẵn, nhóm thiết kế quy trình xử lý gồm 4 bước:

1. Xác định 4 góc ngoài cùng của sân đôi chuẩn BWF (`6.10 m x 13.40 m`) để tính ma trận biến đổi phối cảnh Homography `H`.
2. Tự chuẩn bị bộ dữ liệu 2 lớp (`player` và `feet`), khởi tạo mô hình từ file cấu trúc `yolov8n.yaml` với `pretrained=False` và huấn luyện trọng số mới hoàn toàn.
3. Chạy suy luận trên 10 phút video (5 FPS), ghép cặp khung bàn chân vào vận động viên, lọc các đối tượng ngoài sân, xoay tọa độ khi hai tay vợt đổi sân sang ván 2 (`t = 454.5s`) và loại bỏ bước nhảy chuyển cảnh (jump-cut).
4. Rời rạc hóa mặt sân thành lưới `220 x 240` ô, làm mượt Gaussian (`σ = 0.11 m`), nén dải động theo hàm lũy thừa `(D / D_max)^0.42` với ngưỡng tách nền `0.10 - 0.14` để vẽ heatmap và tính toán các vùng chiến thuật.

![Tổng quan phát hiện vận động viên và Heatmap 10 phút](../outputs/heatmap_comparison_panel.png)

---

## 2. Dữ liệu huấn luyện và quá trình xử lý kỹ thuật

### 2.1. Thu thập dữ liệu đa sân

Ban đầu nhóm thử nghiệm với một số clip từ giải India Open và Malaysia Masters nhưng gặp hiện tượng phản quang đèn trần trên mặt sân và hụt góc dưới, làm nhiễu bước tách nền. Nhóm chuyển sang chọn 4 giải đấu có mặt thảm lì và ánh sáng đều gồm Japan Open (90 ảnh), Korea Open (82 ảnh), China Masters (90 ảnh) và HYLO Open sân xanh dương (90 ảnh), tổng cộng 352 ảnh chia thành `282` ảnh Train và `70` ảnh Validation. Riêng `45` ảnh từ trận Kunlavut Vitidsarn vs Shi Yu Qi (Paris) được tách hoàn toàn làm tập Test độc lập.

### 2.2. Lý do chọn bài toán 2 lớp (`player` và `feet`)

Nếu chỉ phát hiện duy nhất khung bao toàn thân `player`, khi vận động viên chùng gối đánh cầu thấp hoặc giơ tay với cầu sang ngang, cạnh đáy của khung toàn thân thường bị kéo rộng sang một bên thay vì nằm đúng vị trí bàn chân tiếp đất. Bổ sung thêm lớp `feet` ôm phần thấp nhất (10% đến 19% chiều cao người) giúp định vị sát điểm chạm đất hơn. Trong quá trình tạo nhãn từ trừ nền Lab, nhóm cũng bổ sung bộ lọc loại các khung hình có từ 3 người trở lên trong sân để tránh nhận nhầm nhân viên lau sân giữa giờ (gặp ở clip Korea Open).

### 2.3. Hiệu chuẩn Homography

Nhóm xác định tọa độ 4 góc ngoài cùng trên khung hình test Paris gồm `TL(402.13, 304.44)`, `TR(864.30, 304.44)`, `BR(1066.31, 682.09)` và `BL(201.84, 682.09)`. Ở bước thử nghiệm đầu tiên, cạnh trên của sân bị dải lưới ngang che khuất nên thuật toán tự động từng bắt nhầm xuống vạch giao cầu ngắn (sai số `10.47 cm`). Sau khi giới hạn lại vùng thảm trung tâm kết hợp hồi quy đường thẳng Huber và tinh chỉnh đỉnh vạch trắng sub-pixel, sai số tái chiếu trung bình trên 10 giao điểm chuẩn BWF giảm xuống còn `1.35 px` (`4.34 cm`), trong đó 8/10 giao điểm chữ thập (`+`) đạt từ `0.19` đến `1.36 px` (`1.14` đến `2.22 cm`).

---

## 3. Kết quả thực nghiệm

### 3.1. Độ chính xác mô hình YOLOv8n (`pretrained=False`, 150 epochs, `imgsz=640`, GPU T4)

| Tập đánh giá / Lớp | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| Validation - Tổng | 0.975 | 0.957 | 0.974 | 0.702 |
| Validation - `player` | 0.993 | 0.992 | 1.000 | 0.820 |
| Validation - `feet` | 0.956 | 0.921 | 0.948 | 0.584 |
| Test độc lập (Paris) - Tổng | 0.891 | 0.852 | 0.870 | 0.452 |
| Test độc lập (Paris) - `player` | 0.912 | 0.878 | 0.897 | 0.500 |
| Test độc lập (Paris) - `feet` | 0.871 | 0.825 | 0.843 | 0.404 |

Thời gian huấn luyện 150 epochs hết `12.69 phút` (tốt nhất tại epoch 126), file trọng số `models/best.pt` nặng `5.95 MB`, tốc độ suy luận trên CPU Intel Core i5-8265U đạt `7.56 FPS`.

![Biểu đồ các chỉ số huấn luyện qua 150 epochs](../outputs/training_results/results.png)

### 3.2. Heatmap 10 phút và nhận xét chiến thuật

Trên `3,000` khung hình (5 FPS), hệ thống ghi nhận `5,836` điểm tọa độ bàn chân (`97.41%` định vị trực tiếp bằng lớp `feet`, `151` điểm dùng cạnh đáy `player` dự phòng khi bị che khuất).

| Vận động viên | Số điểm | Chân trực tiếp | Cách lưới TB | Lưới / Giữa / Cuối | Trái / Giữa / Phải | Quãng đường (đã lọc cut) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Kunlavut Vitidsarn | 2,966 | 98.89% | 3.93 m | 3.8% / 77.1% / 19.1% | 20.3% / 70.9% / 8.8% | 934.6 m |
| Shi Yu Qi | 2,870 | 95.89% | 3.56 m | 9.8% / 74.0% / 16.2% | 17.5% / 71.8% / 10.7% | 1,009.0 m |

![Heatmap tổng hợp toàn sân trong 10 phút](../outputs/heatmap_full_court.png)

Qua bản đồ nhiệt và bảng thống kê, cả hai vận động viên đều tập trung hơn 70% thời gian quanh trục giữa sân để kịp bao quát bốn góc. Shi Yu Qi di chuyển nhiều hơn gần khu vực lưới (`9.8%` thời gian ở vùng trên lưới, khoảng cách trung bình `3.56 m`, quãng đường `1,009.0 m`), còn Kunlavut Vitidsarn giữ cự ly lùi sâu hơn (`3.93 m`, vùng cuối sân `19.1%`) thiên về lối đánh điều cầu và phòng thủ phản công.

---

## 4. Hạn chế và hướng phát triển

- Khi vận động viên bật nhảy đập cầu, bàn chân rời khỏi mặt phẳng sân (`Z > 0`) làm phép chiếu Homography bị dịch nhẹ về phía sau; có thể cải thiện bằng cách phát hiện pha nhảy dựa trên thay đổi đột biến của tọa độ đứng.
- Khi vận động viên sân xa đứng sát lưới dễ bị đối phương ở sân gần che khuất; có thể kết hợp thêm bộ lọc Kalman hoặc ByteTrack để duy trì quỹ đạo mượt hơn.
- Nhận diện màu áo để mở rộng sang nội dung đánh đôi (4 vận động viên) và tự động phát hiện thời điểm đổi sân mà không cần nhập tay mốc thời gian.

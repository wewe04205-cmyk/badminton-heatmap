# BÁO CÁO BÀI TẬP CUỐI KỲ
## Tạo Heatmap Vùng Hoạt Động Của Vận Động Viên Cầu Lông

- **Nhóm thực hiện (4 sinh viên):** `[Họ tên SV 1 — MSSV 1]`, `[Họ tên SV 2 — MSSV 2]`, `[Họ tên SV 3 — MSSV 3]`, `[Họ tên SV 4 — MSSV 4]`
- **Giảng viên hướng dẫn:** `[Họ tên giảng viên]`
- **Dữ liệu kiểm thử 10 phút:** Kunlavut Vitidsarn (THA) vs Shi Yu Qi (CHN) — góc camera cố định toàn sân
- **Cam kết:** **Không** sử dụng MediaPipe, OpenPose, MoveNet, MMPose, YOLO-Pose hay bất kỳ thư viện phát hiện tư thế có sẵn nào.

---

## 1. Giới thiệu bài toán và mục tiêu

Bản đồ nhiệt (heatmap) vùng hoạt động là công cụ trực quan quan trọng giúp đánh giá vị trí phòng thủ trung tâm (*base position*), xu hướng lên lưới / lùi sâu và mật độ di chuyển của vận động viên cầu lông. Thách thức lớn nhất khi xử lý video quay thực tế là camera thường đặt cao phía sau ở **góc nghiêng** thay vì vuông góc từ trên xuống, khiến tọa độ pixel bị méo phối cảnh mạnh.

Hệ thống đề xuất gồm 4 giai đoạn nối tiếp:
1. **Hiệu chuẩn 4 góc sân & Homography:** Tìm 4 góc ngoài cùng của sân đôi chuẩn BWF (`6.10 m × 13.40 m`) và tính ma trận biến đổi phối cảnh `H` (từ pixel sang mét).
2. **Phát hiện 2 lớp (`player` + `feet`):** Sử dụng mô hình **YOLOv8n** tự huấn luyện trên bộ dữ liệu đa sân để nhận diện đồng thời toàn thân VĐV và vùng bàn chân tiếp đất.
3. **Chiếu tọa độ thực & xử lý đổi sân:** Ánh xạ điểm chạm đất bàn chân qua `H`, lọc trọng tài/giám biên ngoài sân, chuẩn hóa hướng sân sau mốc đổi sân Set 1 → Set 2 (`t = 454.5s`) và gắn cờ bước nhảy chuyển cảnh (*jump-cut*).
4. **Thống kê 10 phút & trực quan hóa:** Ước lượng mật độ Gaussian 2D (`σ = 0.23 m`), xuất bộ heatmap chuẩn BWF, biểu đồ chiến thuật và video demo `< 2 phút`.

![Tổng quan luồng xử lý](../outputs/heatmap_comparison_panel.png)

---

## 2. Cơ sở lý thuyết

### 2.1. Mô hình phát hiện đối tượng YOLOv8
YOLOv8 là kiến trúc detector một giai đoạn *anchor-free* gồm Backbone CSPDarknet cải tiến (khối C2f), Neck PAN-FPN hợp nhất đặc trưng đa tỉ lệ (giúp bắt tốt cả VĐV sân gần lẫn bàn chân nhỏ ở sân xa) và Decoupled Head tách nhánh phân loại (BCE Loss) và hồi quy khung bao (CIoU + DFL Loss). Bản `YOLOv8n` (~3.0M tham số, file `best.pt` nặng `6.16 MB`) tối ưu cho suy luận nhanh trên CPU và dễ dàng lưu trữ trực tiếp trên GitHub.

### 2.2. Biến đổi xạ ảnh Homography
Vì mặt sân cầu lông nằm trên một mặt phẳng duy nhất (`Z = 0`), tọa độ ảnh `(u, v)` và tọa độ thực `(X, Y)` liên hệ qua ma trận `H` kích thước `3 × 3`:

$$[sX,\ sY,\ s]^T = H \cdot [u,\ v,\ 1]^T$$

Từ 4 góc sân đôi chuẩn BWF — `TL(0, 0)`, `TR(6.10, 0)`, `BR(6.10, 13.40)`, `BL(0, 13.40)` — `H` được giải duy nhất bằng thuật toán DLT (`cv2.findHomography`). Sử dụng **tâm cạnh đáy của vùng `feet`** thay cho tâm thân người giúp triệt tiêu sai số chiều cao (~0.9–1.0 m) vốn có thể làm lệch vị trí từ 40 cm đến hơn 1 m dưới góc nhìn nghiêng.

### 2.3. Ước lượng mật độ Gaussian 2D
Tập `N` điểm tọa độ bàn chân `(Xᵢ, Yᵢ)` được lượng tử hóa lên lưới sân đều và làm mượt bằng nhân Gaussian 2D (`σ = 0.23 m`), sau đó chuẩn hóa về `[0, 1]` và ánh xạ sang thang màu nóng trong suốt trên nền sân chuẩn BWF.

---

## 3. Phương pháp thực hiện

### 3.1. Bộ dữ liệu đa sân và gán nhãn 2 lớp (không dùng Pose)
Bốn video đánh đơn camera cố định, mặt sân lì không chói bóng từ 4 giải BWF khác nhau được dùng làm tập Train/Val; video thứ 5 (`Kunlavut Vitidsarn vs Shi Yu Qi`, kênh Badminton Men) được tách hoàn toàn làm tập Test độc lập.

| Tập dữ liệu / Nguồn video | Số ảnh | `player` | `feet` | Màu thảm sân / Vai trò |
| :--- | :---: | :---: | :---: | :--- |
| Daihatsu Japan Open 2026 (Court 3) | 90 | 180 | 180 | Xanh lá (Train/Val) |
| Victor Korea Open 2026 (Court 3) | 82 | 164 | 164 | Xanh lá (Train/Val) |
| Li-Ning China Masters 2026 (Court 3) | 90 | 180 | 180 | Xanh ngọc (Train/Val) |
| HYLO Open 2026 (Court 2) | 90 | 180 | 180 | Xanh dương (Train/Val) |
| **Tổng Train (80%) / Val (20%)** | **282 / 70** | **564 / 140** | **564 / 140** | Chia phân tầng theo sân |
| Paris — Kunlavut vs Shi Yu Qi (Test) | 45 | 90 | 90 | Xanh lá (Test độc lập) |

Quy trình gán nhãn tự động (`src/auto_annotate_dataset.py`) hoàn toàn **không dùng Pose**: tính ảnh nền trung vị theo thời gian để tách VĐV khỏi mặt sân, đề xuất vùng người ứng viên bằng COCO class `person` rồi lọc chặt theo đa giác sân (tự loại trọng tài/giám biên/nhân viên lau sân khi ≥ 3 người trong sân), tách bóng người trong không gian màu Lab (khử bóng đổ trung tính) để xác định khung bao `feet` (10%–19% đáy người), sau đó kiểm duyệt trực quan trên contact sheet (`P=2, F=2` trên 100% ảnh).

![Ảnh mẫu bộ dữ liệu 2 lớp](../data/sample_annotated_grid.jpg)

### 3.2. Hiệu chuẩn 4 góc sân và sai số Homography
Trên video test (`1280×720`), 4 góc ngoài cùng được phát hiện tự động và tinh chỉnh theo đỉnh vạch trắng sub-pixel:
- `TL = (402.13, 304.44)`
- `TR = (864.30, 304.44)`
- `BR = (1066.31, 682.09)`
- `BL = (201.84, 682.09)`

Kiểm chứng chiếu ngược trên **10 giao điểm nội sân chuẩn BWF**:
- **Sai số trung bình:** **`1.35 px` (`4.34 cm`)**
- **8/10 giao điểm chữ thập (+):** **`0.19 – 1.36 px` (`1.14 – 2.22 cm`)**
- **2 giao điểm chữ T giữa sân (`far_short_center`, `near_short_center`):** `3.39 – 4.74 px` (`15.21 – 15.31 cm`) do thuật toán dò đỉnh trắng tự động lệch nhẹ theo nhánh vạch dọc của chữ T.

![Kiểm chứng chiếu ngược vạch BWF](../outputs/court_calibration_verify.jpg)

### 3.3. Ghép cặp bàn chân, đổi sân và lọc bước nhảy
Pipeline `src/track_and_project.py` chỉ chạy mô hình tự train `models/best.pt` ở tốc độ lấy mẫu `5.0 FPS`:
- Ghép `feet` vào `player` theo vùng 45% đáy người; nếu bị che khuất tạm thời thì dùng fallback cạnh đáy `player` dịch lên 2% chiều cao.
- Lọc đối tượng ngoài biên sân mở rộng (`±0.80 m`) và giữ tối đa 1 VĐV sân xa (`Y < 6.70 m`) + 1 VĐV sân gần (`Y ≥ 6.70 m`).
- Xử lý đổi sân Set 1 → Set 2 tại `t = 454.5s` (`07:34.5`): Set 1 Kunlavut đứng sân gần, Shi Yu Qi đứng sân xa; sang Set 2 hoán đổi nhãn và xoay 180° quanh tâm sân (`X_norm = 6.10 − X`, `Y_norm = 13.40 − Y`) để gom 10 phút về một nửa sân chuẩn.
- Gắn cờ `is_cut = True` khi dịch chuyển `> 1.50 m` hoặc `Δt > 0.75 s` giữa hai mẫu liên tiếp để thống kê quãng đường không bị ảnh hưởng bởi *jump-cut* giữa các pha cầu.

---

## 4. Thực nghiệm và kết quả

### 4.1. Kết quả huấn luyện mô hình YOLOv8n
Cấu hình huấn luyện: `imgsz=416`, `batch=8`, `epochs=30`, `fliplr=0.5`, `flipud=0.0`, `degrees=0.0`, `hsv_v=0.25`, `mosaic=0.5`, CPU Intel Core i5-8265U (thời gian `42.28 phút`, trọng số `6.16 MB`, tốc độ suy luận **`17.47 FPS`**).

| Tập đánh giá / Lớp | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| Validation — Tổng | 0.976 | 0.964 | **0.967** | 0.707 |
| Validation — `player` | 0.991 | 1.000 | **1.000** | 0.852 |
| Validation — `feet` | 0.961 | 0.929 | **0.933** | 0.562 |
| Test độc lập (Paris) — Tổng | 0.954 | 0.937 | **0.955** | 0.640 |
| Test độc lập (Paris) — `player` | 0.989 | 0.985 | **0.994** | 0.755 |
| Test độc lập (Paris) — `feet` | 0.918 | 0.889 | **0.916** | 0.525 |

![Biểu đồ huấn luyện YOLOv8n](../outputs/training_results/results.png)

![Kết quả phát hiện thực tế trên video test Paris](../outputs/sample_tracking_frame.jpg)

### 4.2. Thống kê Heatmap 10 phút và phân tích chiến thuật
Qua `3,000` khung hình (`00:00 – 10:00`), hệ thống thu được **`5,869` điểm tọa độ bàn chân** — **`98.18%`** định vị trực tiếp từ bộ phát hiện `feet` tự train (`5,762` trực tiếp, `107` fallback).

| Vận động viên | Số điểm | Chân trực tiếp | Vị trí TB (X, cách lưới) | Lưới / Giữa / Cuối | Trái / Giữa / Phải | Quãng đường* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kunlavut Vitidsarn** | 2,978 | 99.19% | (2.89 m, 3.94 m) | 3.8% / 77.6% / 18.6% | 20.9% / 71.5% / 7.7% | 950.0 m |
| **Shi Yu Qi** | 2,891 | 97.13% | (2.96 m, 3.60 m) | 8.0% / 76.4% / 15.7% | 17.1% / 72.2% / 10.7% | 1,023.2 m |

*\*Quãng đường tính sau khi loại bỏ các bước nhảy chuyển pha (`jump-cut`).*

![Heatmap toàn sân 10 phút](../outputs/heatmap_full_court.png)

![Phân bố chiến thuật dọc/ngang](../outputs/tactical_zones_chart.png)

**Nhận xét chiến thuật:** Cả hai VĐV đều neo giữ chặt khu vực trung tâm sân (> 71% chiều ngang, > 76% vùng giữa sân) đúng nguyên tắc *base position*. Tuy nhiên, **Shi Yu Qi** đứng gần lưới hơn (`3.60 m` so với `3.94 m`) với thời lượng áp sát lưới gấp đôi (`8.0%` so với `3.8%`) và quãng đường hoạt động lớn hơn (`1,023.2 m`), thể hiện rõ lối đánh chủ động dâng cao tấn công. Ngược lại, **Kunlavut Vitidsarn** giữ vị trí sâu hơn về phía cuối sân (`18.6%` so với `15.7%`), phản ánh phong cách phòng thủ – điều cầu bền bỉ.

---

## 5. Kết luận và hướng phát triển

**Kết quả đạt được:**
- Hoàn thiện toàn bộ pipeline từ hiệu chuẩn sân, xây dựng dữ liệu, huấn luyện mô hình 2 lớp `YOLOv8n`, thống kê 10 phút đến video demo `< 2 phút` — tuân thủ 100% ràng buộc không dùng thư viện Pose Estimation.
- Độ chính xác cao và ổn định trên video chưa từng thấy (`mAP@50 = 0.955`, sai số Homography trung bình `4.34 cm`, `98.18%` định vị trực tiếp bằng `feet`).

**Hạn chế & hướng phát triển:**
- Khi VĐV nhảy đập cầu (rời khỏi mặt phẳng `Z = 0`), điểm chiếu Homography có thể lệch nhẹ dọc trục sâu — có thể cải thiện bằng thuật toán phát hiện pha bật nhảy theo thời gian.
- Tích hợp theo vết đa đối tượng (ByteTrack / Kalman filter) và nhận diện màu áo tự động để mở rộng sang đánh đôi (4 VĐV) và tự động phát hiện thời điểm đổi sân / cắt cảnh quay mặt.

---

## Tài liệu tham khảo
1. Ultralytics, *YOLOv8 Documentation & Architecture*, https://docs.ultralytics.com/, 2023–2026.
2. R. Hartley & A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
3. Badminton World Federation (BWF), *Laws of Badminton — Section 1: Court and Court Equipment*, 2024.
4. OpenCV Team, *Camera Calibration and Homography Documentation*, https://docs.opencv.org/.
5. Virtanen et al., *SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python*, Nature Methods, 2020.

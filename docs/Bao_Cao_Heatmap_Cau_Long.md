# BÁO CÁO BÀI TẬP CUỐI KỲ
## Tạo Heatmap Vùng Hoạt Động Của Vận Động Viên Cầu Lông

- **Đơn vị:** Trường Đại học Công nghệ kỹ thuật TP.HCM
- **Nhóm thực hiện (4 sinh viên):**
  - Huỳnh Hoàng Tuyên (`25134115`) — Nguồn video, dữ liệu 2 lớp & huấn luyện `yolov8n.yaml` from scratch
  - Nguyễn Phước Vinh (`25134120`) — Kiểm soát dữ liệu, huấn luyện mô hình & đánh giá chỉ số
  - Nguyễn Thanh Trường (`25134114`) — Hiệu chuẩn 4 góc sân, ma trận Homography & xuất CSV
  - Phạm Minh Trí (`25134112`) — Vẽ Heatmap BWF, video demo (`< 2 phút`) & tổng hợp báo cáo
- **Giảng viên hướng dẫn:** Bùi Hà Đức
- **Repository GitHub:** https://github.com/wewe04205-cmyk/badminton-heatmap
- **Dữ liệu kiểm thử 10 phút:** Kunlavut Vitidsarn (THA) vs Shi Yu Qi (CHN) — góc camera cố định toàn sân
- **Cam kết:** **Không** sử dụng MediaPipe/thư viện Pose có sẵn và **không** sử dụng trọng số YOLO học sẵn (`yolov8n.yaml`, **`pretrained=False`**).

---

## 1. Giới thiệu bài toán và mục tiêu
Hệ thống tự động tạo heatmap vùng hoạt động cho 2 VĐV đánh đơn trong 10 phút thi đấu thực tế từ video camera góc nghiêng gồm 4 giai đoạn:
1. Hiệu chuẩn 4 góc sân & tính ma trận Homography `H` (`6.10 m × 13.40 m`).
2. Phát hiện 2 lớp (`player` + `feet`) bằng kiến trúc **`yolov8n.yaml` huấn luyện 100% từ đầu (`pretrained=False`)**.
3. Chiếu điểm chạm đất bàn chân qua `H`, lọc trọng tài ngoài sân, xoay tọa độ khi đổi sân Set 1 → Set 2 (`t = 454.5s`), lọc *jump-cut*.
4. Ước lượng mật độ Gaussian 2D (`σ = 0.11 m`, nén lũy thừa `γ = 0.42`, tách nền `0.10–0.14`), xuất Heatmap BWF, biểu đồ chiến thuật và video demo `< 2 phút` (2 cửa sổ).

![Tổng quan luồng xử lý](../outputs/heatmap_comparison_panel.png)

---

## 2. Cơ sở lý thuyết
- **YOLOv8 (`yolov8n.yaml`, `pretrained=False`):** Backbone CSPDarknet (C2f) + Neck PAN-FPN + Decoupled Head (`CIoU + DFL + BCE Loss`), khởi tạo trọng số ngẫu nhiên hoàn toàn (~3.0M tham số, file `best.pt` = `5.95 MB`).
- **Homography (`3 × 3`):** `[sX, sY, s]ᵀ = H · [u, v, 1]ᵀ`, giải từ 4 góc ngoài sân đôi chuẩn BWF `TL(0,0)`, `TR(6.10,0)`, `BR(6.10,13.40)`, `BL(0,13.40)` bằng `cv2.findHomography`.
- **Gaussian Heatmap 2D:** Lượng tử hóa 5,836 điểm bàn chân trên lưới `220 × 240`, làm mượt Gaussian (`σ = 0.11 m`), nén dải động lũy thừa `(D / D_max)^0.42` và ngưỡng tách nền `0.10–0.14` để hiển thị rõ cả bước chân ở lưới/biên/cuối sân lẫn cụm vị trí trung tâm.

---

## 3. Phương pháp thực hiện & Quá trình lý giải kỹ thuật

### 3.1. Bộ dữ liệu đa sân (2 lớp: `player` + `feet`)
- **Train / Val (4 sân không chói bóng):** Japan Open (90 ảnh), Korea Open (82 ảnh), China Masters (90 ảnh), HYLO Open sân xanh dương (90 ảnh) → **282 train / 70 val** (`564 / 140` nhãn mỗi lớp).
- **Test độc lập (Paris — `Kunlavut vs Shi Yu Qi`):** **45 ảnh** (`90` `player`, `90` `feet`).

### 3.2. Hiệu chuẩn 4 góc sân & sai số Homography
- `TL(402.13, 304.44)`, `TR(864.30, 304.44)`, `BR(1066.31, 682.09)`, `BL(201.84, 682.09)`.
- Sai số tái chiếu trung bình trên 10 giao điểm BWF: **`1.35 px` (`4.34 cm`)** (8/10 giao điểm chữ thập: **`0.19 – 1.36 px` / `1.14 – 2.22 cm`**).

### 3.3. Ghép cặp bàn chân, đổi sân & lọc bước nhảy
- Ghép `feet` vào `player` (vùng 45% đáy); fallback cạnh đáy `player` khi bị lưới/người che khuất.
- Xoay 180° tọa độ sau mốc đổi sân **`t = 454.5s`** (`07:34.5`), gắn cờ `is_cut = True` nếu dịch chuyển `> 1.50 m` hoặc `Δt > 0.75 s`.

### 3.4. Quá trình thực nghiệm và lý giải các quyết định kỹ thuật
- **Loại nguồn chói bóng:** Đã thử và loại bỏ *India Open 2026* & *Malaysia Masters 2026* do phản quang đèn trần mạnh và hơi cắt góc dưới sân; thay bằng 4 sân thảm lì không chói.
- **Vì sao chọn 2 lớp (`player` + `feet`) và `pretrained=False`:** Nhãn `feet` khắc phục sai số khi VĐV sải chân hoặc giơ tay lệch bên. Dùng `yolov8n.yaml` + `pretrained=False` tuân thủ tuyệt đối yêu cầu không dùng trọng số học sẵn của MediaPipe hay YOLO.
- **Các lỗi thực tế đã xử lý:** (i) Cạnh trên sân test bị lưới che (giảm sai số từ `10.47 cm` → `4.34 cm` nhờ hồi quy Huber + đỉnh vạch trắng sub-pixel); (ii) Nhân viên lau sân đi vào giữa giờ ở clip Korea (loại tự động khi ≥ 3 người trong sân); (iii) Xử lý đổi sân giữa Set 1 → Set 2 ở `t = 454.5s`.

---

## 4. Thực nghiệm và kết quả

### 4.1. Kết quả huấn luyện `yolov8n.yaml` From Scratch (150 epochs, `imgsz=640`, Tesla T4 GPU)
| Tập đánh giá / Lớp | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| Validation — Tổng | 0.975 | 0.957 | **0.974** | 0.702 |
| Validation — `player` | 0.993 | 0.992 | **1.000** | 0.820 |
| Validation — `feet` | 0.956 | 0.921 | **0.948** | 0.584 |
| Test độc lập (Paris) — Tổng | 0.891 | 0.852 | **0.870** | 0.452 |
| Test độc lập (Paris) — `player` | 0.912 | 0.878 | **0.897** | 0.500 |
| Test độc lập (Paris) — `feet` | 0.871 | 0.825 | **0.843** | 0.404 |

![Biểu đồ huấn luyện từ đầu 150 epochs](../outputs/training_results/results.png)

### 4.2. Heatmap 10 phút & phân tích chiến thuật
Qua `3,000` frames (`5 FPS`), thu được **`5,836` điểm tọa độ bàn chân** (`97.41%` định vị trực tiếp bằng `feet`, `151` fallback).

| Vận động viên | Số điểm | Chân trực tiếp | Cách lưới TB | Lưới / Giữa / Cuối | Trái / Giữa / Phải | Quãng đường* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kunlavut Vitidsarn** | 2,966 | 98.89% | 3.93 m | 3.8% / 77.1% / 19.1% | 20.3% / 70.9% / 8.8% | 934.6 m |
| **Shi Yu Qi** | 2,870 | 95.89% | 3.56 m | 9.8% / 74.0% / 16.2% | 17.5% / 71.8% / 10.7% | 1,009.0 m |

![Heatmap toàn sân 10 phút](../outputs/heatmap_full_court.png)

**Nhận xét chiến thuật:** Shi Yu Qi chủ động dâng gần lưới hơn (`3.56 m` so với `3.93 m`, thời lượng trên lưới `9.8%` cao hơn rõ so với `3.8%`) và di chuyển tổng quãng đường lớn hơn (`1,009.0 m`), trong khi Kunlavut Vitidsarn giữ vị trí sâu hơn về phía cuối sân (`19.1%` so với `16.2%`), đúng với bản sắc phòng thủ – điều cầu bền bỉ.

---

## 5. Kết luận & hướng phát triển
- Hoàn thành đầy đủ sản phẩm tuân thủ nghiêm ngặt quy định không dùng thư viện Pose và không dùng trọng số học sẵn (`pretrained=False`), `best.pt` nhẹ `5.95 MB`.
- Hướng phát triển: phát hiện pha bật nhảy đập cầu rời mặt phẳng `Z = 0`, tích hợp ByteTrack/Kalman filter và mở rộng cho đánh đôi (4 VĐV).

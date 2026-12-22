# Heatmap Vùng Hoạt Động Của Vận Động Viên Cầu Lông

Hệ thống hoàn chỉnh tự động tạo **bản đồ nhiệt (heatmap) vùng di chuyển** của 2 vận động viên đánh đơn trong **10 phút thi đấu thực tế** từ video camera góc nghiêng —  KHÔNG dùng trọng số YOLO học sẵn 

![So sánh phát hiện VĐV & Heatmap 10 phút](outputs/heatmap_comparison_panel.png)

## Điểm nổi bật & Tuân thủ yêu cầu môn học
- **Không dùng Pose Estimation có sẵn:** Tuyệt đối không dùng MediaPipe, OpenPose, MoveNet, MMPose hay YOLO-Pose.
- **Huấn luyện 100% từ đầu (`From Scratch`):** Chỉ mượn khung kiến trúc **`yolov8n.yaml`** với **`pretrained=False`** (trọng số khởi tạo ngẫu nhiên hoàn toàn, xuất phát từ `mAP = 0.0`) và tự huấn luyện **150 epochs** trên GPU Tesla T4 (Google Colab). Trọng số xuất ra `models/best.pt` chỉ nặng **5.95 MB**.
- **Chiếu tọa độ thực chuẩn BWF bằng Homography:** Tự động phát hiện & tinh chỉnh 4 góc sân về cấp độ sub-pixel (hỗ trợ cả công cụ chọn tay `--interactive` có kính lúp 4×), chiếu điểm chạm đất của bàn chân từ pixel sang mét trên sân chuẩn `6.10 m × 13.40 m`.
- **Thống kê trọn 10 phút & xử lý đổi sân:** Chạy trên video độc lập `Kunlavut Vitidsarn vs Shi Yu Qi` (`00:00 – 10:00`), tự động xoay chuẩn hóa tọa độ khi đổi sân Set 1 → Set 2 (`t = 454.5s`) và lọc bước nhảy chuyển cảnh (`jump-cut`).

---

## Kết quả định lượng thực tế

### 1. Hiệu chuẩn Homography (Video test Paris — `1280×720`)
- **Sai số tái chiếu trung bình (10 giao điểm nội sân BWF):** **`1.35 px` (`4.34 cm`)**
- **8/10 giao điểm chữ thập (+):** **`0.19 – 1.36 px` (`1.14 – 2.22 cm`)**

### 2. Đánh giá mô hình `yolov8n.yaml` Train Từ Đầu (`pretrained=False`, 150 epochs, `imgsz=640`, Tesla T4 GPU)
| Tập đánh giá / Lớp | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| Validation — Tổng | 0.975 | 0.957 | **0.974** | 0.702 |
| Validation — `player` | 0.993 | 0.992 | **1.000** | 0.820 |
| Validation — `feet` | 0.956 | 0.921 | **0.948** | 0.584 |
| Test độc lập (Paris) — Tổng | 0.891 | 0.852 | **0.870** | 0.452 |
| Test độc lập (Paris) — `player` | 0.912 | 0.878 | **0.897** | 0.500 |
| Test độc lập (Paris) — `feet` | 0.871 | 0.825 | **0.843** | 0.404 |

- **Thời gian huấn luyện (150 epochs, T4 GPU):** `12.69 phút` (`best_epoch = 126`)
- **Tốc độ suy luận CPU (Intel Core i5-8265U, `imgsz=640`):** `7.56 FPS`
- **Tỷ lệ định vị bàn chân trực tiếp trên 10 phút video (3,000 frames):** **`97.41%`** (`5,685 / 5,836` điểm; chỉ `151` lần fallback).

### 3. Phân tích chiến thuật 10 phút (`Kunlavut Vitidsarn vs Shi Yu Qi`)
| Vận động viên | Điểm tọa độ | Chân trực tiếp | Khoảng cách TB tới lưới | Trên lưới / Giữa sân / Cuối sân | Quãng đường (đã lọc cut) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Kunlavut Vitidsarn** | 2,966 | 98.89% | 3.93 m | 3.8% / 77.1% / 19.1% | 934.6 m |
| **Shi Yu Qi** | 2,870 | 95.89% | 3.56 m | 9.8% / 74.0% / 16.2% | 1,009.0 m |

---

## Test nhanh trên video cầu lông bất kỳ (Google Colab 1-Click)
Muốn chạy thử mô hình `models/best.pt` tự train trên một trận đấu khác mà không cần cài Python trên máy? Mở trực tiếp notebook chuyên dụng (có sẵn công cụ **click tay 4 góc sân** nếu góc quay khó):

- **[Mở trên Google Colab (`notebooks/test_any_video_colab.ipynb`)](https://colab.research.google.com/github/wewe04205-cmyk/badminton-heatmap/blob/main/notebooks/test_any_video_colab.ipynb)**

---

## Hướng dẫn chạy lại nhanh

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Cắt ảnh tạo dataset từ video riêng (mỗi thành viên đổi --prefix tv1..tv4)
python src/extract_frames.py --video match.mp4 --output data/frames --prefix tv1 --count 120

# 2b. (Tùy chọn) Tự động gán nhãn 2 lớp (player, feet) thuần OpenCV (trừ nền Lab + khử bóng + lọc đa giác sân)
python src/label_by_bg_subtraction.py --video match.mp4 --calibration configs/court_corners_train.json --out-dir dataset_yolo/train --prefix japan --max-samples 90 --grid-out outputs/sample_label_grid.jpg

# 3. Huấn luyện từ đầu (hoặc chạy notebooks/train_yolo_colab.ipynb trên Colab GPU T4)
python src/train_model.py --data dataset_yolo/data.yaml --model yolov8n.yaml --epochs 150 --imgsz 640 --batch 16 --project runs --export-best models/best.pt --results-dir outputs/training_results

# 4. Hiệu chuẩn 4 góc sân (bỏ --interactive để chạy tự động; dùng calibrate_all_train.py cho 4 clip train)
python src/court_calibration.py --video test.mp4 --output-json configs/court_corners_test.json --verify-img outputs/court_calibration_verify.jpg --interactive

# 5. Chạy suy luận 10 phút bằng model tự train
python src/track_and_project.py --video test.mp4 --weights models/best.pt --calibration configs/court_corners_test.json --output-csv outputs/positions_10min.csv --imgsz 640 --swap-times 454.5

# 6. Xuất Heatmap & biểu đồ thống kê chiến thuật
python src/generate_heatmap.py --csv outputs/positions_10min.csv --output-dir outputs --sample-frame outputs/sample_tracking_frame.jpg
```

> **Lưu ý về dữ liệu huấn luyện:** Thư mục ảnh `dataset_yolo/` (397 ảnh từ 4 trận train `japan`, `korea`, `china`, `hylo_blue` + tập test Paris độc lập) được loại trừ qua `.gitignore` để giữ repository gọn nhẹ. Có thể tái lập bước gán nhãn 2 lớp bằng [`src/label_by_bg_subtraction.py`](src/label_by_bg_subtraction.py) (thuần OpenCV, không dùng thư viện Pose hay model học sẵn) và hiệu chuẩn hàng loạt 4 clip train bằng [`src/calibrate_all_train.py`](src/calibrate_all_train.py).

## Cấu trúc thư mục chính
- `src/extract_frames.py` — Cắt ảnh định kỳ từ video thi đấu.
- `src/court_calibration.py` — Hiệu chuẩn 4 góc sân (tự động hoặc `--interactive`) & kiểm chứng Homography.
- `src/calibrate_all_train.py` — Hiệu chuẩn hàng loạt 4 clip train (`train_japan`, `train_korea`, `train_china`, `train_hylo_blue`).
- `src/label_by_bg_subtraction.py` — Tự gán nhãn 2 lớp (`player`, `feet`) thuần OpenCV bằng trừ nền median Lab + khử bóng + lọc đa giác sân.
- `src/train_model.py` — Huấn luyện `yolov8n.yaml` từ đầu (`pretrained=False`) & xuất biểu đồ kết quả.
- `src/track_and_project.py` — Suy luận 10 phút, ghép đôi `player`–`feet`, xử lý đổi sân Set 1 → Set 2 & xuất `outputs/positions_10min.csv`.
- `src/generate_heatmap.py` — Vẽ heatmap Gaussian KDE chuẩn BWF & thống kê vùng chiến thuật.
- `src/render_demo.py` — Dựng video demo `< 2 phút` (`outputs/demo_badminton_heatmap.mp4`) đồng bộ trực tiếp với CSV.
- `src/build_report.py` — Sinh báo cáo Word/PDF (`docs/Bao_Cao_Heatmap_Cau_Long.{docx,pdf}`).

---

## Thành viên nhóm
- **Trường:** Trường Đại học Công nghệ kỹ thuật TP.HCM
- **Giảng viên hướng dẫn:** Bùi Hà Đức
- **Repository:** https://github.com/wewe04205-cmyk/badminton-heatmap

| Thành viên | MSSV | Nhiệm vụ chính |
| :--- | :--- | :--- |
| **Huỳnh Hoàng Tuyên** | `25134115` | Nguồn video, dữ liệu 2 lớp & huấn luyện `yolov8n.yaml` from scratch |
| **Nguyễn Phước Vinh** | `25134120` | Kiểm soát dữ liệu, huấn luyện mô hình & đánh giá chỉ số |
| **Nguyễn Thanh Trường** | `25134114` | Hiệu chuẩn 4 góc sân, ma trận Homography & xuất CSV |
| **Phạm Minh Trí** | `25134112` | Vẽ Heatmap BWF, video demo (`< 2 phút`) & tổng hợp báo cáo |

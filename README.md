# Heatmap Vùng Hoạt Động Của Vận Động Viên Cầu Lông

Hệ thống hoàn chỉnh tự động tạo **bản đồ nhiệt (heatmap) vùng di chuyển** của 2 vận động viên đánh đơn trong **10 phút thi đấu thực tế** từ video camera góc nghiêng — **KHÔNG sử dụng MediaPipe hoặc bất kỳ thư viện nhận diện tư thế (Pose Estimation) có sẵn nào**.

![So sánh phát hiện VĐV & Heatmap 10 phút](outputs/heatmap_comparison_panel.png)

## Điểm nổi bật & Tuân thủ yêu cầu môn học
- **Không dùng Pose Estimation có sẵn:** Tuyệt đối không dùng MediaPipe, OpenPose, MoveNet, MMPose hay YOLO-Pose.
- **Mô hình tự huấn luyện (2 lớp `player` + `feet`):** Fine-tune **YOLOv8n** trên bộ dữ liệu đa sân tự chuẩn bị (`282` train / `70` val / `45` test độc lập từ 5 giải đấu BWF/quốc tế khác nhau, cả sân xanh lá, xanh ngọc và xanh dương). Trọng số xuất ra `models/best.pt` chỉ nặng **6.16 MB**.
- **Chiếu tọa độ thực chuẩn BWF bằng Homography:** Tự động phát hiện & tinh chỉnh 4 góc sân về cấp độ sub-pixel (hỗ trợ cả công cụ chọn tay `--interactive` có kính lúp 4×), chiếu điểm chạm đất của bàn chân từ pixel sang mét trên sân chuẩn `6.10 m × 13.40 m`.
- **Thống kê trọn 10 phút & xử lý đổi sân:** Chạy trên video độc lập `Kunlavut Vitidsarn vs Shi Yu Qi` (`00:00 – 10:00`), tự động xoay chuẩn hóa tọa độ khi đổi sân giữa Set 1 → Set 2 (`t = 454.5s`) và lọc bước nhảy chuyển cảnh (`jump-cut`).
- **Đầy đủ sản phẩm nộp:** Mã nguồn, trọng số `models/best.pt`, notebook Google Colab (`YOLOv8s`), dữ liệu tọa độ `positions_10min.csv`, bộ ảnh Heatmap/biểu đồ, báo cáo ≤ 10 trang (`docs/Bao_Cao_Heatmap_Cau_Long.docx` & `.md`), và video demo `< 2 phút` (`outputs/demo_badminton_heatmap.mp4`).

---

## Kết quả định lượng thực tế

### 1. Hiệu chuẩn Homography (Video test Paris — `1280×720`)
- **Sai số tái chiếu trung bình (10 giao điểm nội sân BWF):** **`1.35 px` (`4.34 cm`)**
- **8/10 giao điểm chữ thập (+):** **`0.19 – 1.36 px` (`1.14 – 2.22 cm`)**

### 2. Đánh giá mô hình YOLOv8n (`player` + `feet`, 30 epochs, `imgsz=416`)
| Tập đánh giá / Lớp | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| Validation — Tổng | 0.976 | 0.964 | **0.967** | 0.707 |
| Validation — `player` | 0.991 | 1.000 | **1.000** | 0.852 |
| Validation — `feet` | 0.961 | 0.929 | **0.933** | 0.562 |
| Test độc lập (Paris) — Tổng | 0.954 | 0.937 | **0.955** | 0.640 |
| Test độc lập (Paris) — `player` | 0.989 | 0.985 | **0.994** | 0.755 |
| Test độc lập (Paris) — `feet` | 0.918 | 0.889 | **0.916** | 0.525 |

- **Tốc độ suy luận CPU (Intel Core i5-8265U):** `17.47 FPS`
- **Tỷ lệ định vị bàn chân trực tiếp trên 10 phút video (3,000 frames):** **`98.18%`** (`5,762 / 5,869` điểm; chỉ `107` lần fallback cạnh đáy `player`).

### 3. Phân tích chiến thuật 10 phút (`Kunlavut Vitidsarn vs Shi Yu Qi`)
| Vận động viên | Điểm tọa độ | Chân trực tiếp | Khoảng cách TB tới lưới | Trên lưới / Giữa sân / Cuối sân | Quãng đường (đã lọc cut) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Kunlavut Vitidsarn** | 2,978 | 99.19% | 3.94 m | 3.8% / 77.6% / 18.6% | 950.0 m |
| **Shi Yu Qi** | 2,891 | 97.13% | 3.60 m | 8.0% / 76.4% / 15.7% | 1,023.2 m |

---

## Cấu trúc thư mục

```text
badminton-heatmap/
├── configs/
│   └── court_corners_test.json       # Tọa độ 4 góc sân & ma trận Homography H
├── data/
│   ├── data.yaml                     # Khai báo 2 lớp (0: player, 1: feet)
│   ├── dataset_stats.json            # Thống kê số ảnh & nhãn train/val/test
│   └── sample_annotated_grid.jpg     # Lưới ảnh mẫu đã gán nhãn từ 4 sân
├── docs/
│   ├── Bao_Cao_Heatmap_Cau_Long.docx # Báo cáo cuối kỳ định dạng Word (≤ 10 trang)
│   └── Bao_Cao_Heatmap_Cau_Long.md   # Bản Markdown đồng bộ
├── models/
│   └── best.pt                       # Trọng số YOLOv8n tự train (6.16 MB)
├── notebooks/
│   └── train_yolo_colab.ipynb        # Notebook train YOLOv8s trên GPU Google Colab
├── outputs/
│   ├── court_calibration_verify.jpg  # Ảnh kiểm chứng chiếu ngược vạch BWF
│   ├── sample_tracking_frame.jpg     # Ảnh nhận diện player + feet thực tế
│   ├── positions_10min.csv           # 5,869 tọa độ bàn chân trong 10 phút
│   ├── heatmap_full_court.png        # Heatmap toàn sân 10 phút
│   ├── heatmap_kunlavut_vitidsarn_10min.png
│   ├── heatmap_shi_yu_qi_10min.png
│   ├── heatmap_comparison_panel.png  # Ảnh ghép tổng hợp 3 khung
│   ├── tactical_zones_chart.png      # Biểu đồ tỷ lệ vùng sân dọc/ngang
│   ├── demo_badminton_heatmap.mp4    # Video demo (< 2 phút, 1280×720 H.264)
│   └── training_results/             # Biểu đồ loss, mAP, PR curve, confusion matrix
└── src/
    ├── extract_frames.py             # Cắt frame đều từ video cho nhóm 4 người
    ├── court_calibration.py          # Tự động / click tay 4 góc sân & Homography
    ├── calibrate_all_train.py        # Hiệu chuẩn hàng loạt các clip train
    ├── auto_annotate_dataset.py      # Gán nhãn 2 lớp bằng tách nền (không dùng Pose)
    ├── train_model.py                # Huấn luyện & đánh giá YOLOv8n
    ├── track_and_project.py          # Chạy 10 phút, ghép chân, đổi sân & xuất CSV
    ├── generate_heatmap.py           # Vẽ Heatmap chuẩn BWF & thống kê chiến thuật
    ├── render_demo.py                # Render video demo < 2 phút chia đôi màn hình
    └── build_report.py               # Tự động xuất báo cáo Word ≤ 10 trang
```

---

## Hướng dẫn chạy lại nhanh

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Cắt ảnh tạo dataset từ video riêng (mỗi thành viên đổi --prefix tv1..tv4)
python src/extract_frames.py --video match.mp4 --output data/frames --prefix tv1 --count 120

# 3. Hiệu chuẩn 4 góc sân (bỏ --interactive để chạy tự động)
python src/court_calibration.py --video test.mp4 --output-json configs/court_corners_test.json --verify-img outputs/court_calibration_verify.jpg --interactive

# 4. Chạy suy luận 10 phút bằng model tự train
python src/track_and_project.py --video test.mp4 --weights models/best.pt --calibration configs/court_corners_test.json --output-csv outputs/positions_10min.csv --swap-times 454.5

# 5. Xuất Heatmap & biểu đồ thống kê chiến thuật
python src/generate_heatmap.py --csv outputs/positions_10min.csv --output-dir outputs --sample-frame outputs/sample_tracking_frame.jpg
```

## Đưa lên GitHub

```bash
git remote add origin https://github.com/<tai-khoan>/<ten-repo>.git
git branch -M main
git push -u origin main
```

---

## Thành viên nhóm
| Thành viên | MSSV | Vai trò |
| :--- | :--- | :--- |
| `[Họ tên SV 1]` | `[MSSV 1]` | Nhóm trưởng — Dữ liệu & Huấn luyện YOLOv8 |
| `[Họ tên SV 2]` | `[MSSV 2]` | Hiệu chuẩn 4 góc sân & Homography |
| `[Họ tên SV 3]` | `[MSSV 3]` | Pipeline 10 phút, tách 2 VĐV & Heatmap BWF |
| `[Họ tên SV 4]` | `[MSSV 4]` | Video demo, Báo cáo ≤ 10 trang & GitHub |

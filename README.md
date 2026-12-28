# Bài Tập Cuối Kỳ: Tạo Heatmap Vùng Hoạt Động Của Vận Động Viên Cầu Lông

Đồ án môn Thị giác máy tính thực hiện bởi nhóm 4 sinh viên, Trường Đại học Công nghệ Kỹ thuật TP.HCM.

- Giảng viên hướng dẫn: Thầy Bùi Hà Đức
- Thời gian kiểm thử: 10 phút thi đấu đánh đơn (trận Kunlavut Vitidsarn vs Shi Yu Qi tại giải Paris)

## Thành viên thực hiện

| Họ và tên | MSSV | Phân công công việc |
| :--- | :--- | :--- |
| Huỳnh Hoàng Tuyên | `25134115` | Thu thập nguồn video, gán nhãn dữ liệu 2 lớp (`player`, `feet`) và huấn luyện mô hình YOLOv8n |
| Nguyễn Phước Vinh | `25134120` | Kiểm tra chất lượng dữ liệu, chạy đánh giá mô hình trên tập Validation và tập Test độc lập |
| Nguyễn Thanh Trường | `25134114` | Viết phần hiệu chuẩn 4 góc sân, ma trận Homography và trích xuất bảng tọa độ CSV |
| Phạm Minh Trí | `25134112` | Vẽ bản đồ nhiệt (Heatmap) chuẩn BWF, dựng video demo và tổng hợp báo cáo |

## Tài liệu nộp bài trong repository

- Báo cáo chi tiết (PDF, 7 trang): [`docs/Bao_Cao_Heatmap_Cau_Long.pdf`](docs/Bao_Cao_Heatmap_Cau_Long.pdf)
- Báo cáo bản Word: [`docs/Bao_Cao_Heatmap_Cau_Long.docx`](docs/Bao_Cao_Heatmap_Cau_Long.docx)
- Video demo (< 2 phút, 100 giây): [`outputs/demo_badminton_heatmap.mp4`](outputs/demo_badminton_heatmap.mp4)
- Trọng số mô hình đã huấn luyện: [`models/best.pt`](models/best.pt) (`5.95 MB`)
- Dữ liệu tọa độ bàn chân thu được trong 10 phút: [`outputs/positions_10min.csv`](outputs/positions_10min.csv) (`5,836` điểm)

---

## 1. Đặt vấn đề và hướng thực hiện

Trong các trận đấu cầu lông được quay từ khán đài hoặc góc cao phía sau sân, mặt phẳng sân bị biến dạng phối cảnh khá mạnh: vùng sân gần camera trông rộng và dài hơn nhiều so với vùng sân phía xa lưới. Nếu chỉ lấy tọa độ pixel trực tiếp trên khung hình video thì không thể đo đúng cự ly di chuyển cũng như mật độ hoạt động thực tế của vận động viên trên sân chuẩn `6.10 m x 13.40 m`.

Theo yêu cầu đề bài (không sử dụng các thư viện ước lượng tư thế có sẵn như MediaPipe, OpenPose hay YOLO-Pose, và không sử dụng bộ trọng số đã huấn luyện sẵn), nhóm giải quyết bài toán theo 4 bước sau:

1. Chuẩn bị bộ ảnh từ 4 giải đấu khác nhau và tự gán nhãn 2 lớp gồm `player` (vận động viên) và `feet` (vùng bàn chân tiếp đất), sau đó khởi tạo kiến trúc `yolov8n.yaml` với `pretrained=False` để huấn luyện trọng số mới hoàn toàn trên Google Colab GPU T4.
2. Hiệu chuẩn 4 góc ngoài cùng của sân đôi để tính ma trận biến đổi phối cảnh Homography `H` (`3 x 3`), đưa điểm tiếp đất của bàn chân từ tọa độ ảnh `(u, v)` về tọa độ thực `(X, Y)` tính bằng mét.
3. Lấy mẫu video kiểm thử trong 10 phút (3.000 khung hình tại 5 FPS), lọc người ngoài sân, xoay tọa độ khi hai vận động viên đổi sân ở đầu ván 2 (`t = 454.5s`) và loại bỏ các bước nhảy do chuyển cảnh (jump-cut) trong video highlight.
4. Rời rạc hóa mặt sân thành lưới mịn và làm mượt Gaussian 2D (`σ = 0.11 m`) kết hợp nén dải động lũy thừa (`γ = 0.42`) để vẽ heatmap toàn sân, nửa sân từng vận động viên và thống kê vùng chiến thuật.

---

## 2. Quy trình thực hiện của nhóm

### Bước 1: Chuẩn bị bộ dữ liệu đa sân (2 lớp: `player` và `feet`)

Nhóm chọn 4 video đánh đơn có góc quay cố định và mặt thảm không bị chói đèn từ các giải Japan Open, Korea Open, China Masters và HYLO Open (sân xanh dương) để tránh tình trạng mô hình học vẹt theo màu thảm xanh lá. Bộ dữ liệu gồm 352 ảnh chia theo tỉ lệ `282` Train / `70` Validation (`704` nhãn `player`, `704` nhãn `feet`), và tách riêng `45` ảnh (`90` nhãn mỗi lớp) từ trận Paris làm tập Test độc lập.

![Ảnh mẫu gán nhãn 2 lớp từ 4 sân khác nhau](data/sample_annotated_grid.jpg)

### Bước 2: Huấn luyện mô hình phát hiện 2 lớp từ đầu

Thay vì chỉ khoanh 1 khung bao toàn thân (khi vận động viên với tay hoặc sải chân rộng thì cạnh đáy khung toàn thân thường bị lệch khỏi vị trí bàn chân), nhóm gán thêm nhãn `feet` ôm phần thấp nhất của chân. Mô hình dùng cấu hình `yolov8n.yaml` (`pretrained=False`), huấn luyện 150 epochs với kích thước ảnh `640 x 640`, batch size `16` trên GPU T4 mất `12.69 phút` và đạt kết quả tốt nhất ở epoch `126`.

![Biểu đồ quá trình huấn luyện 150 epochs](outputs/training_results/results.png)

### Bước 3: Hiệu chuẩn 4 góc sân và kiểm chứng Homography

Nhóm xác định 4 góc ngoài sân đôi `[TL, TR, BR, BL]` bằng cách phân vùng thảm sân ở vùng trung tâm khung hình, trích xuất vạch trắng bằng Top-Hat, khớp đường thẳng Huber (`cv2.fitLine`) và tinh chỉnh giao điểm vạch trắng về cấp độ sub-pixel. Với các video góc quay khó (chẳng hạn sân xanh dương sát tường quảng cáo), công cụ hỗ trợ chế độ chọn tay 4 góc kèm kính lúp 4x.

Kiểm chứng chiếu ngược toàn bộ hệ thống vạch sân chuẩn BWF trên video test Paris cho sai số trung bình **`1.35 px` (`4.34 cm`)** trên 10 giao điểm; riêng 8 giao điểm chữ thập (`+`) đạt sai số từ `0.19` đến `1.36 px` (`1.14` đến `2.22 cm`).

![Ảnh kiểm chứng chiếu ngược vạch sân BWF](outputs/court_calibration_verify.jpg)

### Bước 4: Nhận diện trong 10 phút và chuẩn hóa đổi sân

Trên 10 phút của trận đấu kiểm thử (Kunlavut Vitidsarn vs Shi Yu Qi), mô hình thu được `5,836` điểm tọa độ bàn chân hợp lệ, trong đó `97.41%` (`5,685` điểm) lấy trực tiếp từ khung bao `feet` và `151` điểm dùng cạnh đáy khung `player` dự phòng khi bị lưới hoặc đối phương che khuất tạm thời. Sau mốc `t = 454.5s` (ván 2), tọa độ được xoay 180 độ để gom toàn bộ dữ liệu di chuyển của từng vận động viên về cùng một nửa sân chuẩn.

![Khung hình nhận diện thực tế VĐV và bàn chân](outputs/sample_tracking_frame.jpg)

### Bước 5: Xuất bản đồ nhiệt (Heatmap) và thống kê

Từ file tọa độ `positions_10min.csv`, nhóm rời rạc hóa nửa sân thành lưới `220 x 240` ô, làm mượt Gaussian với độ lệch chuẩn `σ = 0.11 m` và áp dụng nén lũy thừa `(D / D_max)^0.42` với ngưỡng tách nền `0.10 - 0.14` để vùng đứng trung tâm (cao gấp 40 đến 50 lần các góc sân) không che mờ dấu chân ở lưới và bốn góc.

![So sánh phát hiện VĐV và Heatmap 10 phút của hai tay vợt](outputs/heatmap_comparison_panel.png)

![Heatmap tổng hợp toàn sân trong 10 phút](outputs/heatmap_full_court.png)

---

## 3. Tổng hợp kết quả và nhận xét

### Độ chính xác của mô hình YOLOv8n (`pretrained=False`, 150 epochs, `imgsz=640`)

| Tập đánh giá / Lớp | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| Validation - Tổng | 0.975 | 0.957 | 0.974 | 0.702 |
| Validation - `player` | 0.993 | 0.992 | 1.000 | 0.820 |
| Validation - `feet` | 0.956 | 0.921 | 0.948 | 0.584 |
| Test độc lập (Paris) - Tổng | 0.891 | 0.852 | 0.870 | 0.452 |
| Test độc lập (Paris) - `player` | 0.912 | 0.878 | 0.897 | 0.500 |
| Test độc lập (Paris) - `feet` | 0.871 | 0.825 | 0.843 | 0.404 |

Tốc độ suy luận đo thực tế trên CPU (Intel Core i5-8265U, `imgsz=640`) đạt `7.56 FPS`.

### Thống kê vùng hoạt động 10 phút (Kunlavut Vitidsarn vs Shi Yu Qi)

| Vận động viên | Số điểm tọa độ | Tỷ lệ chân trực tiếp | Khoảng cách TB tới lưới | Trên lưới / Giữa sân / Cuối sân | Quãng đường (đã lọc cut) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Kunlavut Vitidsarn | 2,966 | 98.89% | 3.93 m | 3.8% / 77.1% / 19.1% | 934.6 m |
| Shi Yu Qi | 2,870 | 95.89% | 3.56 m | 9.8% / 74.0% / 16.2% | 1,009.0 m |

![Biểu đồ phân bố vùng hoạt động theo chiều dọc và chiều ngang sân](outputs/tactical_zones_chart.png)

Từ heatmap và biểu đồ thống kê có thể thấy cả hai tay vợt đều bám trục trung tâm sân (`70.9%` và `71.8%` thời gian ở dải giữa theo chiều ngang) đúng với nhịp hồi tâm của đánh đơn. Trong 10 phút này, Shi Yu Qi có xu hướng dâng sát lưới hơn (cách lưới trung bình `3.56 m`, tỷ lệ lên lưới `9.8%` so với `3.8%`) và di chuyển tổng quãng đường nhiều hơn (`1,009.0 m`), trong khi Kunlavut Vitidsarn đứng lùi sâu hơn về cuối sân (`3.93 m`, vùng cuối sân chiếm `19.1%`).

---

## 4. Cấu trúc thư mục

```text
badminton-heatmap/
├── configs/
│   └── court_corners_test.json          # Tọa độ 4 góc sân & ma trận Homography trận Paris
├── data/
│   ├── data.yaml                        # Khai báo đường dẫn và 2 lớp (player, feet)
│   ├── dataset_stats.json               # Thống kê số lượng ảnh và nhãn theo từng sân
│   └── sample_annotated_grid.jpg        # Ảnh kiểm tra mẫu gán nhãn 2 lớp
├── docs/
│   ├── Bao_Cao_Heatmap_Cau_Long.pdf     # Bản nộp báo cáo chính thức (7 trang)
│   ├── Bao_Cao_Heatmap_Cau_Long.docx    # Bản Word
│   └── Bao_Cao_Heatmap_Cau_Long.md      # Bản tóm tắt xem nhanh trên GitHub
├── models/
│   └── best.pt                          # Trọng số mô hình tự huấn luyện (5.95 MB)
├── notebooks/
│   ├── train_yolo_colab.ipynb           # Notebook huấn luyện trên Google Colab GPU T4
│   └── test_any_video_colab.ipynb       # Notebook chạy thử trên video trận đấu khác
├── outputs/
│   ├── demo_badminton_heatmap.mp4       # Video demo 100 giây chia đôi màn hình
│   ├── positions_10min.csv              # Bảng tọa độ 5,836 điểm bàn chân (5 FPS)
│   ├── court_calibration_verify.jpg     # Ảnh kiểm chứng chiếu ngược vạch sân BWF
│   ├── sample_tracking_frame.jpg        # Khung hình mẫu nhận diện 2 lớp
│   ├── heatmap_full_court.png           # Heatmap tổng hợp toàn sân
│   ├── heatmap_kunlavut_vitidsarn_10min.png
│   ├── heatmap_shi_yu_qi_10min.png
│   ├── heatmap_comparison_panel.png     # Ảnh ghép nhận diện + heatmap 2 VĐV
│   ├── tactical_zones_chart.png         # Biểu đồ tỷ lệ vùng hoạt động
│   ├── homography_metrics.json          # Sai số tái chiếu trên 10 giao điểm BWF
│   ├── tracking_summary.json
│   ├── tactical_stats.json
│   └── training_results/                # metrics_summary.json, results.csv, results.png
├── src/
│   ├── extract_frames.py                # Cắt ảnh định kỳ từ video thi đấu
│   ├── court_calibration.py             # Hiệu chuẩn 4 góc sân & tính Homography
│   ├── calibrate_all_train.py           # Hiệu chuẩn hàng loạt 4 clip huấn luyện
│   ├── label_by_bg_subtraction.py       # Tạo nhãn 2 lớp bằng trừ nền Lab + lọc sân
│   ├── train_model.py                   # Huấn luyện yolov8n.yaml (pretrained=False)
│   ├── track_and_project.py             # Chạy suy luận, ghép cặp bàn chân & xuất CSV
│   ├── generate_heatmap.py              # Vẽ heatmap chuẩn BWF & thống kê vùng sân
│   └── render_demo.py                   # Dựng video demo chia đôi màn hình (< 2 phút)
└── requirements.txt
```

Ghi chú: Thư mục ảnh huấn luyện gốc `dataset_yolo/` (397 ảnh) được loại trừ qua `.gitignore` để giữ kích thước repository gọn nhẹ; có thể tạo lại bộ nhãn 2 lớp bằng `src/label_by_bg_subtraction.py` kết hợp `src/calibrate_all_train.py`.

---

## 5. Hướng dẫn chạy lại chương trình

### Chạy trên Google Colab (không cần cài đặt trên máy)

- Huấn luyện lại mô hình trên GPU T4: [Mở `notebooks/train_yolo_colab.ipynb`](https://colab.research.google.com/github/wewe04205-cmyk/badminton-heatmap/blob/main/notebooks/train_yolo_colab.ipynb)
- Chạy thử mô hình `models/best.pt` trên một video cầu lông khác (có sẵn giao diện click tay 4 góc sân nếu góc quay khó): [Mở `notebooks/test_any_video_colab.ipynb`](https://colab.research.google.com/github/wewe04205-cmyk/badminton-heatmap/blob/main/notebooks/test_any_video_colab.ipynb)

### Chạy trên máy cá nhân (Local)

```bash
# 1. Cài đặt các thư viện cần thiết
pip install -r requirements.txt

# 2. Cắt ảnh từ video trận đấu (mỗi thành viên đổi --prefix tv1..tv4)
python src/extract_frames.py --video match.mp4 --output data/frames --prefix tv1 --count 120

# 3. Hiệu chuẩn 4 góc sân (thêm --interactive nếu muốn chọn tay kèm kính lúp 4x)
python src/court_calibration.py --video test.mp4 --output-json configs/court_corners_test.json --verify-img outputs/court_calibration_verify.jpg

# 4. Tạo nhãn 2 lớp (player, feet) cho bộ ảnh huấn luyện
python src/label_by_bg_subtraction.py --video match.mp4 --calibration configs/court_corners_train.json --out-dir dataset_yolo/train --prefix japan --max-samples 90

# 5. Huấn luyện mô hình từ đầu trên kiến trúc yolov8n.yaml
python src/train_model.py --data dataset_yolo/data.yaml --model yolov8n.yaml --epochs 150 --imgsz 640 --batch 16 --project runs --export-best models/best.pt --results-dir outputs/training_results

# 6. Trích xuất tọa độ bàn chân trong 10 phút video (đổi sân ở giây 454.5)
python src/track_and_project.py --video test.mp4 --weights models/best.pt --calibration configs/court_corners_test.json --output-csv outputs/positions_10min.csv --imgsz 640 --swap-times 454.5

# 7. Vẽ heatmap BWF và xuất biểu đồ thống kê chiến thuật
python src/generate_heatmap.py --csv outputs/positions_10min.csv --output-dir outputs --sample-frame outputs/sample_tracking_frame.jpg

# 8. Xuất video demo (< 2 phút)
python src/render_demo.py --video test.mp4 --weights models/best.pt --calibration configs/court_corners_test.json --csv outputs/positions_10min.csv --verify-img outputs/court_calibration_verify.jpg --panel-img outputs/heatmap_comparison_panel.png --model-metrics outputs/training_results/metrics_summary.json --tactical-stats outputs/tactical_stats.json --output outputs/demo_badminton_heatmap.mp4 --swap-time 454.5 --imgsz 640
```
